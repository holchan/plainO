"""Protocol fixtures use real grants, SQLite, files and bounded child processes.

The local handlers below are explicit fixture bindings, not production search,
editing or process adapters and not evidence of real-model competence.
"""

import asyncio
from contextlib import closing, nullcontext
from copy import deepcopy
from dataclasses import replace
from functools import partial
import hashlib
import inspect
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys

import pytest

from plaino.cancellation import CancellationToken
from plaino.file_tools import ScopedFiles
from plaino.grant_store import GrantStore
from plaino.process_tools import LocalProcessProvider, ProcessWorld, process_world_tool
from plaino.recovery import inspect_pending_dispatch
from plaino.responses import ResponsesClient
from plaino.session import ToolObservations, TurnError, TurnRunner
from plaino.store import TurnStore
from plaino.streaming_store import DurableStreamingTurnError, DurableStreamingTurnRunner
from plaino.tool_permissions import PermissionProposal, grant_permission
from plaino.tools import ObservationError
from plaino.world_tools import (
    GrantSelection, WorldDispatchError, WorldPreconditionError, WorldTool, WorldTools,
    _capture,
)
from test_cli import completed, installed_cli, provider, provider as responses_server, sse_reply, sse_wire
from test_streaming_store import events, round_provider, tool_call, tool_stream, wire


def schema(**properties):
    return {"type": "object", "properties": {key: {"type": value} for key, value in properties.items()},
            "required": list(properties), "additionalProperties": False}


def call(name, arguments, identifier="call-1"):
    return {"type": "function_call", "call_id": identifier, "name": name,
            "arguments": json.dumps(arguments)}


def refusal(code):
    return {"error": {"code": code, "message": "World tool refused before provider execution."}}


def file_revision(raw):
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def publication_counts(path):
    with closing(sqlite3.connect(path)) as connection, connection:
        return (connection.execute("SELECT count(*) FROM events WHERE kind = 'published'").fetchone()[0],
                connection.execute("SELECT count(*) FROM messages WHERE role = 'assistant'").fetchone()[0])


class LocalProviders:
    """Small deterministic provider fixtures with native file/process boundaries."""

    def __init__(self, root):
        self.root = root
        self.files = ScopedFiles(root)
        self.executed = []
        self.lose_process_ack = False
        self.command = [sys.executable, "-B", "-c",
                        "from pathlib import Path; "
                        "p=Path('runs.txt'); "
                        "p.write_text(p.read_text()+'run\\n' if p.exists() else 'run\\n'); "
                        "assert Path('note.txt').read_bytes()==b'new\\n'; print('verified')"]

    def target(self, path):
        if path not in ("note.txt", "other.txt"):
            raise WorldPreconditionError("denied_path")
        target = self.root / path
        if target.is_symlink() or target.resolve().parent != self.root.resolve():
            raise WorldPreconditionError("denied_path")
        return target

    def check_search(self, query):
        if query != "old":
            raise WorldPreconditionError("denied_query")

    def search(self, query):
        self.check_search(query)
        self.executed.append("search")
        metadata = self.files.inspect_file("note.txt")["source"]
        evidence = self.files.read_file("note.txt", metadata["revision"], 0, metadata["characters"], 65536)
        return {"matches": [{"path": "note.txt", "line": index, "text": line}
                            for index, line in enumerate(evidence["text"].splitlines(), 1) if query in line]}

    def check_inspect(self, path):
        self.target(path)

    def inspect(self, path):
        self.check_inspect(path)
        self.executed.append("inspect")
        metadata = self.files.inspect_file(path)["source"]
        return self.files.read_file(path, metadata["revision"], 0, metadata["characters"], 65536)

    def check_edit(self, path, revision, text):
        target = self.target(path)
        if text != "new\n":
            raise WorldPreconditionError("denied_text")
        if file_revision(target.read_bytes()) != revision:
            raise WorldPreconditionError("stale_revision")

    def edit(self, path, revision, text):
        self.check_edit(path, revision, text)
        self.executed.append("edit")
        self.target(path).write_bytes(text.encode("utf-8"))
        return {"path": path, "revision": file_revision(b"new\n"), "applied": True}

    def check_process(self, command, revision):
        if command != "verify-note":
            raise WorldPreconditionError("denied_command")
        if file_revision(self.target("note.txt").read_bytes()) != revision:
            raise WorldPreconditionError("stale_revision")

    def process(self, command, revision):
        self.check_process(command, revision)
        self.executed.append("process")
        completed = subprocess.run(self.command, cwd=self.root, timeout=10, capture_output=True,
                                   creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        if self.lose_process_ack:
            raise TimeoutError("fixture loses acknowledgement after child exit")
        return {"exit_code": completed.returncode, "stdout": completed.stdout.decode(),
                "stderr": completed.stderr.decode()}

    def tools(self):
        binding = "fixture-local-v1:" + str(self.root.resolve())
        return [
            WorldTool("search", "Search the selected source", schema(query="string"), "read",
                      binding, self.check_search, self.search),
            WorldTool("inspect", "Inspect selected evidence", schema(path="string"), "read",
                      binding, self.check_inspect, self.inspect),
            WorldTool("edit", "Apply a revision-checked edit", schema(path="string", revision="string", text="string"),
                      "write", binding, self.check_edit, self.edit),
            WorldTool("process", "Run bounded verification", schema(command="string", revision="string"),
                      "external", binding, self.check_process, self.process),
        ]


class FixtureModel:
    def __init__(self, *calls):
        self.calls = iter(calls)
        self.requests = []

    def create(self, request):
        self.requests.append(deepcopy(request))
        proposed = next(self.calls, None)
        output = [proposed] if proposed else [
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Verified."}]}]
        return {"id": f"response-{len(self.requests)}", "status": "completed", "output": output}


class Harness:
    def __init__(self, tmp_path, store_type=TurnStore, observations=None):
        self.root = tmp_path / "workspace"
        self.root.mkdir()
        (self.root / "note.txt").write_bytes(b"old\n")
        (self.root / "other.txt").write_bytes(b"other\n")
        self.db = tmp_path / "turns.sqlite"
        self.store = store_type(self.db)
        self.store.create_session("chat")
        self.grants = GrantStore(tmp_path / "grants.sqlite")
        self.providers = LocalProviders(self.root)
        self.selected = {}
        self.observations = observations or ToolObservations()
        self.tools = self.compose()

    def compose(self):
        return WorldTools(session_id="chat", store=self.store, grants=self.grants,
                          tools=self.providers.tools(), select_grant=lambda item: self.selected.get(item["call_id"]),
                          observations=self.observations, clock=lambda: 110)

    def permit(self, item, *, proposal=None, expires=200, one_use=True):
        grant_id = "grant-" + item["call_id"]
        proposal = proposal or self.tools.proposal(item["name"], json.loads(item["arguments"]))
        self.grants.create(grant_permission(proposal, source="user", user_event_id="user-" + grant_id,
                                           grant_id=grant_id, now=100, expires_at=expires, one_use=one_use))
        self.selected[item["call_id"]] = GrantSelection(grant_id, 1)
        return grant_id

    def owned_dispatch(self, item, turn="turn-1", effect="effect-1"):
        self.store.begin_turn("chat", turn, {"model": "fixture"})
        self.store.record_attempt(turn, effect, item)
        result = self.tools.dispatch(item)
        self.store.record_observation(turn, effect, result)
        return result

    def runner(self, model):
        return TurnRunner(model, self.tools, self.store, tool_observations=self.observations)

    def reopen(self):
        self.store.close()
        self.store = TurnStore(self.db)
        self.grants = GrantStore(self.grants.db_path)
        self.observations = ToolObservations()
        self.tools = self.compose()


@pytest.fixture
def harness(tmp_path):
    value = Harness(tmp_path)
    try:
        yield value
    finally:
        value.store.close()


@pytest.mark.parametrize("case", ["absent", "true", "false", "truthy", "deferred", "throws",
                                  "invalid_result", "no_grant", "native_refusal"])
def test_world_settlement_only_after_serialized_provider_result(harness, case):
    entered, evaluated = [], []
    def execute():
        entered.append(case)
        if case == "native_refusal":
            raise WorldPreconditionError("stale_revision")
        return object() if case == "invalid_result" else {"state": "unknown"}
    async def deferred():
        pytest.fail("a verdict must never be awaited")
    def settled(proposal, result):
        evaluated.append((dict(proposal), dict(result)))
        proposal.clear()
        result.clear()
        if case == "throws":
            raise ValueError("no terminal readback")
        if case == "deferred":
            return deferred()
        return 1 if case == "truthy" else case in ("true", "invalid_result")
    definition = WorldTool("probe", "Inspect state", schema(), "external", "probe:3", lambda: None, execute)
    if case != "absent":
        definition = replace(definition, settled=settled)
    other = replace(definition, name="other", settled=lambda call, result: pytest.fail("wrong policy"))
    harness.tools = WorldTools(session_id="chat", store=harness.store, grants=harness.grants,
                               tools=[definition, other], observations=harness.observations,
                               select_grant=lambda item: harness.selected.get(item["call_id"]), clock=lambda: 110)
    item = call("probe", {})
    if case != "no_grant":
        harness.permit(item)
    model = FixtureModel(item)
    failed = case in ("false", "truthy", "deferred", "throws", "invalid_result")
    if failed:
        with pytest.raises(TurnError) as caught:
            harness.runner(model).run("chat", "Observe")
        assert caught.value.code == ("boundary_error" if case == "throws" else "needs_reconciliation") and len(model.requests) == 1
        assert not harness.store.messages("chat")
    else:
        harness.runner(model).run("chat", "Observe")
        assert len(model.requests) == 2
    attempted, terminal = harness.observations.events()
    assert attempted == {"phase": "attempted", "call": {key: item[key] for key in ("call_id", "name", "arguments")}}
    assert terminal["call"] == attempted["call"] and terminal["handler_started"] is True
    assert terminal["phase"] == ("failed" if failed else "completed")
    assert entered == ([] if case == "no_grant" else [case])
    if case in ("no_grant", "native_refusal"):
        assert json.loads(terminal["result"]["output"]) == refusal("no_grant" if case == "no_grant" else "stale_revision")
    elif case == "invalid_result":
        assert json.loads(terminal["result"]["output"])["error"]["code"] == "invalid_result"
    else:
        assert terminal["result"] == {"type": "function_call_output", "call_id": "call-1",
                                      "output": '{"state":"unknown"}'}
    if case in ("absent", "invalid_result", "no_grant", "native_refusal"):
        assert not evaluated and "registry_observation" not in terminal
    else:
        assert evaluated == [(attempted["call"], terminal["result"])]
        if failed:
            assert terminal["registry_observation"] == {**attempted, "phase": "completed", "handler_started": True,
                                                        "result": terminal["result"]}
    if case == "false":
        harness.reopen()
        inspect_settlement_diagnostic(harness, definition)


def inspect_settlement_diagnostic(harness, definition):
    def forbidden(*args, **kwargs):
        pytest.fail("inspection touched execution")
    tools = WorldTools(session_id="chat", store=harness.store, grants=harness.grants,
                       tools=[replace(definition, execute=forbidden, preflight=forbidden, settled=forbidden)],
                       observations=ToolObservations(), select_grant=forbidden, clock=forbidden)
    row, = harness.store.recovery_page("chat", limit=1, max_effects=16, max_bytes=100000)["rows"]
    original = deepcopy(row)
    effect, = [item for item in row["effects"] if item["tool_call"]["type"] == "function_call"]
    report = tools.inspect_admission(row, turn_id=row["turn_id"], effect_id=effect["effect_id"], max_effects=16)
    assert (report.state, report.action, report.phase, report.handler_started) == (
        "admission_observed", "await_readback", "failed", True)
    receipt, = harness.grants.list_receipts("chat", max_receipts=1, max_bytes=4096)
    assert report.receipt == receipt and (receipt.attempt_id, receipt.call_id, receipt.revision) == (
        effect["effect_id"], effect["call_id"], 2)
    for value in (report.tool_call, report.output, report.diagnostic):
        value.clear()
    for defect in ("phase", "handler_started", "nested", "call_id", "name", "arguments", "output", "shape"):
        candidate = deepcopy(row)
        diagnostic, = [item for item in candidate["effects"] if item["tool_call"]["type"] == "dispatch_observation"]
        evidence = diagnostic["result"]
        terminal = evidence.get("dispatch", evidence.get("observations", [evidence])[-1])
        registry = terminal["registry_observation"]
        if defect in ("phase", "handler_started"):
            registry[defect] = "failed" if defect == "phase" else False
        elif defect == "nested":
            registry["registry_observation"] = deepcopy(registry)
        elif defect in ("call_id", "name", "arguments"):
            registry["call"][defect] = "mismatched"
        elif defect == "output":
            registry["result"]["output"] = "mismatched"
        else:
            terminal["registry_observation"] = []
        diagnostic["tool_call"]["arguments"]["observation"] = deepcopy(evidence)
        with pytest.raises(ValueError):
            inspect_pending_dispatch(candidate, session_id="chat", turn_id=row["turn_id"],
                                     effect_id=effect["effect_id"], max_effects=16)
    assert row == original == harness.store.recovery_page("chat", limit=1, max_effects=16, max_bytes=100000)["rows"][0]
    assert effect["status"] == "unknown" and not harness.store.messages("chat")


@pytest.mark.parametrize("direct,verdict,lost_delivery_ack,appended,interrupted_delivery", [
    (False, "cancelled", False, True, False), (False, "cancelled", True, True, False),
    (False, "false", True, True, False), (False, "throws", True, True, False),
    (False, "throws", True, False, False), (False, "throws", False, True, False),
    (False, "cancelled", True, False, False), (False, "false", True, False, True), (False, "false", True, True, True),
    pytest.param(True, "cancelled", True, False, False, id="direct-before-record"),
    pytest.param(True, "cancelled", True, True, False, id="direct-after-record"),
    (True, "throws", False, True, False), (True, "throws", True, False, True),
])
def test_interrupted_settlement_preserves_completed_receipt(harness, direct, verdict, lost_delivery_ack,
                                                           appended, interrupted_delivery):
    submitted = harness.root / "submitted"
    interruptions, evaluations = [], []
    delivery = (asyncio.CancelledError("interrupted terminal delivery") if interrupted_delivery
                else OSError("lost terminal acknowledgement"))
    class Observations(ToolObservations):
        def __call__(self, event):
            if appended or event["phase"] != "failed":
                super().__call__(event)
            if lost_delivery_ack and event["phase"] == "failed":
                event["registry_observation"].clear()
                event.clear()
                raise delivery
    def submit():
        with submitted.open("ab") as destination:
            destination.write(b"one\n")
        return {"receipt": "return-42"}
    def settled(call, result):
        evaluations.append(call["call_id"])
        call.clear()
        result.clear()
        try:
            return decision.result()
        except asyncio.CancelledError as error:
            interruptions.append(error)
            raise
    definition = WorldTool("submit", "File a ticket", schema(), "external", "local:1",
                           lambda: None, submit, settled=settled)
    harness.observations = Observations()
    harness.tools = WorldTools(session_id="chat", store=harness.store, grants=harness.grants,
                               tools=[definition], observations=harness.observations, clock=lambda: 110,
                               select_grant=lambda item: harness.selected[item["call_id"]])
    item = tool_call("ticket-1", "submit")
    grant_id = harness.permit(item)
    with asyncio.Runner() as loop, round_provider(tool_stream(item)) as (base, requests):
        decision = loop.get_loop().create_future()
        if verdict == "cancelled":
            decision.cancel()
        elif verdict == "throws":
            decision.set_exception(ValueError("indeterminate"))
        else:
            decision.set_result(False)
        model = FixtureModel(item)
        runner = (harness.runner(model) if direct else
                  DurableStreamingTurnRunner(ResponsesClient(base, timeout=3), harness.store,
                                             tools=harness.tools, tool_observations=harness.observations))
        expected = (asyncio.CancelledError if verdict == "cancelled" or interrupted_delivery and verdict != "throws"
                    else TurnError if direct else DurableStreamingTurnError)
        with nullcontext() if direct else harness.tools.bind_stream(runner), pytest.raises(expected) as caught:
            runner.run("chat", "File a ticket")
        if verdict == "cancelled":
            assert interruptions == [caught.value]
            assert caught.value.__cause__ is (delivery if lost_delivery_ack else None)
        elif interrupted_delivery and verdict != "throws":
            assert caught.value is delivery and not interruptions
        else:
            assert caught.value.code == ("boundary_error" if direct else "needs_reconciliation")
            failure = caught.value.__cause__
            assert isinstance(failure, ObservationError)
            assert failure.__cause__ is (decision.exception() if verdict == "throws" else delivery)
            if verdict == "throws":
                assert failure.__cause__.__cause__ is (delivery if lost_delivery_ack else None)
        assert len(model.requests if direct else requests) == 1 and evaluations == ["ticket-1"]
    observed = harness.observations.events()
    harness.reopen()
    turn, = harness.store.recover("chat")
    assert turn["status"] == "needs_reconciliation" and turn["response"] is None
    assert not harness.store.messages("chat") and submitted.read_bytes() == b"one\n"
    original, = [effect for effect in turn["effects"] if effect["tool_call"] == item]
    publications = [effect for effect in turn["effects"] if effect["tool_call"]["type"] == "stream_publication"]
    assert len(publications) == (0 if direct else 1)
    assert original["status"] == "unknown" and all(effect["status"] == "unknown" for effect in publications)
    receipt, = harness.grants.list_receipts("chat", max_receipts=1, max_bytes=4096)
    assert (receipt.grant.grant_id, receipt.attempt_id, receipt.call_id) == (grant_id, original["effect_id"], "ticket-1")
    attempted = {"phase": "attempted", "call": {key: item[key] for key in ("call_id", "name", "arguments")}}
    result = {"type": "function_call_output", "call_id": "ticket-1", "output": '{"receipt":"return-42"}'}
    completed = {**attempted, "phase": "completed", "handler_started": True, "result": result}
    assert observed == [attempted, {**completed, "phase": "failed", "registry_observation": completed}]
    inspect_settlement_diagnostic(harness, definition)
    diagnostic, = [effect for effect in turn["effects"] if effect["tool_call"]["type"] == "dispatch_observation"]
    if direct:
        assert diagnostic["result"] == observed[-1]
    elif verdict == "cancelled" or interrupted_delivery and verdict != "throws":
        assert diagnostic["result"] == {"observations": observed}
    else:
        assert diagnostic["result"] == {"dispatch": observed[-1]}
        assert failure.observation == observed[-1]


VERIFY_SOURCE = (
    "import hashlib, sys\n"
    "from pathlib import Path\n"
    "data = Path(sys.argv[1]).read_bytes()\n"
    "if hashlib.sha256(data).hexdigest() != sys.argv[2]: sys.exit(9)\n"
    "with open('verified.txt', 'ab') as receipt: receipt.write(data + b'\\n')\n"
    "sys.stdout.buffer.write(data)\n"
)


def verification_arguments(root, revision):
    return dict(operation_id="verify-7", executable=sys.executable,
                argv=["-I", "-B", "-c", VERIFY_SOURCE, "note.txt", revision], cwd=str(root),
                environment_policy="replace", environment={}, timeout_seconds=5, stdin="",
                max_input_bytes=0, max_stdout_bytes=64, max_stderr_bytes=64)


@pytest.mark.parametrize("case", ["invalid", "no_grant", "wrong_operation", "denied", "stale"])
def test_native_world_requires_exact_grant_then_current_authority(harness, case):
    source = harness.root / "note.txt"
    revision = hashlib.sha256(source.read_bytes()).hexdigest()
    arguments = verification_arguments(harness.root, revision)
    if case == "invalid":
        arguments["max_input_bytes"] = -1
    decisions = []
    def authorize(request):
        decisions.append(request)
        return case != "denied" and hashlib.sha256(source.read_bytes()).hexdigest() == revision
    with LocalProcessProvider() as provider:
        world = ProcessWorld(provider, authorize=authorize)
        definition = process_world_tool(world, binding="verify:v1:" + revision)
        harness.tools = WorldTools(session_id="chat", store=harness.store, grants=harness.grants,
                                   tools=[definition], observations=harness.observations, clock=lambda: 110,
                                   select_grant=lambda item: harness.selected.get(item["call_id"]))
        item = call("run_process", arguments)
        if case != "no_grant":
            approved = dict(arguments, operation_id="other") if case == "wrong_operation" else arguments
            grant_id = harness.permit(item, proposal=harness.tools.proposal("run_process", approved))
        if case == "stale":
            source.write_bytes(b"different revision")
        model = FixtureModel(item)
        harness.runner(model).run("chat", "Verify")
        attempted, terminal = harness.observations.events()
        assert attempted["phase"] == "attempted" and terminal["phase"] == "completed"
        assert len(model.requests) == 2 and not (harness.root / "verified.txt").exists()
        native = json.loads(terminal["result"]["output"])
        if case in ("denied", "stale"):
            assert len(decisions) == 1 and native["state"] == "denied"
            assert world.read_process("verify-7") == native and harness.grants.get(grant_id).revision == 2
        else:
            assert not decisions and world.read_process("verify-7")["error"]["code"] == "unknown_operation"
            assert native == refusal({"invalid": "invalid_arguments", "no_grant": "no_grant",
                                      "wrong_operation": "scope_mismatch"}[case])
            if case != "no_grant":
                assert harness.grants.get(grant_id).revision == 1


def installed_verifier():
    import base64
    from concurrent.futures import ThreadPoolExecutor
    import hashlib
    import json
    from pathlib import Path
    import threading
    import time
    target, base, state = sys.argv[1:]
    sys.path.insert(0, target)
    from plaino.grant_store import GrantStore
    from plaino.process_tools import (
        AmbiguousLaunch, LocalProcessProvider, ProcessObservation, ProcessRequest, ProcessWorld, process_world_tool,
    )
    from plaino.responses import ResponsesClient
    from plaino.session import ToolObservations, TurnError, TurnRunner
    from plaino.store import TurnStore
    from plaino.streaming_store import DurableStreamingTurnError, DurableStreamingTurnRunner
    from plaino.tool_permissions import grant_permission
    from plaino.world_tools import GrantSelection, WorldTools
    for symbol in (ProcessWorld, WorldTools):
        assert Path(sys.modules[symbol.__module__].__file__).is_relative_to(target)
    lost = state != "settled.sqlite"
    client = ResponsesClient(base, timeout=5)
    revision = hashlib.sha256(b"verified").hexdigest()
    arguments = verification_arguments(Path.cwd(), revision)
    expected = ProcessRequest(sys.executable, ("-I", "-B", "-c", VERIFY_SOURCE, "note.txt", revision),
                              str(Path.cwd()), "replace", {}, 5, "", 0, 64, 64)
    admissions, launches, native_failures = [], [], []
    cancellation_error = OSError("lost cancellation acknowledgement")
    failure = {"poll.sqlite": "readback_unknown", "cancellation.sqlite": "cancellation_unknown",
               "cleanup.sqlite": "completion_unknown"}.get(state)
    dispatch_thread = threading.get_ident()
    monitor_ready, monitor_results = threading.Event(), []
    class MonitoredWorld(ProcessWorld):
        def run_process(self, **arguments):
            try:
                return super().run_process(**arguments)
            except OSError as error:
                assert state == "cancellation.sqlite" and error is cancellation_error
                attempt = self._find(arguments["operation_id"])
                with attempt.lock:
                    native_failures.append(self._result(arguments["operation_id"], attempt))
                raise
        def _result(self, operation_id, attempt):
            if failure and attempt.error == failure and not monitor_results:
                def monitor():
                    acquired = attempt.lock.acquire(blocking=False)
                    if acquired:
                        attempt.lock.release()
                    result = read_exit() if acquired else None
                    monitor_ready.set()
                    return result if acquired else read_exit()
                monitor_results.append(reader.submit(monitor))
                assert monitor_ready.wait(5), "independent monitor did not reach the snapshot boundary"
            return super()._result(operation_id, attempt)
    def authorize(request):
        current = hashlib.sha256(Path("note.txt").read_bytes()).hexdigest()
        admissions.append((request, current))
        return request == expected and current == revision and len(admissions) == 1
    class Verifier(LocalProcessProvider):
        def launch(self, operation_id, request):
            launches.append((operation_id, request))
            assert launches == [("verify-7", expected)] and admissions == [(expected, revision)]
            receipt, = GrantStore("grant.sqlite").list_receipts("chat", max_receipts=1, max_bytes=4096)
            assert receipt.grant.proposal == proposal and receipt.call_id == "check-1"
            handle = super().launch(operation_id, request)
            if lost and not failure:
                raise AmbiguousLaunch(handle)
            return handle
        def readback(self, handle):
            if state == "poll.sqlite" and not monitor_results:
                raise OSError("lost first poll")
            if (state in ("cancellation.sqlite", "cleanup.sqlite")
                    and threading.get_ident() == dispatch_thread and not monitor_results):
                return ProcessObservation()
            return super().readback(handle)
        def cancel(self, handle):
            if state == "cancellation.sqlite":
                raise cancellation_error
            if state != "cleanup.sqlite":
                return super().cancel(handle)
    def compose(store):
        observations = ToolObservations()
        def select(item):
            return GrantSelection("approval", 1) if item["call_id"] == "check-1" else None
        tools = WorldTools(session_id="chat", store=store, grants=GrantStore("grant.sqlite"),
                           tools=[definition], observations=observations, clock=lambda: 110, select_grant=select)
        runner = DurableStreamingTurnRunner(client, store, tools=tools, tool_observations=observations)
        return tools, runner
    def blocked(runner):
        try:
            runner.run("chat", "Verify once", model="fixture", max_tool_rounds=1)
        except (TurnError, DurableStreamingTurnError) as error:
            assert error.code == "needs_reconciliation", error
        else:
            raise AssertionError("unsettled launch allowed publication")
    def assert_exit(native):
        assert (native["operation_id"], native["state"], native["error"]) == ("verify-7", "exited", None)
        assert type(native["exit_code"]) is int and native["exit_code"] == 0
        assert native["direct_child_exited"] is True and native["descendants_quiescent"] is True
        assert native["stdout"]["eof"] is True and native["stderr"]["eof"] is True
        assert base64.b64decode(native["stdout"]["base64"]) == b"verified"
        assert native["stderr"]["observed_bytes"] == 0
        assert native["deadline_exceeded"] is (state in ("cancellation.sqlite", "cleanup.sqlite"))
    def read_exit():
        deadline = time.monotonic() + 5
        while True:
            current = world.read_process("verify-7")
            if current["state"] == "exited":
                return current
            assert time.monotonic() < deadline, current
            time.sleep(0.01)
    concurrent_reads = []
    def monitor_lock_release(frame, event, function):
        if (frame.f_code is ProcessWorld.run_process.__code__ and event == "c_return"
                and function.__name__ == "__exit__" and launches and not concurrent_reads):
            concurrent_reads.append(reader.submit(read_exit).result(timeout=7))
    with Verifier() as provider, ThreadPoolExecutor(max_workers=1) as reader:
        world = MonitoredWorld(provider, authorize=authorize)
        definition = process_world_tool(world, binding="local:verify:v1:" + revision)
        with TurnStore(state) as store:
            store.create_session("chat")
            tools, runner = compose(store)
            proposal = tools.proposal("run_process", arguments)
            grant = grant_permission(proposal, source="user", user_event_id="approved-verify-7",
                                     grant_id="approval", now=100, expires_at=200, one_use=True)
            tools.grants.create(grant)
            assert not admissions and not launches and not tools.observations.events()
            with tools.bind_stream(runner):
                if state == "concurrent.sqlite":
                    sys.setprofile(monitor_lock_release)
                    try:
                        blocked(runner)
                    finally:
                        sys.setprofile(None)
                    concurrent_exit, = concurrent_reads
                    assert_exit(concurrent_exit)
                elif lost:
                    blocked(runner)
                    if failure:
                        assert_exit(monitor_results[0].result(timeout=7))
                else:
                    result = runner.run("chat", "Verify once", model="fixture", max_tool_rounds=1)
                    answer = result.publication["messages"][-1]
                    assert answer == {"role": "assistant", "content": "Verified once."}
                    print(answer["content"])
            attempted, terminal = tools.observations.events()
            assert attempted["phase"] == "attempted" and attempted["call"] == terminal["call"]
            native = json.loads(terminal["result"]["output"])
        with TurnStore(state) as store:
            tools, runner = compose(store)
            saved, = runner.recover("chat")
            effects = saved["effects"]
            original, = [effect for effect in effects if effect["call_id"] == "check-1"]
            publication, = [effect for effect in effects if effect["tool_call"]["type"] == "stream_publication"]
            admission, = [effect for effect in effects if effect["tool_call"]["type"] == "world_admission"]
            evidence = admission["result"]["evidence"]
            assert evidence["arguments"] == arguments and evidence["binding"] == definition.binding
            assert evidence["active_publication"]["effect_id"] == publication["effect_id"]
            assert evidence["claim"]["attempt_id"] == original["effect_id"]
            receipts = tools.grants.list_receipts("chat", max_receipts=1, max_bytes=4096)
            receipt, = receipts
            assert (receipt.attempt_id, receipt.call_id, receipt.revision) == (original["effect_id"], "check-1", 2)
            assert receipt.grant.grant_id == grant.grant_id and receipt.grant.proposal == proposal
            assert receipt.grant.one_use and receipt.grant.consumed_at == 110
            if lost:
                assert saved["status"] == "needs_reconciliation" and saved["response"] is None
                assert [effect for effect in effects if effect["status"] == "unknown"] == [publication, original]
                assert original["result"] is None and publication["result"] is None and store.messages("chat") == []
                diagnostic, = [effect for effect in effects if effect["tool_call"]["type"] == "dispatch_observation"]
                assert diagnostic["tool_call"]["arguments"]["effect_id"] == original["effect_id"]
                assert diagnostic["result"] == {"dispatch": terminal, "result": terminal["result"]}
                assert terminal["phase"] == "failed" and terminal["handler_started"] is True
                if state == "cancellation.sqlite":
                    assert native == {"error": {"code": "handler_error", "message":
                        "Handler raised an exception; effects may have occurred.", "exception_type": "OSError"}}
                    assert "registry_observation" not in terminal
                    native, = native_failures
                else:
                    assert terminal["registry_observation"] == {**attempted, "phase": "completed", "handler_started": True,
                                                                "result": terminal["result"]}
                assert (native["operation_id"], native["state"], native["error"]) == ("verify-7", "unknown", failure or "acceptance_unknown")
                if state in ("cancellation.sqlite", "cleanup.sqlite"):
                    assert native["cancellation_requested"] and native["deadline_exceeded"]
                row, = store.recovery_page("chat", limit=1, max_effects=16, max_bytes=100000)["rows"]
                report = tools.inspect_admission(row, turn_id=saved["turn_id"],
                                                effect_id=original["effect_id"], max_effects=16)
                assert (report.state, report.action, report.receipt) == ("admission_observed", "await_readback", receipt)
                assert report.diagnostic == diagnostic["result"] and report.output == terminal["result"]
                assert store.recovery_page("chat", limit=1, max_effects=16, max_bytes=100000)["rows"] == [row]
                direct = TurnRunner(client, tools, store, tool_observations=tools.observations)
                blocked(direct)
                with tools.bind_stream(runner):
                    blocked(runner)
                readback = read_exit()
                assert_exit(readback)
                with tools.bind_stream(runner):
                    blocked(runner)
                assert runner.recover("chat") == [saved] and not tools.observations.events()
                print(f"operation={readback['operation_id']} grants={len(receipts)} "
                      f"launches={len(launches)} status={saved['status']}")
            else:
                assert saved["status"] == "published" and publication["status"] == "observed"
                assert original["result"] == {"dispatch": terminal, "result": terminal["result"]}
                assert terminal["phase"] == "completed" and native == world.read_process("verify-7")
                assert_exit(native)
            assert admissions == [(expected, revision)] and launches == [("verify-7", expected)]


def run_installed_verifier(tmp_path, installed_cli, responses_server, *, state):
    lost = state != "settled.sqlite"
    _, target = installed_cli
    base, requests, replies = responses_server
    base = base.removesuffix("/v1") + "/verify/v1"
    (tmp_path / "note.txt").write_bytes(b"verified")
    arguments = verification_arguments(tmp_path, hashlib.sha256(b"verified").hexdigest())
    item = tool_call("check-1", "run_process", json.dumps(arguments))
    replies.append(sse_reply(sse_wire(tool_stream(item, identity="verification"))))
    if not lost:
        replies.append(sse_reply(sse_wire(events("answer", "Verified once."))))
    script = "\n".join(["import sys", f"VERIFY_SOURCE = {VERIFY_SOURCE!r}", inspect.getsource(verification_arguments),
                        inspect.getsource(installed_verifier), "installed_verifier()"])
    run = subprocess.run([sys.executable, "-I", "-S", "-B", "-W", "error", "-c", script, str(target), base, state],
                         cwd=tmp_path, capture_output=True, text=True, encoding="utf-8", timeout=60,
                         creationflags=subprocess.CREATE_NO_WINDOW)
    print(run.stdout, end="")
    assert run.returncode == 0 and not run.stderr, run.stderr
    assert [request["path"] for request in requests] == ["/verify/v1/responses"] * (1 if lost else 2)
    assert all(request["body"]["stream"] is True for request in requests)
    first = requests[0]["body"]
    assert first["input"] == [{"role": "user", "content": "Verify once"}]
    assert [spec["name"] for spec in first["tools"]] == ["run_process"]
    assert (tmp_path / "verified.txt").read_bytes() == b"verified\n"
    assert (tmp_path / "note.txt").read_bytes() == b"verified"
    with closing(sqlite3.connect(tmp_path / "grant.sqlite")) as database:
        assert database.execute("SELECT call_id FROM plaino_grant_receipts").fetchall() == [("check-1",)]
    with closing(sqlite3.connect(tmp_path / state)) as database:
        assert database.execute("SELECT response_json IS NOT NULL FROM turns").fetchall() == [(not lost,)]
        (original, result), = database.execute("SELECT tool_call_json, result_json FROM effects WHERE call_id='check-1'")
        assert json.loads(original) == item
        if lost:
            assert result is None and database.execute("SELECT * FROM messages").fetchall() == []
        else:
            output = json.loads(result)["result"]
            assert output["call_id"] == "check-1" and output["type"] == "function_call_output"
            assert requests[1]["body"] == {**first, "input": [output], "previous_response_id": "verification"}
            assert database.execute("SELECT count(*) FROM messages WHERE role='assistant'").fetchone() == (1,)


def test_granted_native_verifier_lost_acknowledgement(tmp_path, installed_cli, responses_server):
    run_installed_verifier(tmp_path, installed_cli, responses_server, state="verify.sqlite")


@pytest.mark.parametrize("state", ["concurrent.sqlite", "poll.sqlite", "cancellation.sqlite", "cleanup.sqlite"])
def test_concurrent_readback_cannot_settle_granted_launch(tmp_path, installed_cli, responses_server, state):
    run_installed_verifier(tmp_path, installed_cli, responses_server, state=state)


def test_granted_native_verifier_continues_once(tmp_path, installed_cli, responses_server):
    run_installed_verifier(tmp_path, installed_cli, responses_server, state="settled.sqlite")

class CatalogueReader:
    """Retained reader: neither exhaustion nor GC releases its real handle."""

    def __init__(self, path, entries, *, failure=None, cleanup=None):
        self.handle = path.open("wb")
        self.entries = iter(entries)
        self.failure = failure
        self.cleanup = cleanup
        self.acquisitions = 0
        self.reads = 0
        self.closes = 0
        self.primary_at_close = None
        self.primary_cause_at_close = None

    def __iter__(self):
        self.acquisitions += 1
        return self

    def __next__(self):
        self.reads += 1
        try:
            return next(self.entries)
        except StopIteration:
            if self.failure is not None:
                raise self.failure
            raise

    def close(self):
        self.closes += 1
        self.primary_at_close = sys.exc_info()[1]
        if self.primary_at_close is not None:
            self.primary_cause_at_close = self.primary_at_close.__cause__
        self.handle.close()
        return self.cleanup() if self.cleanup is not None else None


class RetainedCatalogue:
    def __init__(self, reader, acquisition_error=None):
        self.reader = reader
        self.acquisition_error = acquisition_error
        self.acquisitions = 0
        self.closes = 0

    def __iter__(self):
        self.acquisitions += 1
        if self.acquisition_error is not None:
            raise self.acquisition_error
        return self.reader

    def close(self):
        self.closes += 1
        pytest.fail("construction closed the iterable wrapper")


@pytest.fixture
def catalogue_case(harness, tmp_path):
    h = harness

    class Case:
        def __init__(self):
            self.counts = dict.fromkeys(("preflight", "execute", "selection", "clock", "observation"), 0)
            self.catalogues = []
            self.parameters = schema(value="string")
            self.definitions = [
                WorldTool("z_selected", "Read café 🙂", self.parameters, "read", "catalogue:β/2",
                          self.preflight, self.execute),
                WorldTool("a_selected", "Inspect 日本語", schema(), "read", "catalogue:α/1",
                          self.preflight, self.execute),
            ]

        def preflight(self, **arguments):
            self.counts["preflight"] += 1

        def execute(self, **arguments):
            self.counts["execute"] += 1
            return {"selected": arguments["value"]}

        def select(self, item):
            self.counts["selection"] += 1
            return h.selected.get(item["call_id"])

        def clock(self):
            self.counts["clock"] += 1
            return 110

        def observe(self, item):
            self.counts["observation"] += 1

        def compose(self, tools):
            case = self

            class Observations(ToolObservations):
                def __call__(self, item):
                    case.observe(item)
                    super().__call__(item)

            h.observations = Observations()
            return WorldTools(session_id="chat", store=h.store, grants=h.grants, tools=tools,
                              select_grant=self.select, observations=h.observations, clock=self.clock)

        def catalogue(self, entries=None, **kwargs):
            path = tmp_path / f"catalogue-{len(self.catalogues)}.tmp"
            reader = CatalogueReader(path, self.definitions if entries is None else entries, **kwargs)
            catalogue = RetainedCatalogue(reader)
            self.catalogues.append(catalogue)
            return catalogue

        def records(self):
            # Reopen both canonical databases, including admissions and receipts.
            with TurnStore(h.db, read_only=True) as store:
                turns = (store.messages("chat"), store.events("chat"), store.recover("chat"))
            grants = GrantStore(h.grants.db_path, read_only=True)
            return (turns, grants.list_grants("chat", max_grants=100, max_bytes=100000),
                    grants.list_receipts("chat", max_receipts=100, max_bytes=100000))

        def assert_idle(self, before):
            assert self.counts == dict.fromkeys(self.counts, 0)
            assert self.records() == before

        def assert_released(self, catalogue, reads, *, direct_reader=False):
            assert (catalogue.acquisitions, catalogue.closes) == (0 if direct_reader else 1, 0)
            assert catalogue.reader.acquisitions == (1 if direct_reader else 0)
            assert (catalogue.reader.reads, catalogue.reader.closes) == (reads, 1)
            assert catalogue.reader.handle.closed
            with pytest.raises(ValueError):
                catalogue.reader.handle.fileno()
            path = Path(catalogue.reader.handle.name)
            path.rename(path.with_suffix(".released"))

    case = Case()
    # A real unused one-use grant makes accidental admission/consumption visible.
    h.permit(call("inspect", {"path": "note.txt"}))
    try:
        yield case
    finally:
        for catalogue in case.catalogues:
            catalogue.reader.handle.close()


@pytest.mark.parametrize("direct_reader", [False, True], ids=["wrapper", "direct_reader"])
def test_catalogue_reader_release_preserves_selection_and_authorized_turn(catalogue_case, harness,
                                                                         direct_reader):
    case, h = catalogue_case, harness
    before = case.records()
    catalogue = case.catalogue()
    h.tools = case.compose(catalogue.reader if direct_reader else catalogue)
    case.assert_released(catalogue, 3, direct_reader=direct_reader)
    case.assert_idle(before)
    expected_schema = schema(value="string")
    case.parameters["properties"]["value"]["type"] = "integer"
    assert h.tools.specifications() == [
        {"type": "function", "name": "z_selected", "description": "Read café 🙂",
         "parameters": expected_schema, "strict": False},
        {"type": "function", "name": "a_selected", "description": "Inspect 日本語",
         "parameters": schema(), "strict": False},
    ]
    arguments = {"value": "approved café"}
    scope = {"schema": "plaino.world.scope/1", "name": "z_selected", "binding": "catalogue:β/2",
             "parameters": expected_schema, "effect": "read", "arguments": arguments}
    digest = hashlib.sha256(json.dumps(scope, sort_keys=True, ensure_ascii=True,
                                      separators=(",", ":")).encode("ascii")).hexdigest()
    proposal = PermissionProposal("chat", f"z_selected@sha256:{digest}", "read")
    assert h.tools.proposal("z_selected", arguments) == proposal
    item = call("z_selected", arguments, "selected-1")
    grant_id = h.permit(item, proposal=proposal)
    h.runner(FixtureModel(item)).run("chat", "Read the approved selected value")
    assert case.counts == {"preflight": 2, "execute": 1, "selection": 1, "clock": 2, "observation": 2}
    assert catalogue.reader.closes == 1
    h.reopen()
    turn, = h.store.recover("chat")
    original, = [effect for effect in turn["effects"] if effect["tool_call"] == item]
    admission, = [effect for effect in turn["effects"] if effect["tool_call"]["type"] == "world_admission"]
    assert turn["status"] == "published"
    assert json.loads(original["result"]["output"]) == {"selected": "approved café"}
    evidence = admission["result"]["evidence"]
    assert evidence == admission["tool_call"]["arguments"]
    assert (evidence["binding"], evidence["arguments"], evidence["permission"]["tool_name"]) == (
        "catalogue:β/2", arguments, proposal.tool_name)
    receipt = h.grants.get_receipt(original["effect_id"], "selected-1")
    assert (receipt.grant.grant_id, receipt.revision, receipt.grant.consumed_at) == (grant_id, 2, 110)
    assert evidence["claim"]["attempt_id"] == original["effect_id"]


def test_catalogue_plain_sequences_and_empty_readers_remain_usable(catalogue_case):
    case = catalogue_case
    before = case.records()
    for entries in (case.definitions, tuple(case.definitions), [], ()):
        world = case.compose(entries)
        assert [item["name"] for item in world.specifications()] == [tool.name for tool in entries]
    catalogue = case.catalogue([])
    assert case.compose(catalogue).specifications() == []
    case.assert_released(catalogue, 1)
    case.assert_idle(before)


@pytest.mark.parametrize("failure", [
    "duplicate", "iteration", "schema", "cleanup", "combined", "iteration_cleanup",
])
def test_catalogue_reader_failures_release_once_and_preserve_primary(catalogue_case, failure):
    case = catalogue_case
    before = case.records()
    iteration_error = RuntimeError("known iteration failure")
    cleanup_error = OSError("known cleanup failure")

    def fail_cleanup():
        raise cleanup_error

    entries = case.definitions[:1]
    if failure in ("duplicate", "combined"):
        entries = [entries[0], entries[0], case.definitions[1]]
    elif failure == "schema":
        entries = [replace(entries[0], parameters={"type": "unsupported"}), case.definitions[1]]
    catalogue = case.catalogue(entries,
                               failure=iteration_error if failure.startswith("iteration") else None,
                               cleanup=fail_cleanup if failure in ("cleanup", "combined", "iteration_cleanup") else None)
    with pytest.raises((ValueError, RuntimeError, OSError)) as caught:
        case.compose(catalogue)
    if failure == "cleanup":
        assert caught.value is cleanup_error
    else:
        assert caught.value is catalogue.reader.primary_at_close
        if failure.startswith("iteration"):
            assert caught.value is iteration_error
        elif failure in ("duplicate", "combined"):
            assert str(caught.value) == "select only one binding per tool name"
        assert caught.value.__cause__ is (
            cleanup_error if failure in ("combined", "iteration_cleanup")
            else catalogue.reader.primary_cause_at_close)
    case.assert_released(catalogue, 1 if failure == "schema" else 2)
    case.assert_idle(before)


def test_catalogue_acquisition_failure_does_not_close_unacquired_reader(catalogue_case):
    case = catalogue_case
    before = case.records()
    catalogue = case.catalogue()
    error = RuntimeError("known acquisition failure")
    catalogue.acquisition_error = error
    with pytest.raises(RuntimeError) as caught:
        case.compose(catalogue)
    assert caught.value is error
    assert (catalogue.acquisitions, catalogue.closes) == (1, 0)
    assert catalogue.reader.acquisitions == 0
    assert (catalogue.reader.reads, catalogue.reader.closes) == (0, 0)
    assert not catalogue.reader.handle.closed
    case.assert_idle(before)


@pytest.mark.parametrize("kind", ["awaitable", "coroutine", "suspended_coroutine", "generator", "async_generator"])
@pytest.mark.parametrize("admission_failure", [False, True])
def test_catalogue_deferred_cleanup_is_rejected_without_running_work(catalogue_case, kind, admission_failure):
    case = catalogue_case
    before = case.records()
    events = []

    class Awaitable:
        def __await__(self):
            events.append("awaited")
            yield None

    async def coroutine():
        events.append("coroutine started")
        try:
            await Awaitable()
        finally:
            events.append("coroutine finalized")

    def generator():
        try:
            events.append("generator started")
            yield None
        finally:
            events.append("generator finalized")

    async def async_generator():
        events.append("async generator started")
        yield None

    if kind == "awaitable":
        work = Awaitable()
    elif kind in ("coroutine", "suspended_coroutine"):
        work = coroutine()
        if kind == "suspended_coroutine":
            work.send(None)
    elif kind == "generator":
        work = generator()
        next(work)  # Closing this suspended generator would run its finally.
    else:
        work = async_generator()
    original_events = list(events)
    entries = case.definitions[:1]
    primary = RuntimeError("known primary failure") if admission_failure else None
    catalogue = case.catalogue(entries, failure=primary, cleanup=lambda: work)
    try:
        with pytest.raises((RuntimeError, TypeError)) as caught:
            case.compose(catalogue)
        if primary is not None:
            assert caught.value is primary
            cleanup_error = caught.value.__cause__
        else:
            cleanup_error = caught.value
        assert type(cleanup_error) is TypeError
        assert str(cleanup_error) == "catalogue reader close must complete synchronously"
        assert cleanup_error.args == ("catalogue reader close must complete synchronously",)
        assert events == original_events
        if kind == "coroutine":
            assert inspect.getcoroutinestate(work) == inspect.CORO_CLOSED
        elif kind == "suspended_coroutine":
            assert inspect.getcoroutinestate(work) == inspect.CORO_SUSPENDED
        elif kind == "generator":
            assert inspect.getgeneratorstate(work) == inspect.GEN_SUSPENDED
        elif kind == "async_generator":
            assert work.ag_frame is not None
        case.assert_released(catalogue, 2)
        case.assert_idle(before)
    finally:
        # Producer-owned teardown, only after observing construction's behavior.
        if inspect.iscoroutine(work) or inspect.isgenerator(work):
            work.close()
        elif inspect.isasyncgen(work):
            with closing(work.aclose()) as cleanup:
                with pytest.raises(StopIteration):
                    cleanup.send(None)


def test_deep_dispatch_is_rejected_before_accessing_a_store():
    # Pinned reproducer: the old capture recurses through 1200 dictionaries
    # and raises RecursionError before it can access this absent store.
    world = WorldTools(session_id="chat", store=None, grants=None, tools=[],
                       select_grant=lambda item: None, observations=ToolObservations())
    item = {"PRIVATE_PAYLOAD": None}
    for _ in range(1200):
        item = {"nested": item}
    with pytest.raises(ValueError) as failure:
        world.dispatch(item)
    assert str(failure.value) == "JSON value exceeds maximum depth"


def test_invalid_cancellation_is_rejected_before_definitions_or_boundaries():
    def definitions():
        pytest.fail("invalid cancellation consumed tool definitions")
        yield

    class Boundary:
        def __getattr__(self, name):
            pytest.fail("invalid cancellation touched a boundary")

    for invalid in (False, object(), {"requested": True}):
        with pytest.raises(TypeError, match="CancellationToken or None"):
            WorldTools(session_id="chat", store=Boundary(), grants=Boundary(),
                       tools=definitions(), select_grant=Boundary(), observations=Boundary(),
                       cancellation=invalid)


@pytest.mark.parametrize("boundary", ["dispatch", "selection", "admission", "final_clock", None])
def test_cancellation_admission_checkpoints_preserve_exact_receipts(harness, monkeypatch, boundary):
    h = harness
    token = CancellationToken(turn_id="turn-1")
    item = call("edit", {"path": "note.txt", "revision": file_revision(b"old\n"), "text": "new\n"})
    counts = {"preflight": 0, "selection": 0, "clock": 0, "entry": 0}
    native = h.providers.tools()[2]

    def preflight(**arguments):
        counts["preflight"] += 1
        native.preflight(**arguments)

    def execute(**arguments):
        counts["entry"] += 1
        return native.execute(**arguments)

    def select(item):
        counts["selection"] += 1
        if boundary == "selection":
            token.request("host stopped during grant selection")
        return h.selected[item["call_id"]]

    def clock():
        counts["clock"] += 1
        if boundary == "final_clock" and counts["clock"] == 2:
            assert counts["preflight"] == 2
            token.request("host stopped at final lifecycle read")
        return 110

    record = h.store.record_observation

    def observe(turn_id, effect_id, result):
        receipt = record(turn_id, effect_id, result)
        if boundary == "admission" and result.get("type") == "world_admission":
            with TurnStore(h.db, read_only=True) as independent:
                admission = independent.recover("chat")[0]["effects"][-1]
                assert admission["effect_id"] == "effect-1:world-admission"
                assert admission["status"] == "observed"
            token.request("host stopped after admission committed")
        return receipt

    monkeypatch.setattr(h.store, "record_observation", observe)
    h.tools = WorldTools(session_id="chat", store=h.store, grants=h.grants,
                         tools=[replace(native, preflight=preflight, execute=execute)],
                         select_grant=select, observations=h.observations, clock=clock,
                         cancellation=token)
    grant_id = h.permit(item)
    assert h.tools.specifications()[0]["name"] == "edit"
    assert not token.requested
    assert counts == {"preflight": 0, "selection": 0, "clock": 0, "entry": 0}
    assert h.store.events("chat") == []
    if boundary == "dispatch":
        token.request("host stopped before dispatch")
    result = h.owned_dispatch(item)
    expected = ({"path": "note.txt", "revision": file_revision(b"new\n"), "applied": True}
                if boundary is None else refusal("cancelled"))
    assert result == {"type": "function_call_output", "call_id": "call-1",
                      "output": json.dumps(expected, separators=(",", ":"))}
    expected_counts = {
        "dispatch": (0, 0, 0, 0), "selection": (1, 1, 0, 0),
        "admission": (1, 1, 1, 0), "final_clock": (2, 1, 2, 0), None: (2, 1, 2, 1),
    }
    assert tuple(counts.values()) == expected_counts[boundary]
    assert (h.root / "note.txt").read_bytes() == (b"new\n" if boundary is None else b"old\n")
    assert not token.snapshot().stopped
    assert not token.snapshot().external_outcome_unknown
    h.reopen()
    turn, = h.store.recover("chat")
    original = turn["effects"][0]
    assert (turn["turn_id"], original["effect_id"], original["tool_call"]) == ("turn-1", "effect-1", item)
    assert (original["status"], original["result"]) == ("observed", result)
    receipt = h.grants.get_receipt("effect-1", "call-1")
    if boundary in ("dispatch", "selection"):
        assert receipt is None
        assert h.grants.get(grant_id).grant.consumed_at is None
        assert len(turn["effects"]) == 1
    else:
        assert (receipt.attempt_id, receipt.call_id, receipt.grant.grant_id,
                receipt.revision, receipt.claimed_at, receipt.grant.consumed_at) == (
                    "effect-1", "call-1", grant_id, 2, 110, 110)
        assert h.grants.get(grant_id).grant.consumed_at == 110
        admission, = turn["effects"][1:]
        assert (admission["effect_id"], admission["status"]) == ("effect-1:world-admission", "observed")
        evidence = admission["result"]["evidence"]
        assert evidence == admission["tool_call"]["arguments"]
        assert (evidence["effect_id"], evidence["attempt_id"], evidence["call_id"]) == (
            "effect-1", "effect-1", "call-1")
        assert evidence["arguments"] == json.loads(item["arguments"])
        assert evidence["claim"]["grant"]["grant_id"] == grant_id
    with pytest.raises(WorldDispatchError, match="already_observed"):
        h.tools.dispatch(item)
    assert counts["entry"] == (1 if boundary is None else 0)


def test_cancellation_after_provider_entry_keeps_real_edit_unknown_after_reopen(harness):
    h = harness
    token = CancellationToken()
    entered = []
    native = h.providers.tools()[2]

    def lose_ack(**arguments):
        entered.append(arguments)
        token.request("stop after provider entry")
        native.execute(**arguments)
        raise TimeoutError("lost acknowledgement after file change")

    h.tools = WorldTools(session_id="chat", store=h.store, grants=h.grants,
                         tools=[replace(native, execute=lose_ack)],
                         select_grant=lambda item: h.selected[item["call_id"]],
                         observations=h.observations, clock=lambda: 110, cancellation=token)
    item = call("edit", {"path": "note.txt", "revision": file_revision(b"old\n"), "text": "new\n"})
    grant_id = h.permit(item)
    model = FixtureModel(item)
    with pytest.raises(TurnError, match="reconciliation"):
        h.runner(model).run("chat", "Apply the approved edit")
    assert len(model.requests) == len(entered) == 1
    assert (h.root / "note.txt").read_bytes() == b"new\n"
    assert token.requested and not token.snapshot().stopped
    h.reopen()
    turn, = h.store.recover("chat")
    original, = [e for e in turn["effects"] if e["tool_call"] == item]
    assert (original["status"], original["result"]) == ("unknown", None)
    admission, = [e for e in turn["effects"] if e["tool_call"]["type"] == "world_admission"]
    assert admission["status"] == "observed"
    assert h.grants.get_receipt(original["effect_id"], "call-1").grant.grant_id == grant_id
    successor = call("edit", {"path": "note.txt", "revision": file_revision(b"new\n"), "text": "new\n"}, "call-2")
    successor_grant = h.permit(successor)
    next_model = FixtureModel(successor)
    with pytest.raises(TurnError, match="reconciliation"):
        h.runner(next_model).run("chat", "Try a conflicting successor")
    with pytest.raises(WorldDispatchError, match="needs_reconciliation"):
        h.tools.dispatch(item)
    assert next_model.requests == []
    assert h.grants.get(successor_grant).grant.consumed_at is None
    assert len(entered) == 1
    assert (h.root / "note.txt").read_bytes() == b"new\n"


def test_shared_stream_token_cancels_admission_without_settling_publication(harness, monkeypatch):
    h = harness
    token = CancellationToken()
    h.tools = WorldTools(session_id="chat", store=h.store, grants=h.grants,
                         tools=h.providers.tools(), select_grant=lambda item: h.selected[item["call_id"]],
                         observations=h.observations, clock=lambda: 110, cancellation=token)
    item = tool_call("edit-1", "edit", json.dumps({
        "path": "note.txt", "revision": file_revision(b"old\n"), "text": "new\n"}))
    grant_id = h.permit(item)
    record = h.store.record_observation

    def observe(turn_id, effect_id, result):
        receipt = record(turn_id, effect_id, result)
        if result.get("type") == "world_admission":
            token.request("stop after admission commit")
        return receipt

    monkeypatch.setattr(h.store, "record_observation", observe)
    stream = tool_stream(item)
    with round_provider(stream) as (base, requests):
        durable = DurableStreamingTurnRunner(ResponsesClient(base, timeout=3), h.store, tools=h.tools,
                                             tool_observations=h.observations)
        with h.tools.bind_stream(durable), pytest.raises(DurableStreamingTurnError) as caught:
            durable.run("chat", "Apply this edit", cancellation=token)
        assert caught.value.code == "cancelled"
        assert len(requests) == 1
        assert h.providers.executed == []
        assert (h.root / "note.txt").read_bytes() == b"old\n"
        h.reopen()
        turn, = h.store.recover("chat")
        models = [e for e in turn["effects"] if e["tool_call"]["type"] == "model_request"]
        assert models[0]["result"]["raw_evidence"] == stream
        assert models[0]["status"] == "observed"
        # The runner can retain an unentered continuation attempt; it sends none.
        assert all(e["status"] == "unknown" for e in models[1:])
        original, = [e for e in turn["effects"] if e["tool_call"] == item]
        expected = {"type": "function_call_output", "call_id": "edit-1",
                    "output": json.dumps(refusal("cancelled"), separators=(",", ":"))}
        assert original["status"] == "observed"
        assert original["result"]["result"] == expected
        admission, = [e for e in turn["effects"] if e["tool_call"]["type"] == "world_admission"]
        assert admission["status"] == "observed"
        evidence = admission["result"]["evidence"]
        assert evidence == admission["tool_call"]["arguments"]
        assert evidence["effect_id"] == evidence["attempt_id"] == original["effect_id"]
        assert evidence["call_id"] == "edit-1"
        receipt = h.grants.get_receipt(original["effect_id"], "edit-1")
        assert (receipt.grant.grant_id, receipt.grant.consumed_at) == (grant_id, 110)
        marker, = [e for e in turn["effects"] if e["tool_call"]["type"] == "stream_publication"]
        assert (marker["status"], marker["result"], turn["response"]) == ("unknown", None, None)
        assert evidence["active_publication"]["effect_id"] == marker["effect_id"]
        assert h.store.messages("chat") == []
        assert publication_counts(h.db) == (0, 0)
        reopened = DurableStreamingTurnRunner(ResponsesClient(base, timeout=3), h.store, tools=h.tools,
                                              tool_observations=h.observations)
        with pytest.raises(DurableStreamingTurnError, match="reconciliation"):
            reopened.run("chat", "Do not replay")
        assert len(requests) == 1
        assert not token.snapshot().stopped


def test_installed_world_cancellation_reopens_admission_outside_checkout(tmp_path):
    root = Path(__file__).resolve().parents[1]
    wheels, target = tmp_path / "wheels", tmp_path / "installed"

    def run(*arguments):
        result = subprocess.run([sys.executable, *map(str, arguments)], cwd=tmp_path,
                                capture_output=True, text=True, encoding="utf-8", timeout=120)
        assert result.returncode == 0, result.stdout + result.stderr
        return result.stdout

    run("-m", "pip", "wheel", "--no-cache-dir", "--no-index", "--no-deps", "--no-build-isolation",
        "--wheel-dir", wheels, root)
    wheel, = wheels.glob("*.whl")
    run("-m", "pip", "install", "--no-cache-dir", "--no-index", "--no-deps", "--target", target, wheel)
    probe = r'''
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import plaino.cancellation as cancellation
import plaino.world_tools as world
from plaino.grant_store import GrantStore
from plaino.session import ToolObservations
from plaino.store import TurnStore
from plaino.tool_permissions import grant_permission
assert not Path.cwd().is_relative_to(Path(sys.argv[2]))
for module in (world, cancellation):
    assert Path(module.__file__).resolve().is_relative_to(Path(sys.argv[1]))
token = cancellation.CancellationToken(turn_id="turn")
entered = []
original = b"literal original\r\n\x00\xff"
path = Path("note.bin")
path.write_bytes(original)

class AdmissionStore(TurnStore):
    def record_observation(self, turn_id, effect_id, result):
        receipt = super().record_observation(turn_id, effect_id, result)
        if result.get("type") == "world_admission":
            with TurnStore("turns.sqlite", read_only=True) as independent:
                admission = independent.recover("chat")[0]["effects"][-1]
                assert admission["status"] == "observed"
            token.request("host stopped after commit")
        return receipt

def execute(text):
    entered.append(text)
    path.write_bytes(text.encode())
    return {"applied": True}

definition = world.WorldTool("edit", "Edit one file", {
    "type": "object", "properties": {"text": {"type": "string"}},
    "required": ["text"], "additionalProperties": False},
    "write", "installed-edit-v1", lambda text: None, execute)
item = {"type": "function_call", "call_id": "call", "name": "edit", "arguments": '{"text":"new"}'}
grants = GrantStore("grants.sqlite")
def compose(store):
    return world.WorldTools(session_id="chat", store=store, grants=grants, tools=[definition],
        select_grant=lambda call: world.GrantSelection("grant", 1),
        observations=ToolObservations(), clock=lambda: 110, cancellation=token)

with AdmissionStore("turns.sqlite") as store:
    store.create_session("chat")
    tools = compose(store)
    proposal = tools.proposal("edit", {"text": "new"})
    grants.create(grant_permission(proposal, source="user", user_event_id="authorize",
        grant_id="grant", now=100, expires_at=200, one_use=True))
    store.begin_turn("chat", "turn", {"model": "fixture"})
    store.record_attempt("turn", "effect", item)
    result = tools.dispatch(item)
    assert result["type"] == "function_call_output" and result["call_id"] == "call"
    assert json.loads(result["output"]) == {"error": {"code": "cancelled",
        "message": "World tool refused before provider execution."}}
    store.record_observation("turn", "effect", result)
grants = GrantStore("grants.sqlite")
with TurnStore("turns.sqlite") as store:
    turn, = store.recover("chat")
    effect, admission = turn["effects"]
    assert (turn["turn_id"], effect["effect_id"], effect["tool_call"]) == ("turn", "effect", item)
    assert (effect["status"], effect["result"]) == ("observed", result)
    assert (admission["effect_id"], admission["status"]) == ("effect:world-admission", "observed")
    evidence = admission["result"]["evidence"]
    assert evidence == admission["tool_call"]["arguments"]
    assert (evidence["effect_id"], evidence["attempt_id"], evidence["call_id"]) == ("effect", "effect", "call")
    assert evidence["arguments"] == {"text": "new"}
    receipt = grants.get_receipt("effect", "call")
    assert (receipt.grant.grant_id, receipt.revision, receipt.grant.consumed_at) == ("grant", 2, 110)
    assert grants.get("grant").grant.consumed_at == 110
    try:
        compose(store).dispatch(item)
    except world.WorldDispatchError as error:
        assert error.code == "already_observed"
    else:
        raise AssertionError("reopened call replayed")
assert entered == [] and path.read_bytes() == original
assert token.requested and not token.snapshot().stopped
print("installed cancellation: zero entries; original bytes; admission and spent receipt retained")
'''
    assert run("-I", "-S", "-c", probe, target, root).strip() == (
        "installed cancellation: zero entries; original bytes; admission and spent receipt retained")


def test_capture_has_inclusive_depth_limits_for_scalars_containers_and_keys():
    for leaf, wrappers in ((None, 64), ([], 64), ({}, 64), ({"leaf": None}, 63)):
        # Root is depth zero. The nonempty dict needs room for key/value at 64.
        value = leaf
        for _ in range(wrappers):
            value = [value]
        assert _capture(value) == value
        with pytest.raises(ValueError) as failure:
            _capture([value])
        assert str(failure.value) == "JSON value exceeds maximum depth"


def test_capture_counts_keys_and_repeated_shared_occurrences_at_exact_node_limit():
    # A compact binary DAG with 16 levels expands to 131071 occurrences.
    # Root + two keys + DAG + tail list + 68925 nulls = 200000 nodes.
    shared = None
    for _ in range(16):
        shared = [shared, shared]
    value = {"left": shared, "right": [None] * 68925}
    captured = _capture(value)
    assert len(captured["right"]) == 68925
    assert captured["left"][0] == captured["left"][1]
    assert captured["left"][0] is not captured["left"][1]
    value["right"].append(None)
    with pytest.raises(ValueError) as failure:
        _capture(value)
    assert str(failure.value) == "JSON value exceeds maximum node count"


def hostile_snapshot(shape):
    marker = "PRIVATE_PAYLOAD"
    if shape == "nodes":
        return [marker] * 200000, "JSON value exceeds maximum node count"
    if shape == "depth":
        value = marker
        for _ in range(65):
            value = [value]
        return value, "JSON value exceeds maximum depth"
    if shape == "shared-binary":
        value = marker
        # Just 40 distinct containers, but far too many serialized occurrences.
        for _ in range(40):
            value = [value, value]
        return value, "JSON value exceeds maximum node count"
    value = {marker: None} if shape == "dict-cycle" else [marker]
    if type(value) is dict:
        value[marker] = value
    else:
        value.append(value)
    return value, "JSON value contains a cycle"


@pytest.mark.parametrize("shape", ["nodes", "depth", "shared-binary", "dict-cycle", "list-cycle"])
def test_hostile_proposals_and_envelopes_leave_authority_and_evidence_untouched(harness, monkeypatch, shape):
    h = harness
    item = call("inspect", {"path": "note.txt"})
    grant_id = h.permit(item)
    entries = []

    def preflight(**arguments):
        entries.append("preflight")

    def select(item):
        entries.append("grant-selector")
        return h.selected[item["call_id"]]

    def provider(**arguments):
        entries.append("provider")

    class Observations(ToolObservations):
        def __call__(self, event):
            entries.append("observer")
            return super().__call__(event)

    h.observations = Observations()
    selected = replace(h.providers.tools()[1], preflight=preflight, execute=provider)
    h.tools = WorldTools(session_id="chat", store=h.store, grants=h.grants, tools=[selected],
                         select_grant=select, observations=h.observations, clock=lambda: 110)
    h.store.begin_turn("chat", "turn-1", {})
    h.store.record_attempt("turn-1", "effect-1", item)
    events, recovery = h.store.events("chat"), h.store.recover("chat")
    grant = h.grants.get(grant_id)
    payload, category = hostile_snapshot(shape)

    def forbidden(*args, **kwargs):
        pytest.fail("hostile input reached serialization or copying")

    # Reject the whole envelope, even non-protocol metadata, before a store read
    # or registry observation. No exponential expansion is allocated by a test.
    with monkeypatch.context() as guard:
        guard.setattr("plaino.world_tools.json.dumps", forbidden)
        guard.setattr("plaino.world_tools.deepcopy", forbidden)
        for submit in (lambda: h.tools.proposal("inspect", {"path": payload}),
                       lambda: h.tools.dispatch({**item, "metadata": payload})):
            with pytest.raises(ValueError) as failure:
                submit()
            assert str(failure.value) == category
    assert entries == []
    assert h.observations.events() == []
    assert h.providers.executed == []
    assert h.store.events("chat") == events
    assert h.store.recover("chat") == recovery
    assert h.grants.get(grant_id) == grant
    assert h.grants.get_receipt("effect-1", "call-1") is None
    h.reopen()
    assert h.store.events("chat") == events
    assert h.store.recover("chat") == recovery
    assert h.grants.get(grant_id) == grant
    assert grant.revision == 1 and grant.grant.consumed_at is None
    assert h.grants.get_receipt("effect-1", "call-1") is None
    assert (h.root / "note.txt").read_bytes() == b"old\n"


@pytest.mark.parametrize("shape", ["nodes", "depth", "shared-binary", "dict-cycle", "list-cycle"])
def test_hostile_selected_schema_is_rejected_during_idle_construction(harness, monkeypatch, shape):
    h = harness
    payload, category = hostile_snapshot(shape)
    # enum permits arbitrary JSON values, so the registry's schema vocabulary
    # does not independently reject an otherwise bounded version of this input.
    selected = replace(h.providers.tools()[1], parameters={"type": "object", "enum": [payload]})
    events = h.store.events("chat")

    def forbidden(*args, **kwargs):
        pytest.fail("schema reached serialization, copying or a callback")

    dumps = json.dumps

    def serialize(value, **kwargs):
        # Construction first captures its small session identity.
        if type(value) is str and value == "chat":
            return dumps(value, **kwargs)
        forbidden()

    with monkeypatch.context() as guard:
        guard.setattr("plaino.world_tools.json.dumps", serialize)
        guard.setattr("plaino.world_tools.deepcopy", forbidden)
        with pytest.raises(ValueError) as failure:
            WorldTools(session_id="chat", store=h.store, grants=h.grants,
                       tools=[replace(selected, preflight=forbidden, execute=forbidden)],
                       select_grant=forbidden, observations=h.observations)
        assert str(failure.value) == category
    assert h.providers.executed == []
    assert h.observations.events() == []
    h.reopen()
    assert h.store.events("chat") == events
    assert h.store.recover("chat") == []


def test_shared_unicode_values_are_detached_without_changing_exact_scope(harness):
    h = harness
    shared = [{"text": "caf\u00e9 \U0001f642", "values": [1, 1.0, True, None]}, []]
    arguments = {"left": shared, "right": shared}
    captured = _capture(arguments)
    assert captured == arguments
    assert captured["left"] is not captured["right"]
    captured["left"][0]["values"].append("detached")
    assert captured["right"][0]["values"] == [1, 1.0, True, None]
    assert shared[0]["values"] == [1, 1.0, True, None]

    # Shared schema fragments also become independent owned occurrences.
    fragment = {"type": "string"}
    parameters = {"type": "object", "properties": {"left": fragment, "right": fragment}}
    selected = WorldTool("collect", "Collect", parameters, "read", "snapshot-v1",
                         lambda **values: None, lambda **values: None)
    world = WorldTools(session_id="chat", store=h.store, grants=h.grants, tools=[selected],
                       select_grant=lambda item: None, observations=h.observations)
    fragment["type"] = "integer"
    spec = world.specifications()[0]["parameters"]
    assert spec == {"type": "object", "properties": {
        "left": {"type": "string"}, "right": {"type": "string"}}}
    assert spec["properties"]["left"] is not spec["properties"]["right"]

    # Independently authored canonical bytes pin the existing digest format,
    # including ASCII escapes and the distinct JSON spellings 1, 1.0 and true.
    canonical = (
        '{"arguments":{"left":[{"text":"caf\\u00e9 \\ud83d\\ude42","values":[1,1.0,true,null]},[]],'
        '"right":[{"text":"caf\\u00e9 \\ud83d\\ude42","values":[1,1.0,true,null]},[]]},'
        '"binding":"snapshot-v1","effect":"read","name":"collect",'
        '"parameters":{"properties":{"left":{"type":"string"},"right":{"type":"string"}},'
        '"type":"object"},"schema":"plaino.world.scope/1"}'
    )
    assert world.proposal("collect", arguments) == PermissionProposal(
        "chat", "collect@sha256:" + hashlib.sha256(canonical.encode("ascii")).hexdigest(), "read")
    assert len({world.proposal("collect", {"value": value}).tool_name for value in (1, 1.0, True)}) == 3


@pytest.mark.parametrize("limit", ["depth", "node count"])
def test_public_snapshots_budget_the_entire_schema_scope_and_envelope(harness, limit):
    h = harness

    def payload(wrappers, leaves):
        if limit == "node count":
            return [None] * leaves
        value = None
        for _ in range(wrappers):
            value = [value]
        return value

    # Schema root, type key/value, enum key/list, object, payload key/list:
    # 8 nodes plus 199992 leaves. Payload is at depth 3; 61 wrappers reach 64.
    parameters = {"type": "object", "enum": [{"payload": payload(61, 199992)}]}
    selected = WorldTool("collect", "Collect", parameters, "read", "snapshot-v1",
                         lambda **values: None, lambda **values: None)

    def compose(tool):
        return WorldTools(session_id="chat", store=h.store, grants=h.grants, tools=[tool],
                          select_grant=lambda item: None, observations=h.observations)

    assert compose(selected).specifications()[0]["parameters"] == parameters
    world = compose(replace(selected, parameters={"type": "object"}))
    # Scope: root + 6 keys + 4 string values + 3 parameter-schema nodes
    # + arguments object/key/list = 17; arguments payload starts at depth 2.
    arguments = {"payload": payload(62, 199983)}
    assert isinstance(world.proposal("collect", arguments), PermissionProposal)
    # Four protocol keys and their values + envelope root + metadata key/list
    # = 11 nodes. Metadata starts at depth 1.
    envelope = {**call("collect", {}), "metadata": payload(63, 199989)}
    with pytest.raises(WorldDispatchError, match="missing_owned_attempt"):
        world.dispatch(envelope)

    # Add exactly one occurrence or one level to each accepted complete value.
    def exceed(value):
        return value + [None] if limit == "node count" else [value]

    parameters["enum"][0]["payload"] = exceed(parameters["enum"][0]["payload"])
    arguments["payload"] = exceed(arguments["payload"])
    envelope["metadata"] = exceed(envelope["metadata"])
    for submit in (lambda: compose(selected), lambda: world.proposal("collect", arguments),
                   lambda: world.dispatch(envelope)):
        with pytest.raises(ValueError) as failure:
            submit()
        assert str(failure.value) == "JSON value exceeds maximum " + limit
    assert h.observations.events() == []
    assert h.providers.executed == []
    h.reopen()
    assert h.store.events("chat") == []
    assert h.store.recover("chat") == []


@pytest.mark.parametrize("case,expected", [
    ("missing", "no_grant"), ("expired", "expired"), ("revoked", "revoked"),
    ("broad", "scope_mismatch"), ("changed_argument", "scope_mismatch"),
    ("denied_path", "denied_path"), ("denied_text", "denied_text"),
    ("stale_file", "stale_revision"), ("stale_grant", "stale_grant_revision"),
])
def test_refused_calls_have_exact_receipts_and_zero_effects(harness, case, expected):
    h = harness
    original = call("edit", {"path": "note.txt", "revision": file_revision(b"old\n"), "text": "new\n"})
    item = deepcopy(original)
    proposal = PermissionProposal("chat", "edit", "write") if case == "broad" else None
    if case != "missing":
        grant_id = h.permit(original, proposal=proposal, expires=105 if case == "expired" else 200)
    if case == "revoked":
        h.grants.revoke(grant_id, expected_revision=1, source="user", user_event_id="revoke", now=109)
        h.selected[item["call_id"]] = GrantSelection(grant_id, 2)
    if case == "stale_grant":
        h.grants.revoke(grant_id, expected_revision=1, source="user", user_event_id="revoke", now=109)
    args = json.loads(item["arguments"])
    if case == "changed_argument":
        (h.root / "other.txt").write_bytes(b"old\n")
        args["path"] = "other.txt"
    if case == "denied_path":
        args["path"] = "../outside.txt"
    if case == "denied_text":
        args["text"] = "unapproved"
    if case == "stale_file":
        (h.root / "note.txt").write_bytes(b"changed outside\n")
    item["arguments"] = json.dumps(args)
    before = {p.name: p.read_bytes() for p in h.root.iterdir()}
    result = h.owned_dispatch(item)
    assert result == {"type": "function_call_output", "call_id": "call-1",
                      "output": json.dumps(refusal(expected), separators=(",", ":"))}
    assert h.providers.executed == []
    assert {p.name: p.read_bytes() for p in h.root.iterdir()} == before
    assert h.grants.get_receipt("effect-1", "call-1") is None
    h.reopen()
    effects = h.store.recover("chat")[0]["effects"]
    assert [(e["effect_id"], e["status"], e["result"]) for e in effects] == [("effect-1", "observed", result)]


def test_one_use_grant_cannot_authorize_a_second_call_after_reopen(harness):
    h = harness
    first = call("inspect", {"path": "note.txt"}, "first")
    grant_id = h.permit(first)
    h.owned_dispatch(first)
    h.reopen()
    second = call("inspect", {"path": "note.txt"}, "second")
    h.selected["second"] = GrantSelection(grant_id, 2)
    result = h.owned_dispatch(second, "turn-2", "effect-2")
    assert json.loads(result["output"]) == refusal("already_used")
    assert h.providers.executed == ["inspect"]
    receipt = h.grants.get_receipt("effect-1", "first")
    assert (receipt.attempt_id, receipt.call_id, receipt.revision, receipt.claimed_at,
            receipt.grant.consumed_at) == ("effect-1", "first", 2, 110, 110)
    assert h.grants.get_receipt("effect-2", "second") is None


def test_deterministic_model_search_inspect_edit_and_real_verification(harness):
    h = harness
    items = [call("search", {"query": "old"}, "search-1"),
             call("inspect", {"path": "note.txt"}, "inspect-1"),
             call("edit", {"path": "note.txt", "revision": file_revision(b"old\n"), "text": "new\n"}, "edit-1"),
             call("process", {"command": "verify-note", "revision": file_revision(b"new\n")}, "process-1")]
    for item in items:
        h.permit(item)
    assert h.providers.executed == []  # Selection, grant creation and preview never send work.
    model = FixtureModel(*items)
    result = h.runner(model).run("chat", "Find old, inspect it, apply the approved edit and verify.", model="fixture")
    definitions = h.tools.specifications()
    assert [d["name"] for d in definitions] == ["search", "inspect", "edit", "process"]
    assert model.requests[0] == {"model": "fixture", "input": [{"role": "user", "content":
        "Find old, inspect it, apply the approved edit and verify."}], "tools": definitions}
    expected = [
        {"matches": [{"path": "note.txt", "line": 1, "text": "old"}]},
        {"kind": "evidence", "source": {"path": "note.txt", "revision": file_revision(b"old\n"),
            "encoding": "utf-8", "bytes": 4, "characters": 4}, "start": 0, "end": 4,
            "text": "old\n", "selected_bytes": 4},
        {"path": "note.txt", "revision": file_revision(b"new\n"), "applied": True},
        {"exit_code": 0, "stdout": "verified\r\n" if os.name == "nt" else "verified\n", "stderr": ""},
    ]
    for index, (item, outcome) in enumerate(zip(items, expected), 1):
        assert model.requests[index] == {"model": "fixture", "previous_response_id": f"response-{index}",
            "input": [{"type": "function_call_output", "call_id": item["call_id"],
                       "output": json.dumps(outcome, separators=(",", ":"))}], "tools": definitions}
    assert h.providers.executed == ["search", "inspect", "edit", "process"]
    assert (h.root / "note.txt").read_bytes() == b"new\n"
    assert (h.root / "runs.txt").read_text() == "run\n"
    assert result.telemetry["status"] == "completed"
    h.reopen()
    turn = h.store.recover("chat")[0]
    assert turn["status"] == "published"
    originals = [e for e in turn["effects"] if e["tool_call"]["name"] in ("search", "inspect", "edit", "process")]
    assert len(originals) == 4
    for effect, item in zip(originals, items):
        admission = next(e for e in turn["effects"] if e["effect_id"] == effect["effect_id"] + ":world-admission")
        evidence = admission["result"]["evidence"]
        assert evidence["call_id"] == item["call_id"]
        assert evidence["attempt_id"] == evidence["effect_id"] == effect["effect_id"]
        assert evidence["arguments"] == json.loads(item["arguments"])
        assert evidence["claim"]["revision"] == 2
        assert evidence["claim"]["claimed_at"] == 110
        assert evidence["claim"]["grant"]["consumed_at"] == 110
        assert h.grants.get_receipt(effect["effect_id"], item["call_id"]).grant.grant_id == "grant-" + item["call_id"]


class FailingAdmissionStore(TurnStore):
    def record_observation(self, turn_id, effect_id, result):
        if result.get("type") == "world_admission":
            raise OSError("injected persistence failure before dispatch")
        return super().record_observation(turn_id, effect_id, result)


def test_admission_persistence_failure_dispatches_zero_effects(tmp_path):
    h = Harness(tmp_path, FailingAdmissionStore)
    item = call("edit", {"path": "note.txt", "revision": file_revision(b"old\n"), "text": "new\n"})
    h.permit(item)
    try:
        with pytest.raises(TurnError) as failure:
            h.runner(FixtureModel(item)).run("chat", "Apply the approved edit", model="fixture")
        assert failure.value.code == "needs_reconciliation"
        assert json.loads(failure.value.pending_observation["result"]["output"]) == {
            "error": {"code": "handler_error", "message": "Handler raised an exception; effects may have occurred.",
                      "exception_type": "OSError"}}
        assert h.providers.executed == []
        assert (h.root / "note.txt").read_bytes() == b"old\n"
        h.reopen()
        turn = h.store.recover("chat")[0]
        unknown = [e for e in turn["effects"] if e["status"] == "unknown"]
        assert [e["tool_call"]["name"] for e in unknown] == ["edit", "world.admission"]
        original = unknown[0]
        receipt = h.grants.get_receipt(original["effect_id"], "call-1")
        assert (receipt.revision, receipt.claimed_at, receipt.grant.consumed_at) == (2, 110, 110)
        model = FixtureModel(item)
        with pytest.raises(TurnError, match="reconciliation"):
            h.runner(model).run("chat", "Try again")
        assert model.requests == []
    finally:
        h.store.close()


@pytest.mark.parametrize("retry_authority", ["stale", "current", "replacement"])
def test_claim_without_admission_journal_requires_reconciliation_after_reopen(tmp_path, retry_authority):
    class FailingAdmissionAttemptStore(TurnStore):
        def record_attempt(self, turn_id, effect_id, tool_call):
            if tool_call.get("type") == "world_admission":
                raise OSError("injected failure before admission attempt commit")
            return super().record_attempt(turn_id, effect_id, tool_call)

    h = Harness(tmp_path, FailingAdmissionAttemptStore)
    item = call("edit", {"path": "note.txt", "revision": file_revision(b"old\n"), "text": "new\n"})
    grant_id = h.permit(item, one_use=False)
    try:
        h.store.begin_turn("chat", "turn-1", {})
        h.store.record_attempt("turn-1", "effect-1", item)
        result = h.tools.dispatch(item)
        assert json.loads(result["output"]) == {
            "error": {"code": "handler_error", "message": "Handler raised an exception; effects may have occurred.",
                      "exception_type": "OSError"}}
        assert h.providers.executed == []
        assert (h.root / "note.txt").read_bytes() == b"old\n"
        h.reopen()
        receipt = h.grants.get_receipt("effect-1", "call-1")
        assert (receipt.grant.grant_id, receipt.revision, receipt.claimed_at) == (grant_id, 2, 110)
        assert [(e["effect_id"], e["status"]) for e in h.store.recover("chat")[0]["effects"]] == [
            ("effect-1", "unknown")]
        if retry_authority == "current":
            h.selected["call-1"] = GrantSelection(grant_id, 2)
        elif retry_authority == "replacement":
            h.grants.create(grant_permission(
                h.tools.proposal("edit", json.loads(item["arguments"])), source="user",
                user_event_id="replacement-approval", grant_id="replacement", now=100, expires_at=200))
            h.selected["call-1"] = GrantSelection("replacement", 1)
        # A retry must not turn the unresolved effect into an ordinary refusal
        # that a direct owner could accidentally publish as its settled outcome.
        with pytest.raises(WorldDispatchError, match="needs_reconciliation"):
            h.tools.dispatch(item)
        assert h.providers.executed == []
        assert (h.root / "note.txt").read_bytes() == b"old\n"
        assert h.grants.get_receipt("effect-1", "call-1") == receipt
        model = FixtureModel(item)
        with pytest.raises(TurnError) as blocked:
            h.runner(model).run("chat", "Retry the edit", model="fixture")
        assert blocked.value.code == "needs_reconciliation"
        assert model.requests == []
        readback = {"type": "readback", "call_id": "call-1", "outcome": "not_applied",
                    "evidence": {"text": (h.root / "note.txt").read_text()}}
        h.store.record_observation("turn-1", "effect-1", readback)
        h.reopen()
        assert h.store.recover("chat")[0]["effects"][0]["result"] == readback
        with pytest.raises(WorldDispatchError, match="already_observed"):
            h.tools.dispatch(item)
        later = call("edit", json.loads(item["arguments"]), "edit-after-readback")
        h.permit(later)
        applied = h.owned_dispatch(later, "turn-2", "effect-2")
        assert json.loads(applied["output"]) == {
            "path": "note.txt", "revision": file_revision(b"new\n"), "applied": True}
        assert h.providers.executed == ["edit"]
        assert (h.root / "note.txt").read_bytes() == b"new\n"
    finally:
        h.store.close()


def test_failed_registry_observer_never_enters_provider(tmp_path):
    class FailingObserver(ToolObservations):
        def __call__(self, event):
            raise OSError("observer persistence unavailable")

    h = Harness(tmp_path, observations=FailingObserver())
    item = call("inspect", {"path": "note.txt"})
    h.permit(item)
    try:
        h.store.begin_turn("chat", "turn-1", {})
        h.store.record_attempt("turn-1", "effect-1", item)
        with pytest.raises(ObservationError) as failure:
            h.tools.dispatch(item)
        assert failure.value.observation == {"phase": "attempted", "call": {
            key: item[key] for key in ("call_id", "name", "arguments")}}
        assert h.providers.executed == []
        assert h.grants.get_receipt("effect-1", "call-1") is None
        assert h.grants.get("grant-call-1").revision == 1
    finally:
        h.store.close()


@pytest.mark.parametrize("changed_precondition", [False, True])
def test_ambiguous_real_process_cannot_repeat_after_reopen_until_readback(harness, changed_precondition):
    h = harness
    (h.root / "note.txt").write_bytes(b"new\n")
    item = call("process", {"command": "verify-note", "revision": file_revision(b"new\n")})
    h.providers.lose_process_ack = True
    h.permit(item, one_use=False)
    with pytest.raises(TurnError) as failure:
        h.runner(FixtureModel(item)).run("chat", "Verify once", model="fixture")
    assert failure.value.code == "needs_reconciliation"
    assert (h.root / "runs.txt").read_text() == "run\n"
    if changed_precondition:
        (h.root / "note.txt").write_bytes(b"changed after attempt\n")
    h.reopen()
    turn = h.store.recover("chat")[0]
    unknown = [e for e in turn["effects"] if e["status"] == "unknown"]
    assert len(unknown) == 1
    assert unknown[0]["tool_call"] == item
    assert h.grants.get_receipt(unknown[0]["effect_id"], "call-1").revision == 2
    with pytest.raises(WorldDispatchError, match="needs_reconciliation"):
        h.tools.dispatch(item)
    model = FixtureModel(call("process", json.loads(item["arguments"]), "different-call"))
    with pytest.raises(TurnError) as blocked:
        h.runner(model).run("chat", "Try again")
    assert blocked.value.code == "needs_reconciliation"
    assert model.requests == []
    assert (h.root / "runs.txt").read_text() == "run\n"
    # Explicit independent readback, recorded through the existing effect owner.
    readback = {"type": "readback", "call_id": "call-1", "outcome": "success",
                "evidence": {"runs": (h.root / "runs.txt").read_text(),
                             "file_revision": file_revision((h.root / "note.txt").read_bytes())}}
    h.store.record_observation(turn["turn_id"], unknown[0]["effect_id"], readback)
    h.reopen()
    assert h.store.recover("chat")[0]["effects"][1]["result"] == readback
    h.runner(FixtureModel()).run("chat", "Report the readback", model="fixture")
    assert (h.root / "runs.txt").read_text() == "run\n"
    with pytest.raises(WorldDispatchError, match="already_observed"):
        h.tools.dispatch(item)


@pytest.mark.parametrize("change,code", [("file", "stale_revision"), ("revoke", "revoked"),
                                        ("expire", "expired")])
def test_current_conditions_are_rechecked_after_admission_persistence(tmp_path, change, code):
    class ChangedConditionsStore(TurnStore):
        after_admission = None

        def record_observation(self, turn_id, effect_id, result):
            receipt = super().record_observation(turn_id, effect_id, result)
            if result.get("type") == "world_admission":
                self.after_admission()
            return receipt

    h = Harness(tmp_path, ChangedConditionsStore)
    item = call("edit", {"path": "note.txt", "revision": file_revision(b"old\n"), "text": "new\n"})
    grant_id = h.permit(item)

    def change_condition():
        if change == "file":
            (h.root / "note.txt").write_bytes(b"changed outside\n")
        elif change == "revoke":
            h.grants.revoke(grant_id, expected_revision=2, source="user", user_event_id="revoke", now=111)

    h.store.after_admission = change_condition
    if change == "expire":
        samples = iter([110, 201])
        h.tools = WorldTools(session_id="chat", store=h.store, grants=h.grants,
                             tools=h.providers.tools(), select_grant=lambda item: h.selected[item["call_id"]],
                             observations=h.observations, clock=lambda: next(samples))
    try:
        result = h.owned_dispatch(item)
        assert json.loads(result["output"]) == refusal(code)
        assert h.providers.executed == []
        assert (h.root / "note.txt").read_bytes() == (b"changed outside\n" if change == "file" else b"old\n")
        receipt = h.grants.get_receipt("effect-1", "call-1")
        assert (receipt.revision, receipt.claimed_at, receipt.grant.consumed_at) == (2, 110, 110)
        h.reopen()
        with pytest.raises(WorldDispatchError, match="already_observed"):
            h.tools.dispatch(item)
        # An old process command/revision cannot cross this changed boundary.
        process = call("process", {"command": "verify-note", "revision": file_revision(b"new\n")}, "process-2")
        h.permit(process)
        denied = h.owned_dispatch(process, "turn-2", "effect-2")
        assert json.loads(denied["output"]) == refusal("stale_revision")
        assert not (h.root / "runs.txt").exists()
    finally:
        h.store.close()


@pytest.mark.parametrize("name", ["edit", "process"])
def test_native_revision_refusal_after_final_preflight_is_a_settled_zero_effect_result(harness, name):
    h = harness
    original = b"old\n" if name == "edit" else b"new\n"
    (h.root / "note.txt").write_bytes(original)
    arguments = ({"path": "note.txt", "revision": file_revision(original), "text": "new\n"}
                 if name == "edit" else {"command": "verify-note", "revision": file_revision(original)})
    item = call(name, arguments)
    grant_id = h.permit(item)
    clock_reads = []

    def clock():
        clock_reads.append(110)
        if len(clock_reads) == 2:
            # The admission claim and both preflights have finished. Simulate an
            # independent writer before the provider's final native revision check.
            (h.root / "note.txt").write_bytes(b"changed before consequence\n")
        return 110

    h.tools = WorldTools(session_id="chat", store=h.store, grants=h.grants,
                         tools=h.providers.tools(), select_grant=lambda call: h.selected[call["call_id"]],
                         observations=h.observations, clock=clock)
    model = FixtureModel(item)
    result = h.runner(model).run("chat", "Execute the approved call", model="fixture")
    expected = {"type": "function_call_output", "call_id": "call-1",
                "output": json.dumps(refusal("stale_revision"), separators=(",", ":"))}
    assert model.requests[1]["input"] == [expected]
    assert result.telemetry["status"] == "completed"
    assert clock_reads == [110, 110]
    assert h.providers.executed == []
    assert (h.root / "note.txt").read_bytes() == b"changed before consequence\n"
    assert not (h.root / "runs.txt").exists()
    h.reopen()
    turn = h.store.recover("chat")[0]
    assert turn["status"] == "published"
    original_effect = next(e for e in turn["effects"] if e["tool_call"] == item)
    assert (original_effect["status"], original_effect["result"]) == ("observed", expected)
    receipt = h.grants.get_receipt(original_effect["effect_id"], "call-1")
    assert (receipt.grant.grant_id, receipt.revision, receipt.claimed_at,
            receipt.grant.consumed_at) == (grant_id, 2, 110, 110)
    with pytest.raises(WorldDispatchError, match="already_observed"):
        h.tools.dispatch(item)
    h.runner(FixtureModel()).run("chat", "Report the refusal", model="fixture")
    assert h.providers.executed == []
    assert not (h.root / "runs.txt").exists()


@pytest.mark.parametrize("arguments,expected", [
    ('{"path":"note.txt","path":"other.txt"}', "invalid_arguments"),
    ('{"path":"note.txt","grant_id":"injected"}', "invalid_arguments"),
    ('{"path":42}', "invalid_arguments"),
    ('{"path":"note.txt"}', "unknown_tool"),
])
def test_registry_admission_precedes_provider_dispatch(harness, arguments, expected):
    h = harness
    item = call("inspect", {"path": "note.txt"})
    h.permit(item)
    item["arguments"] = arguments
    if expected == "unknown_tool":
        item["name"] = "unselected-provider"
    result = h.owned_dispatch(item)
    messages = {"invalid_arguments": "Arguments must be finite JSON matching the schema and handler signature.",
                "unknown_tool": "Tool name is not registered."}
    assert json.loads(result["output"]) == {"error": {"code": expected, "message": messages[expected]}}
    assert h.providers.executed == []
    assert h.grants.get_receipt("effect-1", "call-1") is None
    assert h.grants.get("grant-call-1").revision == 1


@pytest.mark.parametrize("field", ["binding", "parameters", "effect", "session_id"])
def test_changed_provider_configuration_does_not_reuse_authority(harness, field):
    h = harness
    item = call("inspect", {"path": "note.txt"})
    h.permit(item)
    selected = h.providers.tools()[1]
    session_id = "chat"
    if field == "binding":
        selected = replace(selected, binding="another-provider:another-root")
    elif field == "parameters":
        selected = replace(selected, parameters={**selected.parameters, "description": "changed contract"})
    elif field == "effect":
        selected = replace(selected, effect="external")
    else:
        session_id = "other-chat"
        h.store.create_session(session_id)
    h.tools = WorldTools(session_id=session_id, store=h.store, grants=h.grants,
                         tools=[selected], select_grant=lambda item: h.selected[item["call_id"]],
                         observations=h.observations, clock=lambda: 110)
    h.store.begin_turn(session_id, "turn-1", {})
    h.store.record_attempt("turn-1", "effect-1", item)
    result = h.tools.dispatch(item)
    assert json.loads(result["output"]) == refusal("scope_mismatch")
    assert h.providers.executed == []
    assert h.grants.get("grant-call-1").revision == 1


def test_dispatch_requires_an_existing_exact_owned_attempt(harness):
    h = harness
    item = call("inspect", {"path": "note.txt"})
    h.permit(item)
    with pytest.raises(WorldDispatchError, match="missing_owned_attempt"):
        h.tools.dispatch(item)
    h.store.begin_turn("chat", "turn-1", {})
    h.store.record_attempt("turn-1", "effect-1", item)
    with pytest.raises(WorldDispatchError, match="missing_owned_attempt"):
        h.tools.dispatch(call("inspect", {"path": "other.txt"}))
    assert h.providers.executed == []


def test_observed_admission_is_not_remote_completion(harness):
    h = harness
    item = call("inspect", {"path": "note.txt"})
    h.permit(item)
    h.store.begin_turn("chat", "turn-1", {})
    h.store.record_attempt("turn-1", "effect-1", item)
    result = h.tools.dispatch(item)
    assert json.loads(result["output"])["text"] == "old\n"
    # A registry result and committed grant claim cannot settle the owner's effect.
    h.reopen()
    assert h.store.recover("chat")[0]["status"] == "needs_reconciliation"
    with pytest.raises(WorldDispatchError, match="needs_reconciliation"):
        h.tools.dispatch(item)
    assert h.providers.executed == ["inspect"]


def test_provider_entry_observes_durable_identity_arguments_and_authority(harness):
    h = harness
    item = call("inspect", {"path": "note.txt"})
    grant_id = h.permit(item)
    entered = []

    def inspect_with_readback(path):
        with TurnStore(h.db, read_only=True) as independent:
            turn = independent.recover("chat")[0]
        assert turn["status"] == "needs_reconciliation"
        assert [(e["effect_id"], e["status"]) for e in turn["effects"]] == [
            ("effect-1", "unknown"), ("effect-1:world-admission", "observed")]
        evidence = turn["effects"][1]["result"]["evidence"]
        assert evidence["arguments"] == {"path": "note.txt"}
        assert (evidence["effect_id"], evidence["attempt_id"], evidence["call_id"]) == (
            "effect-1", "effect-1", "call-1")
        receipt = GrantStore(h.grants.db_path).get_receipt("effect-1", "call-1")
        assert (receipt.grant.grant_id, receipt.grant.consumed_at, receipt.revision) == (grant_id, 110, 2)
        entered.append(True)
        return h.providers.inspect(path)

    selected = replace(h.providers.tools()[1], execute=inspect_with_readback)
    h.tools = WorldTools(session_id="chat", store=h.store, grants=h.grants,
                         tools=[selected], select_grant=lambda item: h.selected[item["call_id"]],
                         observations=h.observations, clock=lambda: 110)
    result = h.owned_dispatch(item)
    assert entered == [True]
    assert json.loads(result["output"])["text"] == "old\n"


@pytest.mark.parametrize("field", ["preflight", "execute"])
def test_deferred_handlers_are_rejected_at_composition(harness, field):
    async def deferred(**arguments):
        return None

    tool = replace(harness.providers.tools()[1], **{field: deferred})
    with pytest.raises(TypeError, match="synchronous"):
        WorldTools(session_id="chat", store=harness.store, grants=harness.grants,
                   tools=[tool], select_grant=lambda item: None, observations=harness.observations)
    assert harness.providers.executed == []


def test_provider_argument_names_do_not_collide_with_adapter_parameters(harness):
    h = harness
    executed = []

    def check(tool):
        if tool != "catalogue":
            raise WorldPreconditionError("denied_catalogue")

    def lookup(tool):
        executed.append(tool)
        return {"count": 3}

    h.tools = WorldTools(session_id="chat", store=h.store, grants=h.grants,
                         tools=[WorldTool("lookup", "Read catalogue count", schema(tool="string"),
                                          "read", "catalogue-v1", check, lookup)],
                         select_grant=lambda item: h.selected[item["call_id"]],
                         observations=h.observations, clock=lambda: 110)
    item = call("lookup", {"tool": "catalogue"})
    h.permit(item)
    assert json.loads(h.owned_dispatch(item)["output"]) == {"count": 3}
    assert executed == ["catalogue"]


@pytest.mark.parametrize("arguments", [{}, {"path": "note.txt", "extra": "unaccepted"}])
def test_provider_signature_denials_settle_without_grant_or_recovery_fence(harness, arguments):
    h = harness
    preflights = []
    selected = replace(h.providers.tools()[1], parameters={"type": "object"},
                       preflight=lambda **values: preflights.append(values))
    h.tools = WorldTools(session_id="chat", store=h.store, grants=h.grants,
                         tools=[selected], select_grant=lambda item: h.selected[item["call_id"]],
                         observations=h.observations, clock=lambda: 110)
    item = call("inspect", arguments)
    grant_id = h.permit(item)
    model = FixtureModel(item)
    result = h.runner(model).run("chat", "Inspect the proposed path", model="fixture")
    expected = {"type": "function_call_output", "call_id": "call-1", "output":
        '{"error":{"code":"invalid_arguments","message":"Arguments must be finite JSON matching the schema and handler signature."}}'}
    assert model.requests[1]["input"] == [expected]
    assert result.telemetry["status"] == "completed"
    observed_call = {key: item[key] for key in ("call_id", "name", "arguments")}
    assert h.observations.events() == [
        {"phase": "attempted", "call": observed_call},
        {"phase": "failed", "call": observed_call, "result": expected, "handler_started": False},
    ]
    assert preflights == h.providers.executed == []
    assert (h.root / "note.txt").read_bytes() == b"old\n"
    h.reopen()
    turn = h.store.recover("chat")[0]
    assert turn["status"] == "published"
    assert [(e["status"], e["tool_call"]["name"]) for e in turn["effects"]] == [
        ("observed", "responses.create"), ("observed", "inspect"), ("observed", "responses.create")]
    effect = turn["effects"][1]
    assert (effect["tool_call"], effect["result"]) == (item, expected)
    assert h.grants.get_receipt(effect["effect_id"], "call-1") is None
    assert h.grants.get(grant_id).revision == 1
    assert (h.root / "note.txt").read_bytes() == b"old\n"
    assert h.runner(FixtureModel()).run("chat", "Continue chatting", model="fixture").telemetry["status"] == "completed"


@pytest.mark.parametrize("form", ["instance", "inherited", "outer", "outer_default"])
def test_partial_override_signature_controls_world_admission_and_invocation(harness, form):
    h = harness
    underlying, entered, preflights = [], [], []

    def wrapped(amount):
        underlying.append(amount)
        return {"amount": amount}

    class EditPartial(partial):
        def __call__(self, *, text):
            entered.append(text)
            (h.root / "note.txt").write_bytes(text.encode("utf-8"))
            return {"applied": text}

    class InheritedEditPartial(EditPartial):
        pass

    cls = InheritedEditPartial if form == "inherited" else EditPartial
    handler = cls(wrapped, amount=17)
    handler.description = "Preserve the actual overridden callable in outer partials"
    instance = handler
    if form.startswith("outer"):
        handler = partial(handler, text="new\n")
        assert handler.func is instance
    state = (instance.func, instance.args, dict(instance.keywords), dict(instance.__dict__))

    def preflight(**values):
        preflights.append(values)

    selected = WorldTool("edit", "Apply selected text", {"type": "object"}, "write",
                         "fixture-override-v1:" + str(h.root), preflight, handler)
    h.tools = WorldTools(session_id="chat", store=h.store, grants=h.grants,
                         tools=[selected], select_grant=lambda item: h.selected[item["call_id"]],
                         observations=h.observations, clock=lambda: 110)
    assert underlying == entered == preflights == []
    invalid = call("edit", {"amount": 2}, "invalid")
    text = "new\n" if form == "outer_default" else "approved\n"
    valid_arguments = {} if form == "outer_default" else {"text": text}
    valid = call("edit", valid_arguments, "valid")
    invalid_grant, valid_grant = h.permit(invalid), h.permit(valid)
    model = FixtureModel(invalid, valid)
    result = h.runner(model).run("chat", "Apply only the valid edit", model="fixture")
    denied = {"type": "function_call_output", "call_id": "invalid", "output":
        '{"error":{"code":"invalid_arguments","message":"Arguments must be finite JSON matching the schema and handler signature."}}'}
    applied = {"type": "function_call_output", "call_id": "valid",
               "output": json.dumps({"applied": text}, separators=(",", ":"))}
    assert model.requests[1]["input"] == [denied]
    assert model.requests[2]["input"] == [applied]
    assert result.telemetry["status"] == "completed"
    assert [(e["phase"], e.get("handler_started")) for e in h.observations.events()] == [
        ("attempted", None), ("failed", False), ("attempted", None), ("completed", True)]
    assert underlying == []
    assert entered == [text]
    assert preflights == [valid_arguments, valid_arguments]
    assert (instance.func, instance.args, instance.keywords, instance.__dict__) == state
    assert (h.root / "note.txt").read_bytes() == text.encode("utf-8")
    h.reopen()
    turn = h.store.recover("chat")[0]
    assert turn["status"] == "published"
    originals = [e for e in turn["effects"] if e["tool_call"]["name"] == "edit"]
    assert [(e["status"], e["result"]) for e in originals] == [("observed", denied), ("observed", applied)]
    assert h.grants.get_receipt(originals[0]["effect_id"], "invalid") is None
    assert h.grants.get(invalid_grant).revision == 1
    receipt = h.grants.get_receipt(originals[1]["effect_id"], "valid")
    assert (receipt.grant.grant_id, receipt.revision, receipt.grant.consumed_at) == (valid_grant, 2, 110)


def test_type_error_inside_partial_provider_keeps_effect_unknown_after_reopen(harness):
    h = harness
    entered, underlying = [], []

    def wrapped(amount):
        underlying.append(amount)

    class FailingEdit(partial):
        def __call__(self, *, text):
            entered.append(text)
            (h.root / "note.txt").write_bytes(text.encode("utf-8"))
            raise TypeError("injected failure after provider effect")

    selected = WorldTool("edit", "Apply selected text", schema(text="string"), "write",
                         "fixture-failing-v1:" + str(h.root), lambda **values: None, FailingEdit(wrapped))
    h.tools = WorldTools(session_id="chat", store=h.store, grants=h.grants,
                         tools=[selected], select_grant=lambda item: h.selected[item["call_id"]],
                         observations=h.observations, clock=lambda: 110)
    item = call("edit", {"text": "new\n"})
    grant_id = h.permit(item)
    with pytest.raises(TurnError) as failure:
        h.runner(FixtureModel(item)).run("chat", "Apply the approved text", model="fixture")
    assert failure.value.code == "needs_reconciliation"
    expected = {"type": "function_call_output", "call_id": "call-1", "output":
        '{"error":{"code":"handler_error","message":"Handler raised an exception; effects may have occurred.","exception_type":"TypeError"}}'}
    assert failure.value.pending_observation["result"] == expected
    assert h.observations.events()[-1]["handler_started"] is True
    assert underlying == []
    assert entered == ["new\n"]
    assert (h.root / "note.txt").read_bytes() == b"new\n"
    h.reopen()
    turn = h.store.recover("chat")[0]
    unknown = [e for e in turn["effects"] if e["status"] == "unknown"]
    assert len(unknown) == 1
    assert unknown[0]["tool_call"] == item
    receipt = h.grants.get_receipt(unknown[0]["effect_id"], "call-1")
    assert (receipt.grant.grant_id, receipt.revision) == (grant_id, 2)
    with pytest.raises(WorldDispatchError, match="needs_reconciliation"):
        h.tools.dispatch(item)
    model = FixtureModel(item)
    with pytest.raises(TurnError, match="reconciliation"):
        h.runner(model).run("chat", "Try again", model="fixture")
    assert model.requests == []
    assert entered == ["new\n"]
    assert (h.root / "note.txt").read_bytes() == b"new\n"


def test_world_grant_continues_live_stream_with_pinned_evidence_and_atomic_publication(harness):
    h = harness
    raw = "prefix caf\u00e9 suffix".encode("utf-8")
    (h.root / "note.txt").write_bytes(raw)
    revision = file_revision(raw)
    arguments = {"path": "note.txt", "revision": revision, "start": 7, "end": 11, "max_bytes": 5}
    item = tool_call("read-1", "read_file", json.dumps(arguments, separators=(",", ":")))
    entered = []

    def read(**values):
        with TurnStore(h.db, read_only=True) as independent:
            turn, = independent.recover("chat")
            marker, = [e for e in turn["effects"] if e["tool_call"]["type"] == "stream_publication"]
            assert marker["status"] == "unknown"
            assert independent.messages("chat") == []
            original, = [e for e in turn["effects"] if e["tool_call"] == item]
            assert original["status"] == "unknown"
            admission, = [e for e in turn["effects"] if e["tool_call"]["type"] == "world_admission"]
            assert admission["status"] == "observed"
            assert admission["result"]["evidence"]["arguments"] == arguments
            receipt = GrantStore(h.grants.db_path).get_receipt(original["effect_id"], "read-1")
            assert (receipt.grant.grant_id, receipt.grant.consumed_at) == (grant_id, 110)
        entered.append(values)
        return h.providers.files.read_file(**values)

    selected = WorldTool("read_file", "Read a pinned passage",
                         schema(path="string", revision="string", start="integer", end="integer", max_bytes="integer"),
                         "read", "pinned-files-v1:" + str(h.root), lambda **values: None, read)
    h.tools = WorldTools(session_id="chat", store=h.store, grants=h.grants, tools=[selected],
                         select_grant=lambda call: h.selected[call["call_id"]],
                         observations=h.observations, clock=lambda: 110)
    grant_id = h.permit(item)
    first, last = tool_stream(item), events("final-response", "Selected caf\u00e9.")
    expected_evidence = {"kind": "evidence", "source": {
        "path": "note.txt", "revision": revision, "encoding": "utf-8", "bytes": 19, "characters": 18},
        "start": 7, "end": 11, "text": "caf\u00e9", "selected_bytes": 5}
    expected_output = {"type": "function_call_output", "call_id": "read-1",
                       "output": json.dumps(expected_evidence, separators=(",", ":"))}
    with round_provider(first, last) as (base, requests):
        class CheckPublicationOwner:
            def stream(self, payload):
                with TurnStore(h.db, read_only=True) as independent:
                    turn, = independent.recover("chat")
                    marker, = [e for e in turn["effects"]
                               if e["tool_call"]["type"] == "stream_publication"]
                    assert marker["status"] == "unknown"
                    assert independent.messages("chat") == []
                return ResponsesClient(base, timeout=3).stream(payload)

        durable = DurableStreamingTurnRunner(CheckPublicationOwner(), h.store, tools=h.tools,
                                             tool_observations=h.observations)
        with h.tools.bind_stream(durable):
            result = durable.run("chat", "Select the pinned word", model="fixture",
                                 instructions="Use only the selected passage.")
        assert requests == [
            {"model": "fixture", "stream": True, "input": [{"role": "user", "content": "Select the pinned word"}],
             "instructions": "Use only the selected passage.", "tools": h.tools.specifications()},
            {"model": "fixture", "stream": True, "previous_response_id": "tool-response",
             "input": [expected_output], "instructions": "Use only the selected passage.",
             "tools": h.tools.specifications()},
        ]
    assert entered == [arguments]
    assert result.publication["messages"] == [
        {"role": "user", "content": "Select the pinned word"},
        {"role": "assistant", "content": "Selected caf\u00e9."}]
    h.reopen()
    turn, = h.store.recover("chat")
    original, = [e for e in turn["effects"] if e["tool_call"] == item]
    assert original["status"] == "observed"
    assert original["result"]["result"] == expected_output
    receipt = h.grants.get_receipt(original["effect_id"], "read-1")
    assert (receipt.grant.grant_id, receipt.revision, receipt.grant.consumed_at) == (grant_id, 2, 110)
    admission, = [e for e in turn["effects"] if e["tool_call"]["type"] == "world_admission"]
    assert admission["result"]["evidence"] == admission["tool_call"]["arguments"]
    assert admission["result"]["evidence"]["arguments"] == arguments
    assert admission["result"]["evidence"]["claim"]["attempt_id"] == original["effect_id"]
    models = [e for e in turn["effects"] if e["tool_call"]["type"] == "model_request"]
    assert [e["result"]["raw_evidence"] for e in models] == [first, last]
    marker, = [e for e in turn["effects"] if e["tool_call"]["type"] == "stream_publication"]
    assert admission["result"]["evidence"]["active_publication"] == {
        "turn_id": turn["turn_id"], "effect_id": marker["effect_id"],
        "model_effect_id": models[0]["effect_id"]}
    assert marker["result"] == {"type": "stream_publication_recorded"}
    assert turn["status"] == "published"
    assert publication_counts(h.db) == (1, 1)


def test_unbound_world_stream_preserves_baseline_reconciliation_failure(harness):
    # Discriminates on the pinned baseline too: the completed first SSE proposes
    # an approved UTF-8 read, but its owner's publication obligation is unknown.
    h = harness
    (h.root / "note.txt").write_bytes("caf\u00e9".encode("utf-8"))
    item = tool_call("inspect-1", "inspect", '{"path":"note.txt"}')
    grant_id = h.permit(item)
    with round_provider(tool_stream(item)) as (base, requests):
        durable = DurableStreamingTurnRunner(ResponsesClient(base, timeout=3), h.store, tools=h.tools,
                                             tool_observations=h.observations)
        with pytest.raises(DurableStreamingTurnError) as caught:
            durable.run("chat", "Inspect the selected passage")
        assert isinstance(caught.value.__cause__, WorldDispatchError)
        assert caught.value.__cause__.code == "needs_reconciliation"
        assert len(requests) == 1
    assert h.providers.executed == []
    h.reopen()
    turn, = h.store.recover("chat")
    assert turn["effects"][0]["result"]["raw_evidence"] == tool_stream(item)
    assert turn["effects"][1]["tool_call"]["type"] == "stream_publication"
    assert turn["effects"][1]["status"] == "unknown"
    assert h.grants.get(grant_id).revision == 1


@pytest.mark.parametrize("boundary", [
    "model", "tool", "admission", "foreign_marker", "duplicate_marker",
    "malformed_marker", "wrong_model_link", "wrong_initial", "settled_marker", "abandoned_stream",
])
def test_live_stream_binding_rejects_unowned_or_unknown_evidence_before_consumption(tmp_path, boundary):
    class InterferedStore(TurnStore):
        def record_attempt(self, turn_id, effect_id, item):
            if item.get("type") == "model_request" and boundary == "wrong_initial":
                item = {**item, "arguments": {**item["arguments"], "instructions": "unbound authority"}}
            if item.get("type") == "stream_publication":
                if boundary == "malformed_marker":
                    item = {**item, "name": "pretend.publication"}
                elif boundary == "wrong_model_link":
                    item = {**item, "arguments": {"model_effect_id": "not-the-initial-model"}}
            result = super().record_attempt(turn_id, effect_id, item)
            if item.get("type") == "stream_publication" and boundary == "settled_marker":
                self.record_observation(turn_id, effect_id, {"type": "premature"})
            if item.get("type") != "function_call":
                return result
            if boundary in ("model", "tool", "admission"):
                kind = {"model": "model_request", "tool": "function_call", "admission": "world_admission"}[boundary]
                super().record_attempt(turn_id, "other-effect", {
                    "type": kind, "name": "other", "call_id": "other-call", "arguments": {}})
            elif boundary == "duplicate_marker":
                super().record_attempt(turn_id, "duplicate", {
                    "type": "stream_publication", "name": "stream.publish",
                    "call_id": "duplicate", "arguments": {}})
            elif boundary == "foreign_marker":
                self.begin_turn("chat", "earlier", {"schema": "plaino.streaming.proposal/1", "request": {}})
                super().record_attempt("earlier", "foreign", {
                    "type": "stream_publication", "name": "stream.publish",
                    "call_id": "earlier:publication", "arguments": {"model_effect_id": "other-model"}})
            return result

    h = Harness(tmp_path, store_type=InterferedStore)
    try:
        if boundary == "abandoned_stream":
            h.store.begin_turn("chat", "earlier", {"schema": "plaino.streaming.proposal/1", "request": {}})
            h.store.record_attempt("earlier", "foreign", {
                "type": "stream_publication", "name": "stream.publish",
                "call_id": "earlier:publication", "arguments": {"model_effect_id": "other-model"}})
            h.store.record_observation("earlier", "foreign", {"type": "not-a-publication"})
        item = tool_call("inspect-1", "inspect", '{"path":"note.txt"}')
        grant_id = h.permit(item)
        with round_provider(tool_stream(item)) as (base, requests):
            durable = DurableStreamingTurnRunner(ResponsesClient(base, timeout=3), h.store, tools=h.tools,
                                                 tool_observations=h.observations)
            with h.tools.bind_stream(durable), pytest.raises(DurableStreamingTurnError) as caught:
                durable.run("chat", "Inspect the approved source")
            if boundary == "abandoned_stream":
                assert caught.value.code == "needs_reconciliation"
                assert requests == []
            else:
                assert isinstance(caught.value.__cause__, WorldDispatchError)
                assert caught.value.__cause__.code == "needs_reconciliation"
                assert len(requests) == 1
        assert h.providers.executed == []
        h.reopen()
        assert h.grants.get(grant_id).revision == 1
        if boundary == "abandoned_stream":
            assert caught.value.effect_id is None
            retained, = h.store.recover("chat")
            assert retained["turn_id"] == "earlier"
            assert [e["effect_id"] for e in retained["effects"]] == ["foreign"]
        else:
            assert h.grants.get_receipt(caught.value.effect_id, "inspect-1") is None
        assert h.store.messages("chat") == []
        assert h.store.recover("chat")[0]["response"] is None
    finally:
        h.store.close()


@pytest.mark.parametrize("failure", ["lost_ack", "admission_write"])
def test_authorized_stream_failure_reopens_with_original_evidence_and_no_replay(harness, failure):
    h = harness
    effects = h.root / "effects.txt"

    def append(value):
        with effects.open("a", encoding="utf-8") as output:
            output.write(value + "\n")
        raise TimeoutError("acknowledgement lost after file consequence")

    selected = WorldTool("append", "Append an approved value", schema(value="string"), "write",
                         "append-v1:" + str(h.root), lambda **values: None, append)
    h.tools = WorldTools(session_id="chat", store=h.store, grants=h.grants, tools=[selected],
                         select_grant=lambda call: h.selected[call["call_id"]],
                         observations=h.observations, clock=lambda: 110)
    item = tool_call("append-1", "append", '{"value":"approved"}')
    grant_id = h.permit(item)
    if failure == "admission_write":
        # Real transaction rollback, after the separate grant claim committed.
        h.store._connection.executescript("""
            CREATE TRIGGER reject_admission BEFORE INSERT ON events
            WHEN NEW.kind = 'attempt' AND json_extract(NEW.payload_json, '$.type') = 'world_admission'
            BEGIN SELECT RAISE(ABORT, 'injected admission persistence failure'); END;
        """)
    with round_provider(tool_stream(item), events("later", "New deliberate answer")) as (base, requests):
        durable = DurableStreamingTurnRunner(ResponsesClient(base, timeout=3), h.store, tools=h.tools,
                                             tool_observations=h.observations)
        with h.tools.bind_stream(durable), pytest.raises(DurableStreamingTurnError) as caught:
            durable.run("chat", "Append exactly once")
        assert caught.value.code == "needs_reconciliation"
        assert len(requests) == 1
        h.reopen()
        # Explicitly recompose the same public binding on the reopened store.
        h.tools = WorldTools(session_id="chat", store=h.store, grants=h.grants, tools=[selected],
                             select_grant=lambda call: GrantSelection(grant_id, 2),
                             observations=h.observations, clock=lambda: 110)
        durable = DurableStreamingTurnRunner(ResponsesClient(base, timeout=3), h.store, tools=h.tools,
                                             tool_observations=h.observations)
        turn, = durable.recover("chat")
        original, = [e for e in turn["effects"] if e["tool_call"] == item]
        marker, = [e for e in turn["effects"] if e["tool_call"]["type"] == "stream_publication"]
        assert original["status"] == marker["status"] == "unknown"
        assert turn["effects"][0]["result"]["raw_evidence"] == tool_stream(item)
        assert h.store.messages("chat") == []
        receipt = h.grants.get_receipt(original["effect_id"], "append-1")
        assert (receipt.grant.grant_id, receipt.revision) == (grant_id, 2)
        admissions = [e for e in turn["effects"] if e["tool_call"]["type"] == "world_admission"]
        assert len(admissions) == (1 if failure == "lost_ack" else 0)
        if admissions:
            assert admissions[0]["status"] == "observed"
            assert admissions[0]["result"]["evidence"]["arguments"] == {"value": "approved"}
        count = effects.read_text(encoding="utf-8").splitlines() if effects.exists() else []
        assert count == (["approved"] if failure == "lost_ack" else [])
        with pytest.raises(WorldDispatchError, match="needs_reconciliation"):
            h.tools.dispatch(item)
        with h.tools.bind_stream(durable):
            with pytest.raises(WorldDispatchError, match="needs_reconciliation"):
                h.tools.dispatch(item)
            with pytest.raises(DurableStreamingTurnError, match="reconciliation"):
                durable.run("chat", "Try again")
        ordinary = FixtureModel(item)
        with pytest.raises(TurnError, match="reconciliation"):
            h.runner(ordinary).run("chat", "Try ordinary chat")
        assert ordinary.requests == []
        assert len(requests) == 1
        durable.reconcile("chat", turn["turn_id"], {
            "file_readback": count, "provider_readback": "first response completed; no continuation sent",
            "local_readback": "no publication", "decision": "Do not replay; allow deliberate new work"})
        assert durable.recover("chat")[0]["status"] == "reconciled"
        assert h.store.recover("chat")[0]["response"] is None
        assert len(requests) == 1
        with h.tools.bind_stream(durable):
            durable.run("chat", "Give a new answer")
        assert len(requests) == 2
        assert (effects.read_text(encoding="utf-8").splitlines() if effects.exists() else []) == count
        assert publication_counts(h.db) == (1, 1)


def test_stream_binding_requires_shared_owner_and_expires_after_exit(harness):
    h = harness
    # Construction/entry validation has no network, grant or provider effects.
    client = ResponsesClient("http://127.0.0.1:1", timeout=1)
    with TurnStore(h.db) as other_store:
        mismatched = [
            DurableStreamingTurnRunner(client, other_store, tools=h.tools, tool_observations=h.observations),
            DurableStreamingTurnRunner(client, h.store, tools=h.tools, tool_observations=ToolObservations()),
            DurableStreamingTurnRunner(client, h.store, tool_observations=h.observations),
        ]
        for runner in mismatched:
            with pytest.raises(ValueError, match="must share"):
                with h.tools.bind_stream(runner):
                    pytest.fail("mismatched binding entered")
    durable = DurableStreamingTurnRunner(client, h.store, tools=h.tools, tool_observations=h.observations)
    with h.tools.bind_stream(durable):
        with pytest.raises(WorldDispatchError, match="dispatch_in_progress"):
            with h.tools.bind_stream(durable):
                pytest.fail("nested binding entered")
    assert h.store.recover("chat") == []
    assert h.providers.executed == []
    # A valid marker and completed response retained by the owner cannot supply
    # live authorization after its context exits, including in the same process.
    item = tool_call("inspect-1", "inspect", '{"path":"note.txt"}')
    grant_id = h.permit(item)
    with h.tools.bind_stream(durable):
        request = {"model": "fixture", "stream": True, "input": [], "tools": h.tools.specifications()}
        h.store.begin_turn("chat", "turn", {"schema": "plaino.streaming.proposal/1", "request": request})
        h.store.record_attempt("turn", "model", {"type": "model_request", "name": "responses.stream",
                               "call_id": "turn:model:0", "arguments": request})
        h.store.record_attempt("turn", "publication", {"type": "stream_publication", "name": "stream.publish",
                               "call_id": "turn:publication", "arguments": {"model_effect_id": "model"}})
        h.store.record_observation("turn", "model", {
            "schema": "plaino.streaming.observation/1", "status": "completed", "terminal_status": "completed",
            "raw_evidence": tool_stream(item)})
        h.store.record_attempt("turn", "inspect", item)
    before = h.store.recover("chat")
    with pytest.raises(WorldDispatchError, match="needs_reconciliation"):
        h.tools.dispatch(item)
    with h.tools.bind_stream(durable):
        with pytest.raises(WorldDispatchError, match="needs_reconciliation"):
            h.tools.dispatch(item)
    assert h.grants.get(grant_id).revision == 1
    assert h.store.recover("chat") == before
    assert h.providers.executed == []


_ADMISSION_HOST = r'''
import hashlib, json, sys, unittest
from dataclasses import asdict, replace
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import plaino.world_tools as world
from plaino.responses import ResponsesClient
from plaino.store import TurnStore
from plaino.streaming_store import DurableStreamingTurnRunner, DurableStreamingTurnError
from plaino.tool_permissions import grant_permission
assert Path(world.__file__).resolve().is_relative_to(sys.argv[1]) and not Path.cwd().is_relative_to(sys.argv[2])
raises = unittest.TestCase().assertRaises
def forbidden(*args, **kwargs): raise AssertionError("inspection touched execution")
def permit(book, permission, now, one_use=True):
    book.create(grant_permission(permission, source="user", user_event_id="yes", grant_id="pin", now=now-10, expires_at=now+1, one_use=one_use))
def inspect(owner, row=None, turn="turn", effect="fn"):
    row = row or owner.store.recovery_page("chat", limit=1, max_effects=8, max_bytes=100000)["rows"][0]
    return owner.inspect_admission(row, turn_id=turn, effect_id=effect, max_effects=8)
'''
_ADMISSION_API = r'''
now, identity = 2**53 + 3, "fn:world-admission"
definition = world.WorldTool("read", "Read a pin", schema(path="string", line="integer"), "read", "local-v1", forbidden, forbidden)
item = dict(type="function_call", name="read", call_id="selected", arguments=' { "line": 1, "path" : "version\\u002etxt" } ')
arguments, grants = json.loads(item["arguments"]), world.GrantStore("api-grants.sqlite")
with TurnStore("api.sqlite") as store:
    def compose(book=grants, tool=definition, journal=store):
        return world.WorldTools(session_id="chat", store=journal, grants=book, tools=[tool],
                                select_grant=forbidden, observations=world.ToolObservations(), clock=forbidden)
    tools = compose()
    store.create_session("chat")
    store.begin_turn("chat", "turn", {})
    store.record_attempt("turn", "sibling", dict(item, call_id="other"))
    store.record_attempt("turn", "fn", item)
    permission = tools.proposal("read", arguments)
    permit(grants, permission, now, one_use=False)
    raises(ValueError, inspect, tools)
    receipt = grants.claim("pin", permission, expected_revision=1, attempt_id="fn", call_id="selected", now=now).receipt
    grants.revoke("pin", expected_revision=2, source="user", user_event_id="stop", now=now+1)
    original, = store.recovery_page("chat", limit=1, max_effects=8, max_bytes=50000)["rows"]
    report = inspect(tools, original)
    assert (report.state, report.admission_effect_id, report.action) == ("receipt_only", None, "await_readback")
    assert (report.session_id, report.turn_id, report.effect_id, report.call_id) == ("chat", "turn", "fn", "selected")
    assert report.receipt.revision == 2 and report.receipt.grant.revoked_at is None
    assert report.tool_call == item and report.receipt.claimed_at == float(now + 1) == float(now)
    report.tool_call.clear()
    assert original == store.recovery_page("chat", limit=1, max_effects=8, max_bytes=50000)["rows"][0]
    raises(ValueError, inspect, compose(tool=replace(definition, binding="local-v2")))
    wrong, different = world.GrantStore("other.sqlite"), tools.proposal("read", dict(arguments, line=2))
    permit(wrong, different, now)
    assert wrong.claim("pin", different, expected_revision=1, attempt_id="fn", call_id="selected", now=now).allowed
    raises(ValueError, inspect, compose(wrong))
    evidence = dict(schema="plaino.world.admission/1", effect_id="fn", attempt_id="fn", call_id="selected", tool="read",
                    binding="local-v1", arguments=arguments, permission=asdict(permission), claim=asdict(receipt))
    admission = dict(type="world_admission", name="world.admission", call_id=identity, arguments=evidence)
    store.record_attempt("turn", identity, admission)
    raises(ValueError, inspect, tools, original)
    for state in ("admission_pending", "admission_observed"):
        if state == "admission_observed": store.record_observation("turn", identity, dict(type="world_admission", evidence=evidence))
        report = inspect(tools)
        assert (report.state, report.admission_effect_id, report.action) == (state, identity, "await_readback")
        assert inspect(compose(tool=replace(definition, description="Read the selected pin"))) == report
    def inconsistent(details=evidence, *, operation=item, result=None, key=identity, extra=None):
        with TurnStore(":memory:") as other:
            other.create_session("chat")
            other.begin_turn("chat", "turn", {})
            other.record_attempt("turn", "fn", operation)
            other.record_attempt("turn", key, dict(admission, arguments=details))
            if key == identity: other.record_observation("turn", key, dict(type="world_admission", evidence=result or details))
            if extra: other.record_attempt("turn", "other", extra)
            with raises(ValueError) as error: inspect(compose(journal=other))
            assert "version.txt" not in str(error.exception)
    assert float(now+2) == float(now+1) == float(now)
    for offset in (1, 2): inconsistent(dict(evidence, claim=dict(evidence["claim"], claimed_at=now+offset)))
    inconsistent(dict(evidence, arguments=dict(arguments, line=True)))
    inconsistent(dict(evidence, claim=dict(evidence["claim"], revision=3)))
    inconsistent(dict(evidence, active_publication=dict(turn_id="turn", effect_id="foreign", model_effect_id="model")))
    inconsistent(result=dict(evidence, binding="different"))
    inconsistent(operation=dict(item, arguments='{"line":2,"line":1,"path":"version.txt"}'))
    inconsistent({}, key="other")
    for extra in (dict(name="other", call_id="extra", arguments=evidence), dict(admission, call_id="extra")): inconsistent(extra=extra)
    store.record_observation("turn", "fn", {"readback": "settled"})
    raises(ValueError, inspect, tools)
    assert tools.observations.events() == []
'''
_ADMISSION_STREAM = r'''
mode, case, url, call_id, revision = sys.argv[3:]
restart, accesses, entries, selections, checks = mode == "inspect", [], [], [], []
def audit(event, args):
    if event == "open" and str(args[0]).endswith("version.txt"): accesses.append(args[0])
sys.addaudithook(audit)
def read(path, revision):
    entries.append(path)
    raw = Path(path).read_bytes()
    assert "sha256:" + hashlib.sha256(raw).hexdigest() == revision
    print("pinned", raw.decode("ascii"))
    if case == "healthy": return {"version": raw.decode("ascii")}
    raise TimeoutError("lost acknowledgement")
def select(call):
    selections.append(call["call_id"])
    return world.GrantSelection("pin", 1)
definition = world.WorldTool("read_file", "Read a pinned version", schema(path="string", revision="string"),
    "read", "version-v1:" + str(Path.cwd()), lambda path, revision: checks.append(path), read)
grants = world.GrantStore(case + "-grants.sqlite", read_only=restart)
with TurnStore(case + ".sqlite", read_only=restart) as store:
    tools = world.WorldTools(session_id="chat", store=store, grants=grants, tools=[definition],
                             select_grant=select, observations=world.ToolObservations(), clock=lambda: 110)
    runner = DurableStreamingTurnRunner(ResponsesClient(url, timeout=5), store, tools=tools, tool_observations=tools.observations)
    if not restart:
        store.create_session("chat")
        permit(grants, tools.proposal("read_file", dict(path="version.txt", revision=revision)), 110)
        if case == "healthy":
            with tools.bind_stream(runner): runner.run("chat", "Read the pinned version")
            assert entries == ["version.txt"] and len(accesses) == 1 and selections == [call_id]
            assert checks == ["version.txt"] * 2
            assert store.messages("chat")[-1]["role"] == "assistant"
            sys.exit()
        if case == "claim-only":
            store._connection.execute("""CREATE TRIGGER interrupt BEFORE INSERT ON effects
                WHEN json_extract(NEW.tool_call_json, '$.type') = 'world_admission'
                BEGIN SELECT RAISE(ABORT, 'interrupted admission'); END""")
        with tools.bind_stream(runner), raises(DurableStreamingTurnError) as error: runner.run("chat", "Read the pinned version")
        assert error.exception.code == "needs_reconciliation" and selections == [call_id]
        count = int(case == "lost-ack")
        assert entries == ["version.txt"] * count and len(accesses) == count and checks == ["version.txt"] * (count + 1)
    else:
        locators = store.unobserved_page(limit=8, max_metadata_bytes=4096)["rows"]
        selected, = [entry for entry in locators if entry["call_id"] == call_id]
        report = inspect(tools, turn=selected["turn_id"], effect=selected["effect_id"])
        assert report.receipt.revision == 2 and report.receipt.grant.grant_id == "pin"
        print(report.call_id, report.state, report.action.value)
        with raises(world.WorldDispatchError) as blocked: tools.dispatch(report.tool_call)
        assert blocked.exception.code == "needs_reconciliation"
        with tools.bind_stream(runner), raises(DurableStreamingTurnError) as blocked: runner.run("chat", "Try again")
        assert blocked.exception.code == "needs_reconciliation" and accesses == entries == selections == checks == tools.observations.events() == []
'''


def test_installed_inspect_interrupted_world_admission(tmp_path, installed_cli, provider):
    root, target = Path(__file__).resolve().parents[1], installed_cli[1]
    base, requests, replies = provider
    def host(script, *args):
        code = _ADMISSION_HOST + inspect.getsource(schema) + script
        run = subprocess.run([sys.executable, "-I", "-S", "-B", "-W", "error", "-c", code, target, root, *args],
                             cwd=tmp_path, capture_output=True, text=True, timeout=60)
        assert run.returncode == 0 and not run.stderr, run.stdout + run.stderr
        return run.stdout.strip()
    host(_ADMISSION_API)
    revision, version = file_revision(b"3.14"), tmp_path / "version.txt"
    for case, call_id, state in [("claim-only", "read-1", "receipt_only"), ("lost-ack", "read-2", "admission_observed")]:
        version.write_bytes(b"3.14")
        item = tool_call(call_id, "read_file", json.dumps(dict(path="version.txt", revision=revision)))
        stream = tool_stream(item)
        if case == "lost-ack": stream[-1]["response_id"] = None
        payload = wire(stream)
        if case == "lost-ack":
            payload = b"".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode() for event in stream)
        replies.append(sse_reply(payload))
        args = case, f"{base.removesuffix('/v1')}/{case}/v1", call_id, revision
        assert host(_ADMISSION_STREAM, "start", *args) == ("pinned 3.14" if case == "lost-ack" else "")
        turns, grants = tmp_path / f"{case}.sqlite", tmp_path / f"{case}-grants.sqlite"
        with closing(sqlite3.connect(turns.as_uri() + "?mode=ro", uri=True)) as db:
            rows = db.execute("""SELECT effect_id, call_id, json_extract(tool_call_json, '$.type'), result_json
                                 FROM effects ORDER BY rowid""").fetchall()
            assert [kind for _, _, kind, result in rows if result is None] == ["stream_publication", "function_call"]
            effect_id, = [identity for identity, name, kind, _ in rows if kind == "function_call" and name == call_id]
            assert sum(kind == "world_admission" for _, _, kind, _ in rows) == int(case == "lost-ack")
            assert db.execute("SELECT response_json FROM turns").fetchall() == [(None,)]
        with closing(sqlite3.connect(grants.as_uri() + "?mode=ro", uri=True)) as db:
            assert db.execute("SELECT attempt_id, call_id, revision FROM plaino_grant_receipts").fetchall() == [
                (effect_id, call_id, 2)]
            assert db.execute("SELECT revision FROM plaino_grants").fetchall() == [(2,)]
        version.write_bytes(b"changed")
        before = turns.read_bytes(), grants.read_bytes(), len(requests)
        output = host(_ADMISSION_STREAM, "inspect", *args)
        assert (turns.read_bytes(), grants.read_bytes(), len(requests)) == before
        assert output == f"{call_id} {state} await_readback"
        print(output)
    assert [request["path"] for request in requests] == ["/claim-only/v1/responses", "/lost-ack/v1/responses"]
    version.write_bytes(b"3.14")
    replies.extend([sse_reply(wire(tool_stream(dict(item, call_id="control")))),
                    sse_reply(wire(events("control", "Healthy answer")))])
    assert host(_ADMISSION_STREAM, "start", "healthy", base, "control", revision) == "pinned 3.14"
    assert len(requests) == 4
    (root / ".state").mkdir(exist_ok=True)
    for name in ("claim-only.sqlite", "claim-only-grants.sqlite"):
        shutil.copyfile(tmp_path / name, root / ".state" / f"atdd-{name}")


_CI_REVIEW = r'''
from plaino.cancellation import CancellationToken
from plaino.grant_store import GrantStore
from plaino.session import ToolObservations, TurnRunner

case, url, encoded_call = sys.argv[3:]
item = json.loads(encoded_call)
arguments = json.loads(item["arguments"])
turn_path, grant_path = Path(case + "-turns.sqlite"), Path(case + "-grants.sqlite")
prompt = "Which Python version does CI use?"
token = CancellationToken()
checks, selections, samples, entries = [], [], [], []

def withdraw():
    GrantStore(grant_path).revoke("review", expected_revision=2, source="user",
                                  user_event_id="withdraw", now=111)

def preflight(path, revision):
    assert path == "ci.txt" and revision == arguments["revision"]
    checks.append(path)
    if len(checks) == 2:
        with TurnStore(turn_path, read_only=True) as reader:
            pending, = reader.recover("chat")
            admission = pending["effects"][-1]
            assert admission["status"] == "observed"
            assert admission["result"]["evidence"]["claim"]["claimed_at"] == 110
        if case == "preflight":
            withdraw()

def lookup(path, revision):
    entries.append(path)
    raw = Path(path).read_bytes()
    if file_revision(raw) != revision:
        raise world.WorldPreconditionError("stale_revision")
    return {"python": raw.decode("ascii")}

def select(call):
    selections.append(call["call_id"])
    return world.GrantSelection("review", 1)

def clock():
    samples.append(len(checks))
    if len(samples) == 1:
        return 110
    assert samples == [1, 2] and not entries
    if case in ("withdraw", "direct", "stream"):
        withdraw()
    elif case == "reusable":
        other = GrantStore(grant_path).claim("review", proposal, expected_revision=2,
            attempt_id="other", call_id="call-other", now=111)
        assert other.allowed and other.revision == 3
    elif case == "cancel":
        token.request()
    return 200 if case == "expire" else 112

definition = world.WorldTool("lookup", "Read the pinned CI version", schema(path="string", revision="string"),
                             "read", "ci:v1", preflight, lookup)
def compose(store, grants):
    return world.WorldTools(session_id="chat", store=store, grants=grants, tools=[definition],
        select_grant=select, observations=ToolObservations(), clock=clock, cancellation=token)

def stream_owner(tools):
    return DurableStreamingTurnRunner(ResponsesClient(url, timeout=5), tools.store,
                                      tools=tools, tool_observations=tools.observations)

book = GrantStore(grant_path)
with TurnStore(turn_path) as store:
    store.create_session("chat")
    tools = compose(store, book)
    assert [spec["name"] for spec in tools.specifications()] == ["lookup"]
    proposal = tools.proposal("lookup", arguments)
    grant = grant_permission(proposal, grant_id="review", source="user", user_event_id="approve",
                             now=100, expires_at=200, one_use=case != "reusable")
    book.create(grant)
    assert checks == selections == samples == entries == tools.observations.events() == []
    assert store.events("chat") == [] and book.get("review").revision == 1
    if case == "direct":
        runner = TurnRunner(ResponsesClient(url, timeout=5), tools, store, tool_observations=tools.observations)
        runner.run("chat", prompt, model="fixture")
    elif case == "stream":
        runner = stream_owner(tools)
        with tools.bind_stream(runner), raises(DurableStreamingTurnError) as lost:
            runner.run("chat", prompt, model="fixture")
        assert lost.exception.code == "stream_unknown"
    else:
        store.begin_turn("chat", "turn", {"model": "fixture"})
        store.record_attempt("turn", "owned", item)
        result = tools.dispatch(item)
        store.record_observation("turn", "owned", result)
    original, = store.recover("chat")

expected_entries = ["ci.txt"] if case == "valid" else []
assert entries == expected_entries, (case, entries, book.get("review"))
assert checks == ["ci.txt"] * 2 and selections == ["call-ci"]
before = turn_path.read_bytes(), grant_path.read_bytes()
readonly = GrantStore(grant_path, read_only=True)
with TurnStore(turn_path, read_only=True) as store:
    turn, = store.recover("chat")
    assert turn == original
    effects = turn["effects"]
    function, = [effect for effect in effects if effect["tool_call"] == item]
    admission, = [effect for effect in effects if effect["tool_call"]["type"] == "world_admission"]
    assert function["status"] == admission["status"] == "observed"
    identity = function["effect_id"]
    assert admission["effect_id"] == identity + ":world-admission"
    evidence = admission["result"]["evidence"]
    assert evidence == admission["tool_call"]["arguments"]
    assert evidence["effect_id"] == evidence["attempt_id"] == identity
    assert (evidence["tool"], evidence["binding"], evidence["call_id"]) == ("lookup", "ci:v1", "call-ci")
    assert evidence["arguments"] == arguments and evidence["permission"] == asdict(proposal)
    receipt = readonly.get_receipt(identity, "call-ci")
    assert asdict(receipt) == evidence["claim"]
    assert (receipt.revision, receipt.claimed_at) == (2, 110)
    assert receipt.grant == replace(grant, consumed_at=110 if grant.one_use else None)
    current, = readonly.list_grants("chat", max_grants=1, max_bytes=4096)
    if grant.one_use:
        assert readonly.list_receipts("chat", max_receipts=1, max_bytes=4096) == (receipt,)
    output = function["result"]["result"] if case == "stream" else function["result"]
    code = {"expire": "expired", "cancel": "cancelled", "reusable": "stale_grant_revision"}.get(case, "revoked")
    expected = {"python": "3.13"} if case == "valid" else refusal(code)
    assert output == {"type": "function_call_output", "call_id": "call-ci",
                      "output": json.dumps(expected, separators=(",", ":"))}
    if case in ("preflight", "withdraw", "direct", "stream"):
        assert (current.revision, current.revocation_user_event_id) == (3, "withdraw")
        assert current.grant == replace(receipt.grant, revoked_at=111)
    if case == "direct":
        assert turn["status"] == "published" and all(effect["status"] == "observed" for effect in effects)
        assert turn["response"]["messages"][-1] == {"role": "assistant", "content": "Lookup refused."}
        print(json.loads(output["output"])["error"]["message"])
    if case == "stream":
        recovered, = stream_owner(compose(store, readonly)).recover("chat")
        assert recovered["status"] == "needs_reconciliation" and recovered["effects"] == effects
        assert turn["response"] is None and store.messages("chat") == []
        first, followup = [effect for effect in effects if effect["tool_call"]["type"] == "model_request"]
        assert (lost.exception.turn_id, lost.exception.effect_id) == (turn["turn_id"], followup["effect_id"])
        marker, = [effect for effect in effects if effect["tool_call"]["type"] == "stream_publication"]
        assert {effect["effect_id"] for effect in effects if effect["status"] == "unknown"} == {
            followup["effect_id"], marker["effect_id"]}
        assert evidence["active_publication"] == {"turn_id": turn["turn_id"], "effect_id": marker["effect_id"],
                                                "model_effect_id": first["effect_id"]}
        print(recovered["status"])
assert before == (turn_path.read_bytes(), grant_path.read_bytes())
with TurnStore(turn_path) as store:
    tools = compose(store, GrantStore(grant_path))
    with raises(world.WorldDispatchError) as replay:
        tools.dispatch(item)
    assert replay.exception.code == "already_observed"
    if case == "stream":
        runner = stream_owner(tools)
        with tools.bind_stream(runner), raises(DurableStreamingTurnError) as blocked:
            runner.run("chat", prompt, model="fixture")
        assert blocked.exception.code == "needs_reconciliation"
    assert store.recover("chat") == [original] and not tools.observations.events()
assert entries == expected_entries and selections == ["call-ci"] and checks == ["ci.txt"] * 2
assert grant_path.read_bytes() == before[1]
'''


def _run_ci_review(tmp_path, installed_cli, case, provider=None):
    root, target = Path(__file__).resolve().parents[1], installed_cli[1]
    state = tmp_path / ".state"
    state.mkdir()
    raw = b"3.13"
    (state / "ci.txt").write_bytes(raw)
    arguments = {"path": "ci.txt", "revision": file_revision(raw)}
    item = tool_call("call-ci", "lookup", json.dumps(arguments))
    url = ""
    if provider is not None:
        base, requests, replies = provider
        url = base.removesuffix("/v1") + f"/{case}/v1"
        if case == "stream":
            replies.extend([sse_reply(wire(tool_stream(item, identity="ci-parent"))), "disconnect"])
        else:
            replies.extend([dict(completed(response_id="ci-parent"), output=[item]), completed("Lookup refused.")])
    code = _ADMISSION_HOST + inspect.getsource(schema) + inspect.getsource(file_revision) + inspect.getsource(refusal)
    run = subprocess.run([sys.executable, "-I", "-S", "-B", "-W", "error", "-c", code + _CI_REVIEW,
                          target, root, case, url, json.dumps(item)], cwd=state, capture_output=True,
                         text=True, timeout=30)
    assert run.returncode == 0 and not run.stderr, run.stdout + run.stderr
    if provider is not None:
        assert [request["path"] for request in requests] == [f"/{case}/v1/responses"] * 2
        spec = {"type": "function", "name": "lookup", "strict": False, "description": "Read the pinned CI version",
                "parameters": schema(path="string", revision="string")}
        common = {"model": "fixture", "stream": case == "stream", "tools": [spec]}
        output = {"type": "function_call_output", "call_id": "call-ci",
                  "output": json.dumps(refusal("revoked"), separators=(",", ":"))}
        assert [request["body"] for request in requests] == [
            {**common, "input": [{"role": "user", "content": "Which Python version does CI use?"}]},
            {**common, "previous_response_id": "ci-parent", "input": [output]},
        ]
        assert publication_counts(state / f"{case}-turns.sqlite") == ((0, 0) if case == "stream" else (1, 1))
        print(run.stdout.strip())


@pytest.mark.parametrize("case", ["valid", "preflight", "withdraw", "expire", "cancel", "reusable"])
def test_installed_ci_dispatch_at_final_clock(tmp_path, installed_cli, case):
    _run_ci_review(tmp_path, installed_cli, case)


def test_installed_ci_withdrawal_before_direct_read(tmp_path, installed_cli, provider):
    _run_ci_review(tmp_path, installed_cli, "direct", provider)


def test_installed_ci_withdrawal_before_stream_read(tmp_path, installed_cli, provider):
    _run_ci_review(tmp_path, installed_cli, "stream", provider)


_PIN_LOOKUP = r'''
from plaino.session import TurnError, TurnRunner

mode, url, description = sys.argv[3:]
restart = mode == "inspect"
arguments = dict(target="ci/version", revision="r7")
parameters = schema(target="string", revision="string")
parameters["properties"]["revision"]["description"] = "Pinned revision"

def read(target, revision):
    with Path("entries").open("a", encoding="utf-8") as log:
        print(target, revision, file=log)
    raise TimeoutError("lost acknowledgement")

definition = world.WorldTool("read_pin", description, parameters, "read", "ci:v1",
                             forbidden if restart else lambda target, revision: None, read)
grants = world.GrantStore("grants.sqlite", read_only=restart)
client = ResponsesClient(url, timeout=5)
with TurnStore("turns.sqlite", read_only=restart) as store:
    def compose(tool):
        return world.WorldTools(session_id="ci", store=store, grants=grants, tools=[tool],
            observations=world.ToolObservations(), clock=forbidden if restart else lambda: 110,
            select_grant=forbidden if restart else lambda call: world.GrantSelection("g", 1))

    tools = compose(definition)
    runner = DurableStreamingTurnRunner(client, store, tools=tools, tool_observations=tools.observations)
    proposal = tools.proposal("read_pin", arguments)
    if not restart:
        store.create_session("ci")
        grants.create(grant_permission(proposal, source="user", user_event_id="approve", grant_id="g",
                                       now=100, expires_at=120))
        with tools.bind_stream(runner), raises(DurableStreamingTurnError) as failure:
            runner.run("ci", "Read the CI version")
        assert failure.exception.code == "needs_reconciliation"
    else:
        row, = store.recovery_page("ci", limit=1, max_effects=8, max_bytes=100000)["rows"]
        effect, = [entry for entry in row["effects"] if entry["call_id"] == "read-1"]
        def lookup(owner):
            return owner.inspect_admission(row, turn_id=row["turn_id"], effect_id=effect["effect_id"], max_effects=8)

        report = lookup(tools)
        assert report.receipt.grant.proposal == proposal
        assert report.receipt.grant.grant_id == "g" and report.receipt.revision == 2
        assert report.state == "admission_observed" and report.action == "await_readback"
        print(f"{report.call_id}: {report.state}; {report.action.value}")
        print(json.dumps(asdict(report)))
        changed = schema(target="string", revision="string")
        changed["properties"]["revision"]["description"] = "Latest revision"
        for delta in (dict(binding="ci:v2"), dict(name="read_other"), dict(effect="write"), dict(parameters=changed)):
            raises(ValueError, lookup, compose(replace(definition, **delta)))
        for delta in (dict(revision="r8"), dict(target="other/version")):
            assert tools.proposal("read_pin", dict(arguments, **delta)) != proposal
        direct = TurnRunner(client, tools, store, tool_observations=tools.observations)
        with raises(TurnError) as blocked:
            direct.run("ci", "Read the CI version")
        assert blocked.exception.code == "needs_reconciliation"
        with tools.bind_stream(runner), raises(DurableStreamingTurnError) as blocked:
            runner.run("ci", "Read the CI version")
        assert blocked.exception.code == "needs_reconciliation" and not tools.observations.events()
'''


def test_installed_reworded_lookup_keeps_pending_admission(tmp_path, installed_cli, provider):
    base, requests, replies = provider
    root, target = Path(__file__).resolve().parents[1], installed_cli[1]
    code = _ADMISSION_HOST + inspect.getsource(schema) + _PIN_LOOKUP

    def host(mode, description):
        run = subprocess.run([sys.executable, "-I", "-S", "-B", "-W", "error", "-c", code,
                              target, root, mode, base, description],
                             cwd=tmp_path, capture_output=True, text=True, timeout=60)
        assert run.returncode == 0 and not run.stderr, run.stdout + run.stderr
        return run.stdout.strip()

    item = tool_call("read-1", "read_pin", ' { "target": "ci/version", "revision": "r7" } ')
    replies.append(sse_reply(wire(tool_stream(item))))
    host("start", "Read version")
    turns, grants = tmp_path / "turns.sqlite", tmp_path / "grants.sqlite"
    before = turns.read_bytes(), grants.read_bytes()
    control = host("inspect", "Read version")
    reopened = host("inspect", "Read CI version")
    assert reopened == control
    summary, details = reopened.splitlines()
    assert summary == "read-1: admission_observed; await_readback"
    print(summary)
    report = json.loads(details)
    status = subprocess.run([sys.executable, "-S", "-B", "-W", "error", "-m", "plaino.cli", "--state-status",
                             "--durable-stream", "--state", turns, "--session-id", "ci"], cwd=tmp_path,
                            env={**os.environ, "PYTHONPATH": str(installed_cli[1])},
                            capture_output=True, text=True, timeout=30)
    assert status.returncode == 0 and not status.stderr, status.stdout + status.stderr
    turn, = json.loads(status.stdout)["turns"]
    assert turn["status"] == "needs_reconciliation" and turn["turn_id"] == report["turn_id"]
    print(turn["status"])
    assert (turns.read_bytes(), grants.read_bytes()) == before
    assert [request["path"] for request in requests] == ["/v1/responses"]
    assert (tmp_path / "entries").read_text(encoding="utf-8").splitlines() == ["ci/version r7"]
    with closing(sqlite3.connect(turns.as_uri() + "?mode=ro", uri=True)) as db:
        saved, = db.execute("SELECT session_id, turn_id, request_json, response_json FROM turns").fetchall()
        assert saved[:2] == ("ci", report["turn_id"]) and saved[3] is None
        assert not db.execute("SELECT 1 FROM messages").fetchall()
        model, publication, function, admission, diagnostic = db.execute(
            "SELECT effect_id, tool_call_json, result_json FROM effects ORDER BY rowid").fetchall()
        request = json.loads(saved[2])["request"]
        assert request == requests[0]["body"] == json.loads(model[1])["arguments"]
        assert request["tools"][0]["description"] == "Read version"
        terminal = json.loads(model[2])["raw_evidence"][-1]
        assert terminal["type"] == "response.completed" and terminal["response"]["output"] == [item]
        assert json.loads(publication[1])["type"] == "stream_publication" and publication[2] is None
        assert function[0] == report["effect_id"] and function[2] is None
        assert json.loads(function[1]) == report["tool_call"] == item
        assert admission[0] == report["admission_effect_id"] == function[0] + ":world-admission"
        evidence = json.loads(admission[2])["evidence"]
        assert evidence["binding"] == "ci:v1" and evidence["claim"] == report["receipt"]
        assert evidence["active_publication"]["effect_id"] == publication[0]
        assert diagnostic[0] == report["diagnostic_effect_id"] and json.loads(diagnostic[2]) == report["diagnostic"]
        assert report["session_id"] == "ci" and report["handler_started"] and report["phase"] == "failed"
    with closing(sqlite3.connect(grants.as_uri() + "?mode=ro", uri=True)) as db:
        assert db.execute("SELECT attempt_id, call_id, grant_id, revision FROM plaino_grant_receipts").fetchall() == [
            (function[0], "read-1", "g", 2)]


@pytest.mark.parametrize("defect", ["missing", "blank", "nontext", "continuation"])
def test_pending_lookup_requires_consistent_historical_catalogue(harness, monkeypatch, defect):
    def lose_ack(path):
        harness.providers.executed.append("inspect")
        raise TimeoutError("lost acknowledgement")

    monkeypatch.setattr(harness.providers, "inspect", lose_ack)
    harness.tools = harness.compose()
    prior = tool_call("prior", "search", '{"query":"old"}')
    selected = tool_call("pending", "inspect", '{"path":"note.txt"}')
    harness.permit(prior)
    harness.permit(selected)
    with round_provider(tool_stream(prior, identity="first"), tool_stream(selected)) as (base, requests):
        runner = DurableStreamingTurnRunner(ResponsesClient(base), harness.store, tools=harness.tools,
                                            tool_observations=harness.observations)
        with harness.tools.bind_stream(runner), pytest.raises(DurableStreamingTurnError) as failure:
            runner.run("chat", "Find and inspect", max_tool_rounds=2)
        assert failure.value.code == "needs_reconciliation" and len(requests) == 2

    def page():
        row, = harness.store.recovery_page("chat", limit=1, max_effects=16, max_bytes=500000)["rows"]
        return row

    def lookup(row):
        return harness.tools.inspect_admission(row, turn_id=row["turn_id"], effect_id=failure.value.effect_id,
                                               max_effects=16)

    original = page()
    assert lookup(original).call_id == "pending"
    damaged = deepcopy(original)
    proposal = damaged["request"]
    models = [entry["tool_call"] for entry in damaged["effects"] if entry["tool_call"]["type"] == "model_request"]
    if defect == "continuation":
        sibling, = [spec for spec in models[1]["arguments"]["tools"] if spec["name"] == "search"]
        sibling["description"] = "Different search wording"
    else:
        for request in [proposal["request"], *(model["arguments"] for model in models)]:
            tool, = [spec for spec in request["tools"] if spec["name"] == "inspect"]
            if defect == "missing":
                del tool["description"]
            else:
                tool["description"] = "  " if defect == "blank" else 7
    with closing(sqlite3.connect(harness.db)) as db, db:
        db.execute("UPDATE turns SET request_json = ?", (json.dumps(proposal),))
        db.executemany("UPDATE effects SET tool_call_json = ? WHERE call_id = ?",
                       [(json.dumps(model), model["call_id"]) for model in models])
    harness.reopen()
    assert page() == damaged
    with pytest.raises(ValueError):
        lookup(original)
    with pytest.raises(ValueError):
        lookup(page())
    assert harness.providers.executed == ["search", "inspect"]


@pytest.mark.parametrize("variant", ["ordinary", "numbered", "diagnostic_pending"])
def test_opaque_binding_survives_multiround_admission_restart(harness, monkeypatch, variant):
    definition = replace(harness.providers.tools()[1], binding="b" * 513)
    monkeypatch.setattr(harness.providers, "tools", lambda: [definition])
    harness.tools = harness.compose()
    first, selected = [tool_call(key, "inspect", '{"path":"note.txt"}') for key in ("first", "second")]
    for item in (first, selected): harness.permit(item)
    from plaino.streaming_turn import NumberedStreamingTurnLimits
    streams = [tool_stream(first, identity="prior"), tool_stream(selected)]
    if variant == "numbered":
        for stream in streams:
            for index, event in enumerate(stream): event["sequence_number"] = 7 + index
    harness.store._connection.executescript(f"""CREATE TRIGGER interrupt BEFORE UPDATE OF result_json ON effects
        WHEN OLD.call_id='second' OR ('{variant}'='diagnostic_pending' AND
        json_extract(OLD.tool_call_json,'$.type')='dispatch_observation') BEGIN SELECT RAISE(ABORT, 'lost write'); END;""")
    with round_provider(*streams) as (base, requests):
        runner = DurableStreamingTurnRunner(ResponsesClient(base), harness.store, tools=harness.tools,
            tool_observations=harness.observations, limits=NumberedStreamingTurnLimits(7) if variant == "numbered" else None)
        with harness.tools.bind_stream(runner), pytest.raises(DurableStreamingTurnError) as failure:
            runner.run("chat", "Inspect twice", max_tool_rounds=2)
        harness.reopen()
        row, = harness.store.recovery_page("chat", limit=1, max_effects=16, max_bytes=500000)["rows"]
        report = harness.tools.inspect_admission(row, turn_id=failure.value.turn_id,
                                                effect_id=failure.value.effect_id, max_effects=16)
        reworded = replace(definition, description="Inspect the pinned file")
        monkeypatch.setattr(harness.providers, "tools", lambda: [reworded])
        assert harness.compose().inspect_admission(row, turn_id=report.turn_id, effect_id=report.effect_id,
                                                   max_effects=16) == report
        assert (report.call_id, report.state, report.action) == ("second", "admission_observed", "await_readback")
        assert report.receipt.revision == 2 and harness.providers.executed == ["inspect"] * 2
        assert report.diagnostic_status == ("unknown" if variant == "diagnostic_pending" else "observed")
        assert (report.diagnostic is None) == (variant == "diagnostic_pending")
        with pytest.raises(WorldDispatchError, match="needs_reconciliation"): harness.tools.dispatch(selected)
        assert len(requests) == 2
