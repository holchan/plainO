"""Real Windows children establish local guarantees; fixtures test substitution."""

import base64
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import FrozenInstanceError, replace
from functools import partial
import importlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

import pytest

from test_cli import installed_cli, provider as responses_server, sse_reply, sse_wire, stream_events

from plaino.process_tools import (
    AmbiguousLaunch, CapturedOutput, LocalProcessProvider, ProcessObservation,
    ProcessRequest, ProcessWorld, process_turn_observer, process_world_tool, register_process_tools,
)
from plaino.session import ToolObservations
from plaino.tools import ToolRegistry
from plaino.world_tools import WorldPreconditionError


def arguments(tmp_path, code="print('verified')", **overrides):
    values = dict(operation_id="verification", executable=sys.executable,
                  argv=["-I", "-c", code], cwd=str(tmp_path), environment_policy="replace",
                  environment={}, timeout_seconds=5, stdin="", max_input_bytes=0,
                  max_stdout_bytes=4096, max_stderr_bytes=4096)
    values.update(overrides)
    return values


def decoded(result, stream="stdout"):
    return base64.b64decode(result[stream]["base64"])


def dispatch(registry, name, call_id, **values):
    return json.loads(registry.dispatch(dict(name=name, call_id=call_id,
                                             arguments=json.dumps(values)))["output"])


@pytest.fixture
def provider():
    with LocalProcessProvider() as owned:
        yield owned


def wait_until(predicate):
    deadline = time.monotonic() + 5
    while not predicate():
        assert time.monotonic() < deadline, "child did not reach the expected boundary"
        time.sleep(0.01)


class NativeProcess:
    """Independent kernel-handle witness, acquired while the process is alive."""

    def __init__(self, pid):
        import ctypes
        from ctypes import wintypes as w

        self.c = ctypes
        self.kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        self.kernel.OpenProcess.argtypes = [w.DWORD, w.BOOL, w.DWORD]
        self.kernel.OpenProcess.restype = w.HANDLE
        self.kernel.WaitForSingleObject.argtypes = [w.HANDLE, w.DWORD]
        self.kernel.WaitForSingleObject.restype = w.DWORD
        self.kernel.CloseHandle.argtypes = [w.HANDLE]
        self.kernel.CloseHandle.restype = w.BOOL
        self.handle = self.kernel.OpenProcess(0x100001, False, pid)
        assert self.handle, "process must still be alive when acquiring its witness"

    def exited(self, timeout_ms=5000):
        return self.kernel.WaitForSingleObject(self.handle, timeout_ms) == 0

    def close(self):
        self.kernel.CloseHandle(self.handle)

    def terminate(self):
        from ctypes import wintypes as w

        self.kernel.TerminateProcess.argtypes = [w.HANDLE, w.UINT]
        self.kernel.TerminateProcess.restype = w.BOOL
        assert self.kernel.TerminateProcess(self.handle, 1)


def test_registered_dispatch_returns_real_exit_and_exact_binary_output(tmp_path, provider):
    observations = ToolObservations()
    registry = ToolRegistry(observe=process_turn_observer(observations))
    world = register_process_tools(registry, provider=provider, authorize=lambda request: True)
    values = arguments(tmp_path, "import os; os.write(1,b'\\x00\\xffOK'); os.write(2,b'warning'); raise SystemExit(7)")
    result = dispatch(registry, "run_process", "call-1", **values)
    assert result["operation_id"] == "verification"
    assert result["state"] == "exited" and result["exit_code"] == 7
    assert [event["phase"] for event in observations.events()] == ["attempted", "completed"]
    assert result["direct_child_exited"] is True and result["descendants_quiescent"] is True
    assert decoded(result) == b"\x00\xffOK" and decoded(result, "stderr") == b"warning"
    assert result["stdout"] == dict(base64="AP9PSw==", retained_bytes=4, observed_bytes=4,
                                    truncated=False, eof=True, complete=True)
    assert result["input_bytes_written"] == 0 and result["input_complete"]
    assert world.read_process("verification")["exit_code"] == 7
    assert dispatch(registry, "run_process", "call-1", **values)["error"]["code"] == "duplicate_call"
    assert dispatch(registry, "run_process", "call-2", **values)["error"]["code"] == "duplicate_operation"


def test_direct_api_has_no_registry_dependency_and_real_success(tmp_path, provider):
    world = ProcessWorld(provider, authorize=lambda request: True)
    result = world.run_process(**arguments(tmp_path))
    assert result["exit_code"] == 0 and result["state"] == "exited"
    assert decoded(result) == b"verified\r\n"
    assert result["stderr"]["complete"] and not result["cancellation_requested"]


def test_local_child_has_no_console_window(tmp_path, provider):
    code = "import ctypes; print(ctypes.windll.kernel32.GetConsoleWindow())"
    result = ProcessWorld(provider, authorize=lambda request: True).run_process(**arguments(tmp_path, code))
    assert result["exit_code"] == 0 and decoded(result) == b"0\r\n"


def test_failed_job_close_remains_visible_and_can_be_explicitly_reconciled(tmp_path, provider, monkeypatch):
    from plaino.process_tools import _WindowsJob

    result = ProcessWorld(provider, authorize=lambda request: True).run_process(**arguments(tmp_path))
    assert result["exit_code"] == 0
    native_close = _WindowsJob.close
    calls = []

    def fail_first_close(job):
        calls.append(job)
        if len(calls) == 1:
            raise OSError("injected kernel close failure")
        native_close(job)

    monkeypatch.setattr(_WindowsJob, "close", fail_first_close)
    with pytest.raises(ExceptionGroup, match="process cleanup remains incomplete"):
        provider.close()
    provider.close()
    assert len(calls) == 2, "failed ownership cleanup must remain available for reconciliation"


def test_environment_cwd_stdin_and_literal_argv(tmp_path, provider, monkeypatch):
    monkeypatch.setenv("PLAINO_TEST_UNSELECTED", "unselected-environment-canary")
    code = """import json, os, sys
raw = sys.stdin.buffer.read()
print(json.dumps([os.getcwd(), os.getenv('PLAINO_TEST_UNSELECTED'), os.getenv('SELECTED'), sys.argv[1:], raw.hex()]))
"""
    literal = ["", "a b", 'quote"value', "$(not-executed)", "& echo forbidden", "é🙂"]
    world = ProcessWorld(provider, authorize=lambda request: True)
    result = world.run_process(**arguments(tmp_path, code, argv=["-I", "-c", code, *literal],
                                           stdin="é🙂\n", max_input_bytes=7, environment={"SELECTED": "chosen"}))
    assert result["state"] == "exited" and result["exit_code"] == 0
    assert json.loads(decoded(result)) == [str(tmp_path), None, "chosen", literal, "c3a9f09f99820a"]
    assert result["input_bytes_written"] == 7 and result["input_complete"]
    inherited = world.run_process(**arguments(tmp_path, "import os; print(os.getenv('PLAINO_TEST_UNSELECTED'))",
                                               operation_id="inherit", environment_policy="inherit"))
    assert decoded(inherited) == b"unselected-environment-canary\r\n"


@pytest.mark.parametrize("name", ["PLAINO_TEST_OVERLAY", "plaino_test_overlay"])
def test_inherited_windows_environment_overlay_ignores_name_case(tmp_path, provider, monkeypatch, name):
    monkeypatch.setenv("PLAINO_TEST_OVERLAY", "inherited-value")
    result = ProcessWorld(provider, authorize=lambda request: True).run_process(**arguments(
        tmp_path, "import os; print(os.environ['PLAINO_TEST_OVERLAY'])",
        environment_policy="inherit", environment={name: "selected-value"}))
    assert result["state"] == "exited" and result["exit_code"] == 0
    assert decoded(result) == b"selected-value\r\n"


@pytest.mark.parametrize("stdout_budget,stderr_budget", [(0, 0), (3, 5), (65536, 65536)])
def test_streams_are_drained_concurrently_and_retention_is_bounded(tmp_path, provider, stdout_budget, stderr_budget):
    code = """import os
for i in range(256):
    os.write(1, b'A'*4096)
    os.write(2, b'B'*4096)
"""
    result = ProcessWorld(provider, authorize=lambda request: True).run_process(
        **arguments(tmp_path, code, max_stdout_bytes=stdout_budget, max_stderr_bytes=stderr_budget))
    assert result["state"] == "exited" and result["exit_code"] == 0
    for stream, byte, budget in (("stdout", b"A", stdout_budget), ("stderr", b"B", stderr_budget)):
        assert decoded(result, stream) == byte * budget
        assert result[stream]["observed_bytes"] == 1048576
        assert result[stream]["retained_bytes"] == budget
        assert result[stream]["truncated"] and result[stream]["eof"] and not result[stream]["complete"]


def test_large_stdin_and_output_do_not_deadlock(tmp_path, provider):
    code = "import sys; sys.stdout.buffer.write(b'x'*131072); sys.stdout.flush(); print(len(sys.stdin.buffer.read()))"
    result = ProcessWorld(provider, authorize=lambda request: True).run_process(
        **arguments(tmp_path, code, stdin="z" * 1048576, max_input_bytes=1048576, max_stdout_bytes=131100))
    assert result["state"] == "exited" and result["exit_code"] == 0
    assert decoded(result) == b"x" * 131072 + b"1048576\r\n"
    assert result["input_complete"] and result["input_bytes_written"] == 1048576


def test_unavailable_executable_observes_no_exit(tmp_path, provider):
    result = ProcessWorld(provider, authorize=lambda request: True).run_process(
        **arguments(tmp_path, executable=str(tmp_path / "absent.exe")))
    assert result["state"] == "launch_failed" and result["exit_code"] is None
    assert not result["direct_child_exited"] and result["descendants_quiescent"] is None


def test_timeout_drains_partial_output_and_observes_child_exit(tmp_path, provider):
    code = "import os, time; os.write(1,b'partial'); time.sleep(60)"
    result = ProcessWorld(provider, authorize=lambda request: True).run_process(
        **arguments(tmp_path, code, timeout_seconds=0.5))
    assert result["deadline_exceeded"] and result["cancellation_requested"]
    assert result["state"] == "exited" and result["exit_code"] != 0
    assert result["direct_child_exited"] and result["descendants_quiescent"]
    assert decoded(result) == b"partial" and result["stdout"]["eof"]


def test_timeout_interrupts_blocked_stdin_without_claiming_full_write(tmp_path, provider):
    result = ProcessWorld(provider, authorize=lambda request: True).run_process(
        **arguments(tmp_path, "import time; time.sleep(60)", timeout_seconds=0.3,
                    stdin="z" * 1048576, max_input_bytes=1048576))
    assert result["state"] == "exited" and result["deadline_exceeded"]
    assert not result["input_complete"] and result["input_bytes_written"] < 1048576


DESCENDANT_CODE = """import pathlib, subprocess, sys, time
child = subprocess.Popen([sys.executable, '-I', '-c', 'import time; time.sleep(60)'])
pathlib.Path('descendant.pid').write_text(str(child.pid))
while not pathlib.Path('release-parent').exists():
    time.sleep(.01)
"""


@pytest.mark.parametrize("finish", ["cancel", "parent_exit", "provider_close"])
def test_descendants_are_really_quiescent(tmp_path, provider, finish):
    world = ProcessWorld(provider, authorize=lambda request: True)
    witness = None
    with ThreadPoolExecutor(max_workers=1) as executor:
        pending = executor.submit(world.run_process, **arguments(tmp_path, DESCENDANT_CODE))
        try:
            pid_file = tmp_path / "descendant.pid"
            wait_until(lambda: pid_file.exists() and bool(pid_file.read_text()))
            witness = NativeProcess(int(pid_file.read_text()))
            assert not witness.exited(0)
            if finish == "cancel":
                requested = world.cancel_process("verification")
                assert requested["cancellation_requested"]
            elif finish == "parent_exit":
                (tmp_path / "release-parent").touch()
            else:
                provider.close()
            result = pending.result(timeout=5)
            assert witness.exited(), "descendant still executing after returned cleanup"
            if finish != "provider_close":
                assert result["state"] == "exited"
                assert result["direct_child_exited"] and result["descendants_quiescent"]
                assert result["exit_code"] == (0 if finish == "parent_exit" else 1)
                assert result["cancellation_requested"] == (finish == "cancel")
        finally:
            (tmp_path / "release-parent").touch()
            provider.close()
            if witness:
                witness.close()


def test_owner_crash_closes_job_and_kills_child_and_descendant(tmp_path):
    owner_code = """import pathlib, sys, time
from plaino.process_tools import LocalProcessProvider, ProcessRequest
provider = LocalProcessProvider()
request = ProcessRequest(sys.executable, ['-I','-c', sys.argv[2]], sys.argv[1], 'replace', {}, 60, '', 0, 0, 0)
provider.launch('owner-crash', request)
pathlib.Path(sys.argv[1], 'owner-ready').touch()
time.sleep(60)
"""
    descendant_code = DESCENDANT_CODE.replace(
        "child = subprocess.Popen", "pathlib.Path('child.pid').write_text(str(__import__('os').getpid()))\nchild = subprocess.Popen")
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"))
    owner = subprocess.Popen([sys.executable, "-B", "-c", owner_code, str(tmp_path), descendant_code],
                             cwd=tmp_path, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             creationflags=subprocess.CREATE_NO_WINDOW)
    witnesses = []
    try:
        wait_until(lambda: (tmp_path / "owner-ready").exists() and (tmp_path / "descendant.pid").exists()
                   and bool((tmp_path / "descendant.pid").read_text()))
        witnesses = [NativeProcess(int((tmp_path / name).read_text())) for name in ("child.pid", "descendant.pid")]
        assert all(not witness.exited(0) for witness in witnesses)
        owner.kill()
        assert owner.wait(timeout=5) != 0
        assert all(witness.exited() for witness in witnesses)
    finally:
        owner.kill()
        owner.communicate(timeout=5)
        for witness in witnesses:
            witness.close()


def test_owner_crash_between_creation_and_resume_kills_suspended_child(tmp_path):
    owner_code = """import pathlib, sys, time
import plaino.process_tools as tools

def pause_before_resume(process, *args):
    pathlib.Path(sys.argv[1], 'suspended.pid').write_text(str(process.pid))
    time.sleep(60)
    raise AssertionError('startup barrier should be interrupted by owner death')

tools._LocalHandle = pause_before_resume
request = tools.ProcessRequest(sys.executable, ['-I', '-c', "print('must stay suspended')"],
                               sys.argv[1], 'replace', {}, .5, '', 0, 64, 64)
tools.LocalProcessProvider().launch('startup-crash', request)
"""
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"))
    owner = subprocess.Popen([sys.executable, "-B", "-c", owner_code, str(tmp_path)],
                             cwd=tmp_path, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             creationflags=subprocess.CREATE_NO_WINDOW)
    witness = None
    try:
        pid_file = tmp_path / "suspended.pid"
        wait_until(lambda: pid_file.exists() and bool(pid_file.read_text()))
        witness = NativeProcess(int(pid_file.read_text()))
        assert not witness.exited(0)
        owner.kill()
        assert owner.wait(timeout=5) != 0
        assert witness.exited(2000), "suspended child escaped ownership before resume"
        assert owner.communicate(timeout=5) == (b"", b"")
    finally:
        owner.kill()
        if witness:
            if not witness.exited(0):
                witness.terminate()
                assert witness.exited()
            witness.close()
        owner.communicate(timeout=5)


class FixtureProvider:
    """Protocol evidence only, with opaque identity intentionally unlike a PID."""

    def __init__(self):
        self.handle = object()
        self.launches = []
        self.reads = []
        self.cancels = []
        self.observation = ProcessObservation(0, True, CapturedOutput(b"ok", 2, True),
                                               CapturedOutput(b"", 0, True), 0, True)
        self.error = None

    def launch(self, operation_id, request):
        self.launches.append((operation_id, request))
        if self.error:
            raise self.error
        return self.handle

    def readback(self, handle):
        assert handle is self.handle
        self.reads.append(handle)
        return self.observation

    def cancel(self, handle):
        assert handle is self.handle
        self.cancels.append(handle)

    def close(self):
        pass


@pytest.mark.parametrize("change", [
    {"executable": "python"}, {"executable": "C:/script.cmd"}, {"cwd": "."},
    {"executable": "C:/script.CMD. "},
    {"executable": "C:/bad\0.exe"}, {"argv": "text"}, {"argv": ["bad\0"]},
    {"argv": ["bad\ud800"]}, {"argv": [1]}, {"argv": ["x"] * 1025},
    {"argv": ["x" * 65536]}, {"environment": {"A=B": "x"}},
    {"environment": {"A": "x", "a": "y"}}, {"environment": {"A": "bad\0"}},
    {"environment": {"A": 1}}, {"environment": []}, {"environment_policy": "implicit"},
    {"environment_policy": []}, {"timeout_seconds": 0}, {"timeout_seconds": float("nan")},
    {"timeout_seconds": 10 ** 400},
    {"timeout_seconds": float("inf")}, {"timeout_seconds": True}, {"timeout_seconds": 3601},
    {"stdin": "é", "max_input_bytes": 1}, {"stdin": "\ud800"},
    {"max_stdout_bytes": -1}, {"max_stderr_bytes": True}, {"max_input_bytes": 1048577},
    {"operation_id": ""}, {"operation_id": "x" * 129},
])
def test_all_invalid_inputs_are_rejected_before_authority_or_launch(tmp_path, change):
    provider = FixtureProvider()
    authorization = []
    world = ProcessWorld(provider, authorize=lambda request: authorization.append(request) or True)
    result = world.run_process(**arguments(tmp_path, **change))
    assert result["error"]["code"] == "invalid_arguments"
    assert provider.launches == [] and authorization == []


def test_import_registration_preview_invalid_dispatch_and_denial_launch_zero_children(tmp_path, monkeypatch):
    import plaino.process_tools as tools

    calls = []

    def forbidden(*args, **kwargs):
        calls.append(args)
        raise AssertionError("no child may launch")

    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setattr(tools, "_JobProcess", forbidden)
    importlib.import_module("plaino.process_tools")
    with LocalProcessProvider() as provider:
        registry = ToolRegistry()
        register_process_tools(registry, provider=provider, authorize=lambda request: False)
        specifications = registry.specifications()
        values = arguments(tmp_path)
        ProcessRequest(**{key: value for key, value in values.items() if key != "operation_id"})
        assert len(specifications) == 3
        assert dispatch(registry, "run_process", "invalid", **dict(values, timeout_seconds=-1))["error"]["code"] == "invalid_arguments"
        assert dispatch(registry, "run_process", "extra", **dict(values, shell=True))["error"]["code"] == "invalid_arguments"
        assert dispatch(registry, "run_process", "denied", **values)["state"] == "denied"
    assert calls == []


def test_native_preflight_rejects_missing_cwd_and_oversized_windows_command_before_launch(tmp_path, provider, monkeypatch):
    import plaino.process_tools as tools

    calls = []

    def forbidden(*args, **kwargs):
        calls.append(args)
        pytest.fail("invalid native request reached Popen")

    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setattr(tools, "_JobProcess", forbidden)
    world = ProcessWorld(provider, authorize=lambda request: True)
    assert world.run_process(**arguments(tmp_path, cwd=str(tmp_path / "missing")))["state"] == "launch_failed"
    assert world.run_process(**arguments(tmp_path, argv=["x" * 33000], operation_id="long"))["state"] == "launch_failed"
    assert calls == []


def test_unavailable_atomic_job_assignment_fails_without_creating_or_retrying_child(tmp_path, provider, monkeypatch):
    import ctypes
    import plaino.process_tools as tools

    initialize = tools._WindowsJob.__init__
    job_updates = []
    creations = []

    def unavailable_job_list(job):
        initialize(job)
        update = job.kernel.UpdateProcThreadAttribute

        def reject_job_list(attributes, flags, attribute, *args):
            if attribute == 0x2000D:
                job_updates.append(attribute)
                ctypes.set_last_error(50)  # ERROR_NOT_SUPPORTED
                return False
            return update(attributes, flags, attribute, *args)

        def forbidden_creation(*args):
            creations.append(args)
            raise AssertionError("unsupported ownership must fail before child creation")

        job.kernel.UpdateProcThreadAttribute = reject_job_list
        job.kernel.CreateProcessW = forbidden_creation

    monkeypatch.setattr(tools._WindowsJob, "__init__", unavailable_job_list)
    result = ProcessWorld(provider, authorize=lambda request: True).run_process(**arguments(tmp_path))
    assert result["state"] == "launch_failed" and result["exit_code"] is None
    assert job_updates == [0x2000D] and creations == []


def test_resume_failure_retains_owned_child_for_readback_without_execution(tmp_path, provider, monkeypatch):
    import plaino.process_tools as tools

    def failed_resume(job, process):
        raise OSError("injected resume failure")

    monkeypatch.setattr(tools._WindowsJob, "resume", failed_resume)
    world = ProcessWorld(provider, authorize=lambda request: True)
    result = world.run_process(**arguments(tmp_path, "import pathlib; pathlib.Path('effect').touch()"))
    assert result["state"] == "unknown" and result["error"] == "acceptance_unknown"
    observations = []

    def settled():
        observations.append(world.read_process("verification"))
        return observations[-1]["state"] == "exited"

    wait_until(settled)
    assert observations[-1]["exit_code"] != 0 and observations[-1]["descendants_quiescent"]
    assert not (tmp_path / "effect").exists()


@pytest.mark.parametrize("failure_type", [KeyboardInterrupt, SystemExit, OSError])
@pytest.mark.parametrize("boundary", ["process_construction", "handle_construction", "handle_registration"])
def test_startup_failure_before_registration_releases_child_and_resources(
        tmp_path, monkeypatch, failure_type, boundary):
    import plaino.process_tools as tools

    captured = {}
    failure = failure_type("injected startup interruption")

    def interrupt(process, job, *args):
        captured.update(process=process, job=job, witness=NativeProcess(process.pid))
        assert not captured["witness"].exited(0)
        raise failure

    class InterruptedRegistration(set):
        def add(self, handle):
            interrupt(handle.process, handle.job)

    provider = LocalProcessProvider()
    if boundary == "process_construction":
        execute_child = tools._JobProcess._execute_child

        def interrupted_creation(process, *args):
            execute_child(process, *args)
            interrupt(process, process._job)

        monkeypatch.setattr(tools._JobProcess, "_execute_child", interrupted_creation)
    elif boundary == "handle_construction":
        monkeypatch.setattr(tools, "_LocalHandle", interrupt)
    else:
        provider._handles = InterruptedRegistration()
    world = ProcessWorld(provider, authorize=lambda request: True)
    values = arguments(tmp_path, "import pathlib, time; pathlib.Path('effect').touch(); time.sleep(60)",
                       timeout_seconds=.05)
    try:
        with provider:
            if failure_type is OSError:
                result = world.run_process(**values)
                assert result["state"] == "unknown" and result["error"] == "acceptance_unknown"
            else:
                with pytest.raises(failure_type) as caught:
                    world.run_process(**values)
                assert caught.value is failure
        # The host is still alive. Provider closure or elapsed time alone is
        # not the oracle: this independent handle must observe actual exit.
        assert captured["witness"].exited(500), "interrupted startup left a suspended child alive"
        assert provider._closed and not provider._handles
        assert captured["job"].handle is None
        process = captured["process"]
        assert all(pipe.closed for pipe in (process.stdin, process.stdout, process.stderr))
        assert process._handle.closed
        assert not (tmp_path / "effect").exists()
        assert world.read_process("verification")["state"] == "unknown"
        assert world.run_process(**values)["error"]["code"] == "duplicate_operation"
    finally:
        # Clean up even when running this regression against a leaking variant.
        if captured:
            witness = captured["witness"]
            if not witness.exited(0):
                witness.terminate()
                assert witness.exited()
            captured["job"].close()
            process = captured["process"]
            process.wait(timeout=5)
            for pipe in (process.stdin, process.stdout, process.stderr):
                pipe.close()
            process._handle.Close()
            witness.close()
        provider.close()


@pytest.mark.parametrize("failure_type", [KeyboardInterrupt, SystemExit])
def test_interrupted_resume_retains_provider_ownership_until_close(tmp_path, monkeypatch, failure_type):
    import plaino.process_tools as tools

    captured = {}
    failure = failure_type("injected resume interruption")

    def interrupt(job, process):
        captured.update(job=job, process=process, witness=NativeProcess(process.pid))
        raise failure

    monkeypatch.setattr(tools._WindowsJob, "resume", interrupt)
    provider = LocalProcessProvider()
    world = ProcessWorld(provider, authorize=lambda request: True)
    try:
        with provider:
            with pytest.raises(failure_type) as caught:
                world.run_process(**arguments(tmp_path, "import time; time.sleep(60)", timeout_seconds=.05))
            assert caught.value is failure
            assert captured["witness"].exited(500), "interruption must request termination before propagating"
            handle, = provider._handles
            wait_until(lambda: provider.readback(handle).stdout.eof and provider.readback(handle).stderr.eof)
            observation = provider.readback(handle)
            assert observation.exit_code != 0 and observation.descendants_quiescent
        assert handle.released and captured["job"].handle is None
        assert captured["process"]._handle.closed
        assert not any(thread.is_alive() for thread in (
            handle.stdout.thread, handle.stderr.thread, handle.writer, handle.monitor))
    finally:
        provider.close()
        if captured:
            witness = captured["witness"]
            if not witness.exited(0):
                witness.terminate()
                assert witness.exited()
            witness.close()


def test_request_is_detached_before_authorization(tmp_path):
    provider = FixtureProvider()
    values = arguments(tmp_path)

    def authorize(request):
        values["argv"].append("mutated")
        values["environment"]["UNSELECTED"] = "mutated"
        with pytest.raises(TypeError):
            request.environment["UNSELECTED"] = "mutated"
        return True

    result = ProcessWorld(provider, authorize=authorize).run_process(**values)
    assert result["state"] == "exited"
    captured = provider.launches[0][1]
    assert captured.argv == ("-I", "-c", "print('verified')") and dict(captured.environment) == {}


def test_ambiguous_acceptance_keeps_native_handle_and_never_retries(tmp_path):
    provider = FixtureProvider()
    provider.error = AmbiguousLaunch(provider.handle)
    world = ProcessWorld(provider, authorize=lambda request: True)
    values = arguments(tmp_path)
    result = world.run_process(**values)
    assert result["state"] == "unknown" and result["error"] == "acceptance_unknown"
    assert result["exit_code"] is None and provider.reads == []
    assert world.run_process(**values)["error"]["code"] == "duplicate_operation"
    assert len(provider.launches) == 1
    result = world.read_process("verification")
    assert provider.reads == [provider.handle] and len(provider.launches) == 1
    assert result["state"] == "exited" and decoded(result) == b"ok"


@pytest.mark.parametrize("failure", [AmbiguousLaunch(), ConnectionError("private-launch-canary")])
def test_ambiguous_launch_without_handle_never_invents_completion_or_retries(tmp_path, failure):
    provider = FixtureProvider()
    provider.error = failure
    world = ProcessWorld(provider, authorize=lambda request: True)
    values = arguments(tmp_path)
    result = world.run_process(**values)
    assert result["state"] == "unknown" and result["exit_code"] is None
    assert "canary" not in json.dumps(result)
    assert world.read_process("verification")["state"] == "unknown"
    assert world.cancel_process("verification")["state"] == "unknown"
    assert world.run_process(**values)["error"]["code"] == "duplicate_operation"
    assert len(provider.launches) == 1 and provider.reads == [] and provider.cancels == []


def test_process_turn_observer_distinguishes_lookup_refusal_and_unsettled_cancel(tmp_path):
    provider = FixtureProvider()
    provider.error = AmbiguousLaunch(provider.handle)
    provider.observation = ProcessObservation()
    observations = ToolObservations()
    registry = ToolRegistry(observe=process_turn_observer(observations))
    register_process_tools(registry, provider=provider, authorize=lambda request: not request.environment)
    registry.register("other", "Unrelated", {"type": "object"}, lambda: {"state": "unknown"})
    assert len(registry.specifications()) == 4 and observations.events() == []
    assert not provider.launches
    assert dispatch(registry, "other", "other") == {"state": "unknown"}
    denied = arguments(tmp_path, operation_id="denied", environment={"EXTRA": "yes"})
    assert dispatch(registry, "run_process", "denied", **denied)["state"] == "denied"
    assert dispatch(registry, "run_process", "bad", **arguments(tmp_path, timeout_seconds=0))["error"]["code"] == "invalid_arguments"
    assert dispatch(registry, "run_process", "run", **arguments(tmp_path))["state"] == "unknown"
    assert dispatch(registry, "read_process", "read", operation_id="verification")["state"] == "unknown"
    cancelled = dispatch(registry, "cancel_process", "cancel", operation_id="verification")
    assert cancelled["cancellation_requested"] and cancelled["state"] == "unknown"
    assert len(provider.launches) == 1 and provider.cancels == [provider.handle]
    events = observations.events()
    assert [event["phase"] for event in events[::2]] == ["attempted"] * 6
    assert [event["phase"] for event in events[1::2]] == [
        "completed", "completed", "completed", "failed", "completed", "failed"]


def test_process_world_definition_preserves_owner_schema_and_nonzero_exit(tmp_path):
    provider = FixtureProvider()
    provider.observation = replace(provider.observation, exit_code=7)
    authorized = []
    world = ProcessWorld(provider, authorize=lambda request: authorized.append(request) is None)
    definition = process_world_tool(world, binding="local-policy-v3")
    registry = ToolRegistry()
    register_process_tools(registry, provider=provider, authorize=lambda request: False)
    assert registry.specifications()[0] == dict(
        type="function", name=definition.name, description=definition.description,
        parameters=definition.parameters, strict=False)
    assert (definition.name, definition.effect, definition.binding) == ("run_process", "external", "local-policy-v3")
    values = arguments(tmp_path, operation_id="verify-7")
    definition.preflight(**values)
    for change in ({"operation_id": "z" * 129}, {"stdin": "over budget"}):
        with pytest.raises(WorldPreconditionError, match="invalid_arguments"):
            definition.preflight(**{**values, **change})
    assert not authorized and not provider.launches
    native = definition.execute(**values)
    assert native == world.read_process("verify-7") and (native["state"], native["exit_code"]) == ("exited", 7)
    expected = ProcessRequest(**{key: value for key, value in values.items() if key != "operation_id"})
    assert authorized == [expected] and provider.launches == [("verify-7", expected)]
    call = {"call_id": "check-1", "name": "run_process", "arguments": json.dumps(values)}
    result = {"type": "function_call_output", "call_id": "check-1", "output": json.dumps(native)}
    assert definition.settled(call, result) is True
    for change in ({"output": "{"}, {"call_id": "other"},
                   {"output": json.dumps(dict(native, operation_id="other"))},
                   {"output": json.dumps(dict(native, descendants_quiescent=False))}):
        assert definition.settled(call, {**result, **change}) is False


def test_process_turn_observer_fences_running_malformed_and_mismatched_results(tmp_path):
    registry_events = []
    registry = ToolRegistry(observe=registry_events.append)
    register_process_tools(registry, provider=FixtureProvider(), authorize=lambda request: True)
    native = dispatch(registry, "run_process", "verify", **arguments(tmp_path))
    completed = registry_events[-1]
    for output in ("{", "null", "{}", json.dumps(dict(native, operation_id="other")),
                   json.dumps(dict(native, state="running", cancellation_requested=True)),
                   json.dumps(dict(native, exit_code=False)), json.dumps(dict(native, descendants_quiescent=False)),
                   json.dumps(dict(native, stdout=dict(native["stdout"], eof=False, complete=False)))):
        source = deepcopy(completed)
        source["result"]["output"] = output
        original = deepcopy(source)
        forwarded = []
        process_turn_observer(forwarded.append)(source)
        terminal, = forwarded
        assert source == original
        assert terminal == {**original, "phase": "failed", "registry_observation": original}
        source["result"]["output"] = "changed"
        assert terminal["registry_observation"] == original


def test_unobserved_completion_and_descendants_remain_unknown_after_cancel(tmp_path):
    provider = FixtureProvider()
    provider.error = AmbiguousLaunch(provider.handle)
    provider.observation = ProcessObservation(exit_code=0)
    world = ProcessWorld(provider, authorize=lambda request: True)
    world.run_process(**arguments(tmp_path))
    result = world.cancel_process("verification")
    assert result["cancellation_requested"] and result["state"] == "unknown"
    result = world.read_process("verification")
    assert result["direct_child_exited"] and result["descendants_quiescent"] is None
    assert result["state"] != "exited" and result["stdout"]["complete"] is False
    assert len(provider.launches) == 1 and provider.cancels == [provider.handle]


def test_lost_readback_retains_last_facts_and_can_be_reconciled_without_launch(tmp_path):
    class LostReadback(FixtureProvider):
        def readback(self, handle):
            if not self.reads:
                self.reads.append(handle)
                raise ConnectionError("private-provider-diagnostic-canary")
            return super().readback(handle)

    provider = LostReadback()
    world = ProcessWorld(provider, authorize=lambda request: True)
    result = world.run_process(**arguments(tmp_path))
    assert result["state"] == "unknown" and result["error"] == "readback_unknown"
    assert "canary" not in json.dumps(result)
    assert len(provider.launches) == 1
    assert world.read_process("verification")["state"] == "exited"
    assert len(provider.launches) == 1


def test_cancel_during_host_authorization_prevents_launch(tmp_path):
    provider = FixtureProvider()
    entered = threading.Event()
    release = threading.Event()

    def authorize(request):
        entered.set()
        assert release.wait(5)
        return True

    world = ProcessWorld(provider, authorize=authorize)
    with ThreadPoolExecutor(max_workers=1) as executor:
        pending = executor.submit(world.run_process, **arguments(tmp_path))
        try:
            assert entered.wait(5)
            assert world.cancel_process("verification")["cancellation_requested"]
        finally:
            release.set()
        result = pending.result(timeout=5)
    assert result["state"] == "cancelled_before_launch" and result["exit_code"] is None
    assert provider.launches == []


def test_concurrent_duplicate_operation_runs_one_real_effect(tmp_path, provider):
    entered = threading.Event()
    release = threading.Event()

    def authorize(request):
        entered.set()
        assert release.wait(5)
        return True

    world = ProcessWorld(provider, authorize=authorize)
    values = arguments(tmp_path, "from pathlib import Path; p=Path('effect.txt'); p.write_text(p.read_text()+'x' if p.exists() else 'x')")
    with ThreadPoolExecutor(max_workers=1) as executor:
        pending = executor.submit(world.run_process, **values)
        try:
            assert entered.wait(5)
            assert world.run_process(**values)["error"]["code"] == "duplicate_operation"
        finally:
            release.set()
        assert pending.result(timeout=5)["exit_code"] == 0
    assert (tmp_path / "effect.txt").read_text() == "x"


@pytest.mark.parametrize("cancel_raises", [False, True])
def test_unconfirmed_termination_does_not_report_stopped(tmp_path, cancel_raises):
    failure = ConnectionError("unpublished diagnostic")
    class Unobserved(FixtureProvider):
        def cancel(self, handle):
            super().cancel(handle)
            if cancel_raises:
                raise failure

    provider = Unobserved()
    provider.observation = ProcessObservation()
    world = ProcessWorld(provider, authorize=lambda request: True)
    if cancel_raises:
        with pytest.raises(ConnectionError) as caught:
            world.run_process(**arguments(tmp_path, timeout_seconds=.01))
        assert caught.value is failure
        result = world._result("verification", world._find("verification"))
    else:
        result = world.run_process(**arguments(tmp_path, timeout_seconds=.01))
    assert result["cancellation_requested"] and result["deadline_exceeded"]
    assert result["state"] == "unknown" and result["exit_code"] is None
    assert result["descendants_quiescent"] is None and not result["direct_child_exited"]
    assert result["error"] == ("cancellation_unknown" if cancel_raises else "completion_unknown")
    assert len(provider.launches) == 1 and provider.cancels == [provider.handle]


@pytest.mark.parametrize("ambiguous_launch", [False, True])
def test_late_cancel_reconciles_completion_without_calling_rejecting_provider(tmp_path, ambiguous_launch):
    class RejectLateCancel(FixtureProvider):
        def cancel(self, handle):
            super().cancel(handle)
            raise RuntimeError("already completed")

    provider = RejectLateCancel()
    if ambiguous_launch:
        provider.error = AmbiguousLaunch(provider.handle)
    world = ProcessWorld(provider, authorize=lambda request: True)
    initial = world.run_process(**arguments(tmp_path))
    assert initial["state"] == ("unknown" if ambiguous_launch else "exited")
    result = world.cancel_process("verification")
    assert result["state"] == "exited" and result["error"] is None
    assert result["exit_code"] == 0 and result["descendants_quiescent"] is True
    assert result["stdout"]["complete"] and decoded(result) == b"ok"
    assert result["cancellation_requested"]
    assert provider.cancels == [] and len(provider.launches) == 1


def test_regressed_provider_readback_retains_known_exit_facts(tmp_path):
    provider = FixtureProvider()
    world = ProcessWorld(provider, authorize=lambda request: True)
    assert world.run_process(**arguments(tmp_path))["exit_code"] == 0
    provider.observation = ProcessObservation()
    result = world.read_process("verification")
    assert result["state"] == "unknown" and result["error"] == "readback_unknown"
    assert result["exit_code"] == 0 and result["descendants_quiescent"] is True
    assert decoded(result) == b"ok" and len(provider.launches) == 1


def test_local_provider_enforces_deadline_without_world_readback(tmp_path, provider):
    code = "import os, pathlib, time; pathlib.Path('direct.pid').write_text(str(os.getpid())); time.sleep(60)"
    values = arguments(tmp_path, code, timeout_seconds=1)
    request = ProcessRequest(**{key: value for key, value in values.items() if key != "operation_id"})
    handle = provider.launch("direct", request)
    witness = None
    try:
        pid_file = tmp_path / "direct.pid"
        wait_until(lambda: pid_file.exists() and bool(pid_file.read_text()))
        witness = NativeProcess(int(pid_file.read_text()))
        assert witness.exited(), "provider failed to enforce its own execution deadline"
        observation = provider.readback(handle)
        assert observation.exit_code != 0 and observation.deadline_exceeded
    finally:
        if witness:
            witness.close()


def test_explicit_shell_interpreter_is_a_deliberate_provider_request(tmp_path, provider):
    interpreter = str(Path(os.environ["SystemRoot"]) / "System32" / "cmd.exe")
    result = ProcessWorld(provider, authorize=lambda request: request.executable == interpreter).run_process(
        **arguments(tmp_path, executable=interpreter, argv=["/d", "/c", "echo interpreter-selected"]))
    assert result["state"] == "exited" and result["exit_code"] == 0
    assert decoded(result) == b"interpreter-selected\r\n"


def test_fresh_process_import_does_not_launch_or_import_dispatcher(tmp_path):
    probe = """import subprocess, sys
def forbidden(*args, **kwargs):
    raise AssertionError('import attempted child execution')
subprocess.Popen.__init__ = forbidden
import plaino.process_tools
assert 'plaino.tools' not in sys.modules
"""
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"))
    completed = subprocess.run([sys.executable, "-B", "-c", probe], cwd=tmp_path, env=env,
                               capture_output=True, text=True, timeout=10,
                               creationflags=subprocess.CREATE_NO_WINDOW)
    assert completed.returncode == 0, completed.stderr


def deferred_authorities(entries):
    async def coroutine(*args, **kwargs):
        entries.append("coroutine-body")
        return True

    def generator(*args, **kwargs):
        entries.append("generator-body")
        yield True

    async def async_generator(*args, **kwargs):
        entries.append("async-generator-body")
        yield True

    return dict(coroutine=coroutine, generator=generator, async_generator=async_generator)


@pytest.mark.parametrize("kind", ["generator", "coroutine", "async_generator"])
@pytest.mark.parametrize("form", ["direct", "inherited", "bound", "outer", "nested", "transparent_outer"])
def test_synchronous_partial_override_constructor_preserves_callback(kind, form):
    entries = []
    wrapped = deferred_authorities(entries)[kind]

    class SynchronousPartial(partial):
        def __call__(self, request):
            entries.append(request)
            return True

    class Inherited(SynchronousPartial):
        pass

    class Transparent(partial):
        pass

    state = {"private-callback-state-canary": []}
    policy = (Inherited if form == "inherited" else SynchronousPartial)(wrapped, state, key=state)
    # CPython otherwise flattens partial subclasses, discarding their override.
    policy.host_state = state
    callback = policy
    if form == "bound":
        callback = policy.__call__
    elif form == "outer":
        callback = partial(policy)
    elif form == "nested":
        callback = partial(partial(policy))
    elif form == "transparent_outer":
        callback = Transparent(policy)
    if form in {"outer", "nested", "transparent_outer"}:
        retained = callback
        while retained is not policy:
            assert isinstance(retained, partial)
            retained = retained.func
    before = (policy.func, policy.args, dict(policy.keywords), dict(policy.__dict__))
    provider = FixtureProvider()
    ProcessWorld(provider, authorize=callback)
    assert entries == []
    assert (policy.func, policy.args, policy.keywords, policy.__dict__) == before
    assert policy.func is wrapped and policy.args[0] is state and policy.keywords["key"] is state
    assert state == {"private-callback-state-canary": []}
    assert provider.launches == provider.reads == provider.cancels == []


def test_synchronous_partial_override_authorizes_real_verification(tmp_path, provider, monkeypatch):
    import plaino.process_tools as tools

    entries, bodies = [], []

    def wrapped(*args, **kwargs):
        bodies.append("private-wrapped-body-canary")
        yield True

    class SynchronousPartial(partial):
        def __call__(self, request):
            entries.append(request)
            return True

    policy = SynchronousPartial(wrapped, "private-stored-argument-canary", key="private-keyword-canary")
    values = arguments(tmp_path, "print(6 * 7)")
    expected = ProcessRequest(sys.executable, ("-I", "-c", "print(6 * 7)"), str(tmp_path),
                              "replace", {}, 5, "", 0, 4096, 4096)
    with pytest.raises(FrozenInstanceError):
        expected.stdin = "changed"
    with pytest.raises(TypeError):
        expected.environment["changed"] = "value"
    assert policy(expected) is True  # Independent normal Python invocation.
    assert entries == [expected] and bodies == []
    entries.clear()

    def forbidden(*args, **kwargs):
        pytest.fail("construction or registration launched a child")

    with monkeypatch.context() as construction:
        construction.setattr(tools, "_JobProcess", forbidden)
        world = ProcessWorld(provider, authorize=policy)
        registry = ToolRegistry()
        register_process_tools(registry, provider=provider, authorize=policy)
        assert len(registry.specifications()) == 3
        assert entries == bodies == [] and not provider._handles
    result = world.run_process(**values)
    assert entries == [expected] and bodies == []
    assert result["state"] == "exited" and result["exit_code"] == 0
    assert result["direct_child_exited"] and result["descendants_quiescent"] is True
    assert decoded(result) == b"42\r\n" and decoded(result, "stderr") == b""
    assert result["stdout"]["complete"] and result["stderr"]["complete"]
    assert world.run_process(**values)["error"]["code"] == "duplicate_operation"
    assert entries == [expected] and world.read_process("verification") == result


@pytest.mark.parametrize("kind", ["coroutine", "generator", "async_generator"])
@pytest.mark.parametrize("form", ["function", "method", "instance", "partial_function",
                                 "nested_function", "transparent_function", "partial_instance",
                                 "nested_instance", "transparent_instance", "override", "outer_override"])
def test_recognizably_deferred_authority_is_rejected_without_execution(kind, form, capsys):
    entries = []
    deferred = deferred_authorities(entries)[kind]

    class Deferred:
        __call__ = deferred

        def __repr__(self):
            return "private-callback-repr-canary"

    class Transparent(partial):
        pass

    class DeferredPartial(partial):
        __call__ = deferred

    def synchronous(*args, **kwargs):
        entries.append("private-synchronous-body-canary")
        return True

    instance = Deferred()
    override = DeferredPartial(synchronous)
    override.host_state = entries  # Keep the overridden instance in outer partials.
    callbacks = dict(function=deferred, method=instance.__call__, instance=instance,
                     partial_function=partial(deferred), nested_function=partial(partial(deferred)),
                     transparent_function=Transparent(deferred), partial_instance=partial(instance),
                     nested_instance=partial(partial(instance)), transparent_instance=Transparent(instance),
                     override=override, outer_override=partial(override))
    callback = callbacks[form]
    provider = FixtureProvider()
    for construct in (lambda: ProcessWorld(provider, authorize=callback),
                      lambda: register_process_tools(ToolRegistry(), provider=provider, authorize=callback)):
        with pytest.raises(TypeError) as caught:
            construct()
        message = "authorize must be a synchronous host callable"
        assert str(caught.value) == message and repr(caught.value) == f"TypeError({message!r})"
        assert f"{caught.value}" == message
    assert entries == [] and provider.launches == provider.reads == provider.cancels == []
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("kind", ["coroutine", "generator", "async_generator"])
@pytest.mark.parametrize("form", ["direct", "partial", "slot", "partial_slot"])
def test_deferred_callable_descriptor_is_rejected_before_admission(kind, form, capsys):
    entries = []

    class DeferredDescriptor:
        __call__ = deferred_authorities(entries)[kind]

        def __get__(self, instance, owner=None):
            entries.append("private-descriptor-binding-canary")
            return self

        def __repr__(self):
            return "private-descriptor-repr-canary"

    descriptor = DeferredDescriptor()
    # inspect labels user-defined descriptors as routines too; their call body
    # still determines whether Python invocation returns deferred work.
    assert inspect.ismethoddescriptor(descriptor) and inspect.isroutine(descriptor)
    class HostPolicy:
        __call__ = descriptor

    policy = HostPolicy() if form in {"slot", "partial_slot"} else descriptor
    if form in {"partial", "partial_slot"}:
        policy = partial(policy)
    provider = FixtureProvider()
    registry = ToolRegistry()
    for construct in (lambda: ProcessWorld(provider, authorize=policy),
                      lambda: register_process_tools(registry, provider=provider, authorize=policy)):
        with pytest.raises(TypeError) as caught:
            construct()
        message = "authorize must be a synchronous host callable"
        assert str(caught.value) == message and repr(caught.value) == f"TypeError({message!r})"
        assert f"{caught.value}" == message
    assert entries == [] and registry.specifications() == []
    assert provider.launches == provider.reads == provider.cancels == []
    assert capsys.readouterr() == ("", "")


def test_synchronous_callable_descriptor_remains_usable(tmp_path):
    entries = []

    class SynchronousDescriptor:
        def __call__(self, request):
            entries.append(request)
            return True

        def __get__(self, instance, owner=None):
            pytest.fail("classification must not bind the policy descriptor")

    policy = SynchronousDescriptor()
    expected = ProcessRequest(sys.executable, ("-I", "-c", "print('verified')"), str(tmp_path),
                              "replace", {}, 5, "", 0, 4096, 4096)
    assert policy(expected) is True and entries == [expected]
    entries.clear()
    provider = FixtureProvider()
    world = ProcessWorld(provider, authorize=partial(policy))
    register_process_tools(ToolRegistry(), provider=provider, authorize=policy)
    assert entries == [] and provider.launches == provider.reads == provider.cancels == []
    assert world.run_process(**arguments(tmp_path))["state"] == "exited"
    assert entries == [expected] and provider.launches == [("verification", expected)]


@pytest.mark.parametrize("owner", [partial, object], ids=["partial", "instance"])
def test_call_descriptor_is_not_bound_before_explicit_verification(
        tmp_path, provider, monkeypatch, owner):
    import plaino.process_tools as tools

    entries = []

    def stored_generator(*args, **kwargs):
        entries.append("stored generator entered")
        yield True

    class HostCall:
        def __get__(self, instance, owner=None):
            entries.append(("descriptor bound", instance is None))
            return self

        def __call__(self, request):
            entries.append(request)
            return True

    class HostPolicy(owner):
        __call__ = HostCall()

    policy = HostPolicy(stored_generator) if owner is partial else HostPolicy()
    expected = ProcessRequest(sys.executable, ("-I", "-c", "print(6 * 7)"), str(tmp_path),
                              "replace", {}, 5, "", 0, 4096, 4096)
    # Independent normal invocation, matching the retained reviewer regression.
    assert policy(expected) is True
    assert entries == [("descriptor bound", False), expected]
    entries.clear()

    def forbidden(*args, **kwargs):
        pytest.fail("construction or registration launched a child")

    with monkeypatch.context() as construction:
        construction.setattr(tools, "_JobProcess", forbidden)
        world = ProcessWorld(provider, authorize=policy)
        assert entries == [], "construction must not bind the effective call descriptor"
        registry = ToolRegistry()
        register_process_tools(registry, provider=provider, authorize=policy)
        assert entries == [] and len(registry.specifications()) == 3
        assert not provider._handles

    result = world.run_process(**arguments(tmp_path, "print(6 * 7)"))
    assert entries == [("descriptor bound", False), expected]
    assert result["state"] == "exited" and result["exit_code"] == 0
    assert result["direct_child_exited"] and result["descendants_quiescent"] is True
    assert decoded(result) == b"42\r\n" and decoded(result, "stderr") == b""
    assert result["stdout"]["complete"] and result["stderr"]["complete"]


@pytest.mark.parametrize("deferred", [False, True], ids=["synchronous", "coroutine"])
def test_classmethod_call_override_is_inspected_without_binding(tmp_path, deferred):
    entries = []

    def synchronous(cls, request):
        entries.append((cls, request))
        return True

    async def coroutine(cls, request):
        entries.append((cls, request))
        return True

    class HostPolicy(partial):
        __call__ = classmethod(coroutine if deferred else synchronous)

    policy = HostPolicy(lambda: pytest.fail("stored function must not run"))
    expected = ProcessRequest(sys.executable, ("-I", "-c", "print('verified')"), str(tmp_path),
                              "replace", {}, 5, "", 0, 4096, 4096)
    returned = policy(expected)
    if deferred:
        assert inspect.iscoroutine(returned)
        returned.close()
        assert entries == []
    else:
        assert returned is True and entries == [(HostPolicy, expected)]
    entries.clear()
    provider = FixtureProvider()
    if deferred:
        with pytest.raises(TypeError, match="^authorize must be a synchronous host callable$"):
            ProcessWorld(provider, authorize=policy)
        assert entries == [] and provider.launches == provider.reads == provider.cancels == []
    else:
        world = ProcessWorld(provider, authorize=policy)
        assert entries == [] and provider.launches == provider.reads == provider.cancels == []
        assert world.run_process(**arguments(tmp_path))["state"] == "exited"
        assert entries == [(HostPolicy, expected)]


def test_synchronous_partial_override_can_deliberately_consume_generator(tmp_path):
    entries = []

    def wrapped(state, request, *, marker):
        entries.append((state, request, marker))
        yield True

    class ConsumingPartial(partial):
        def __call__(self, request):
            entries.append("override")
            return list(super().__call__(request)) == [True]

    policy = ConsumingPartial(wrapped, "state", marker="marker")
    provider = FixtureProvider()
    world = ProcessWorld(provider, authorize=policy)
    assert entries == []
    assert world.run_process(**arguments(tmp_path))["state"] == "exited"
    request = provider.launches[0][1]
    assert entries == ["override", ("state", request, "marker")]


def test_recognizable_coroutine_callable_is_rejected_without_execution(capsys):
    from unittest.mock import AsyncMock

    policy = AsyncMock(name="private-policy-name-canary")
    assert inspect.iscoroutinefunction(policy)
    provider = FixtureProvider()
    registry = ToolRegistry()
    for construct in (lambda: ProcessWorld(provider, authorize=policy),
                      lambda: register_process_tools(registry, provider=provider, authorize=policy)):
        with pytest.raises(TypeError) as caught:
            construct()
        message = "authorize must be a synchronous host callable"
        assert str(caught.value) == message and repr(caught.value) == f"TypeError({message!r})"
        assert f"{caught.value}" == message
    policy.assert_not_called()
    assert registry.specifications() == []
    assert provider.launches == provider.reads == provider.cancels == []
    assert capsys.readouterr() == ("", "")


def test_partial_valued_call_override_uses_synchronous_implementation(tmp_path):
    entries, bodies = [], []

    def stored_generator(*args, **kwargs):
        bodies.append("private-wrapped-body-canary")
        yield True

    class HostOverride(partial):
        def __call__(self, request):
            entries.append(request)
            return True

    override = HostOverride(stored_generator)
    override.host_state = bodies  # Force outer partials to retain this override.
    call = partial(partial(override))
    assert call.func is override

    class HostPolicy(partial):
        __call__ = staticmethod(call)

    policy = HostPolicy(stored_generator, "private-stored-argument-canary")
    expected = ProcessRequest(sys.executable, ["-I", "-c", "print(6 * 7)"], str(tmp_path),
                              "replace", {}, 5, "", 0, 4096, 4096)
    assert policy(expected) is True  # Python invokes the slot, ignoring stored func/args.
    assert entries == [expected] and bodies == []
    entries.clear()
    provider = FixtureProvider()
    world = ProcessWorld(provider, authorize=policy)
    registry = ToolRegistry()
    register_process_tools(registry, provider=provider, authorize=policy)
    assert entries == bodies == []
    assert provider.launches == provider.reads == provider.cancels == []
    result = world.run_process(**arguments(tmp_path, "print(6 * 7)"))
    assert result["state"] == "exited"
    assert entries == [expected] and bodies == []
    assert provider.launches == [("verification", expected)]
    assert policy.func is stored_generator and policy.args == ("private-stored-argument-canary",)


@pytest.mark.parametrize("kind", ["coroutine", "generator", "async_generator"])
def test_partial_valued_call_override_rejects_deferred_instance(kind, capsys):
    bodies = []
    deferred = deferred_authorities(bodies)[kind]

    class Deferred:
        __call__ = deferred

    instance = Deferred()
    call = partial(instance)

    class HostPolicy(partial):
        __call__ = staticmethod(call)

    def synchronous(*args, **kwargs):
        bodies.append("private-stored-body-canary")
        return True

    policy = HostPolicy(synchronous, "private-stored-argument-canary")
    # Independent Python invocation proves the slot returns deferred work.
    returned = policy(object())
    if kind == "coroutine":
        assert inspect.iscoroutine(returned)
        returned.close()
    elif kind == "generator":
        assert inspect.isgenerator(returned)
        returned.close()
    else:
        assert inspect.isasyncgen(returned)
    assert bodies == []
    provider = FixtureProvider()
    registry = ToolRegistry()
    for construct in (lambda: ProcessWorld(provider, authorize=policy),
                      lambda: register_process_tools(registry, provider=provider, authorize=policy)):
        with pytest.raises(TypeError) as caught:
            construct()
        message = "authorize must be a synchronous host callable"
        assert str(caught.value) == message and repr(caught.value) == f"TypeError({message!r})"
        assert f"{caught.value}" == message
    assert registry.specifications() == [] and bodies == []
    assert provider.launches == provider.reads == provider.cancels == []
    assert call.func is instance and call.args == () and call.keywords == {}
    assert policy.func is synchronous and policy.args == ("private-stored-argument-canary",)
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("kind", ["coroutine", "generator", "async_generator", "awaitable",
                                 "false", "truthy", "exception"])
def test_synchronous_wrapper_denial_preserves_attempts_and_allows_fresh_work(tmp_path, kind, capsys):
    bodies, entries, returned = [], [], []
    deferred = deferred_authorities(bodies)

    class Awaitable:
        def __await__(self):
            bodies.append("private-awaitable-body-canary")
            yield

    class Truthy:
        def __bool__(self):
            bodies.append("private-truthiness-canary")
            return True

    allow = True

    def policy(request):
        entries.append(request)
        if allow:
            return True
        if kind == "exception":
            raise RuntimeError("private-policy-error-canary")
        value = deferred[kind]() if kind in deferred else {
            "awaitable": Awaitable(), "false": False, "truthy": Truthy()}[kind]
        returned.append(value)
        return value

    provider = FixtureProvider()
    world = ProcessWorld(provider, authorize=policy)
    assert entries == []
    earlier = world.run_process(**arguments(tmp_path, operation_id="earlier"))
    assert earlier["state"] == "exited"
    allow = False
    denied = world.run_process(**arguments(tmp_path))
    assert denied["state"] == "denied" and denied["exit_code"] is None
    assert denied["error"] is None and decoded(denied) == decoded(denied, "stderr") == b""
    assert len(entries) == 2 and len(provider.launches) == 1 and bodies == []
    if kind == "coroutine":
        assert inspect.getcoroutinestate(returned[0]) == inspect.CORO_CLOSED
    elif kind == "generator":
        assert inspect.getgeneratorstate(returned[0]) == inspect.GEN_CLOSED
    elif kind == "async_generator":
        assert returned[0].ag_frame is not None and not returned[0].ag_running
    allow = True
    duplicate = world.run_process(**arguments(tmp_path))
    assert duplicate == {"error": {"code": "duplicate_operation", "message":
                                  "Read the original attempt before deciding whether to repeat."}}
    assert len(entries) == 2 and len(provider.launches) == 1
    assert world.read_process("verification") == denied
    assert world.read_process("earlier") == earlier
    fresh = world.run_process(**arguments(tmp_path, operation_id="fresh"))
    assert fresh["state"] == "exited" and len(entries) == 3
    assert [identity for identity, _ in provider.launches] == ["earlier", "fresh"]
    assert bodies == [] and "canary" not in json.dumps([earlier, denied, duplicate, fresh])
    assert capsys.readouterr() == ("", "")


def test_authority_must_be_synchronous_and_exceptions_deny(tmp_path):
    provider = FixtureProvider()

    async def asynchronous(request):
        return True

    with pytest.raises(TypeError):
        ProcessWorld(provider, authorize=asynchronous)
    assert ProcessWorld(provider, authorize=lambda request: asynchronous(request)).run_process(
        **arguments(tmp_path))["state"] == "denied"

    def failed_authority(request):
        raise RuntimeError("private-host-diagnostic-canary")

    result = ProcessWorld(provider, authorize=failed_authority).run_process(**arguments(tmp_path))
    assert result["state"] == "denied" and "canary" not in json.dumps(result)
    assert provider.launches == []


def test_invalid_provider_output_cannot_publish_success(tmp_path):
    provider = FixtureProvider()
    provider.observation = replace(provider.observation, stdout=CapturedOutput(b"x" * 4097, 4097, True))
    result = ProcessWorld(provider, authorize=lambda request: True).run_process(**arguments(tmp_path))
    assert result["state"] == "unknown" and result["exit_code"] is None
    assert decoded(result) == b"" and result["error"] == "readback_unknown"


def test_registration_collision_installs_none_and_unknown_operations_do_not_launch(tmp_path):
    provider = FixtureProvider()
    registry = ToolRegistry()
    registry.register("read_process", "Existing", {"type": "object"}, lambda: "existing")
    with pytest.raises(ValueError):
        register_process_tools(registry, provider=provider, authorize=lambda request: True)
    assert [item["name"] for item in registry.specifications()] == ["read_process"]
    world = ProcessWorld(provider, authorize=lambda request: True)
    assert world.read_process("missing")["error"]["code"] == "unknown_operation"
    assert world.cancel_process("missing")["error"]["code"] == "unknown_operation"
    assert provider.launches == []


def test_documented_example_runs(tmp_path, monkeypatch):
    import tempfile

    guide = Path(__file__).resolve().parents[1] / "docs" / "process-tools.md"
    example = guide.read_text(encoding="utf-8").split("```python\n", 1)[1].split("```", 1)[0]
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    exec(compile(example, str(guide), "exec"), {})


def _installed_verification():
    from contextlib import closing
    import json
    from pathlib import Path
    import sqlite3
    import subprocess
    import sys
    import time

    target, base, mode, transcript = sys.argv[1:]
    sys.path.insert(0, target)
    import plaino.process_tools
    from plaino.process_tools import (
        AmbiguousLaunch, LocalProcessProvider, ProcessRequest, process_turn_observer, register_process_tools,
    )
    from plaino.responses import ResponsesClient
    from plaino.session import ToolObservations, TurnError, TurnRunner
    from plaino.store import TurnStore
    from plaino.streaming_store import DurableStreamingTurnError, DurableStreamingTurnRunner
    from plaino.tools import ToolRegistry

    assert Path(plaino.process_tools.__file__).is_relative_to(target)
    root = Path.cwd()
    state = root / "turns.sqlite"
    receipt = root / "verified.txt"
    client = ResponsesClient(base, timeout=5)
    code = "with open('verified.txt', 'a', encoding='utf-8') as receipt: print('verified', file=receipt)"
    expected = ProcessRequest(sys.executable, ("-I", "-c", code), str(root), "replace", {}, 5, "", 0, 4096, 4096)
    admissions, launches = [], []

    def authorize(request):
        admissions.append(request)
        return request == expected and len(admissions) == 1

    class LostAcknowledgement(LocalProcessProvider):
        def launch(self, operation_id, request):
            launches.append(operation_id)
            assert admissions == [request] and request == expected and launches == ["verify-7"]
            handle = super().launch(operation_id, request)
            raise AmbiguousLaunch(handle)

    def cli(*options):
        result = subprocess.run([sys.executable, "-E", "-S", "-B", "-W", "error", "-m", "plaino.cli",
                                 "--state", str(state), "--session-id", "chat", *options], cwd=target,
                                capture_output=True, text=True, encoding="utf-8", timeout=15,
                                creationflags=subprocess.CREATE_NO_WINDOW)
        assert result.returncode == 0 and not result.stderr, (result.stdout, result.stderr)
        return result.stdout

    def blocked(runner, prompt):
        try:
            runner.run("chat", prompt, max_tool_rounds=1)
        except (TurnError, DurableStreamingTurnError) as error:
            assert error.code == "needs_reconciliation", error
        else:
            raise AssertionError("unresolved launch allowed publication")

    with LostAcknowledgement() as provider:
        observations = ToolObservations()
        tools = ToolRegistry(observe=process_turn_observer(observations))
        world = register_process_tools(tools, provider=provider, authorize=authorize)
        assert len(tools.specifications()) == 3 and not admissions and not launches
        with TurnStore(state) as store:
            store.create_session("chat")
            runner = DurableStreamingTurnRunner if mode == "stream" else TurnRunner
            blocked(runner(client, store=store, tools=tools, tool_observations=observations), "Verify once")
        assert admissions == [expected] and launches == ["verify-7"]
        deadline = time.monotonic() + 5
        while not receipt.exists() or not receipt.stat().st_size:
            assert time.monotonic() < deadline, "no native verification receipt"
            time.sleep(0.01)
        assert receipt.read_text(encoding="utf-8") == "verified\n"

        status = cli("--state-status", "--durable-stream")
        print(status, end="")
        saved, = json.loads(status)["turns"]
        assert saved["status"] == "needs_reconciliation"
        outstanding = {effect["call_id"]: effect for effect in saved["effects"] if effect["status"] == "unknown"}
        expected_ids = {"check-1"}
        if mode == "stream":
            expected_ids.add(saved["turn_id"] + ":publication")
        assert set(outstanding) == expected_ids
        unknown = outstanding["check-1"]
        cli("--export-transcript", transcript)
        header, *records = [json.loads(line) for line in Path(transcript).read_text(encoding="utf-8").splitlines()]
        assert header == {"format": "plaino.transcript", "version": 1}
        with closing(sqlite3.connect(state)) as database:
            assert database.execute("SELECT turn_id, response_json FROM turns").fetchall() == [(saved["turn_id"], None)]
            assert database.execute("SELECT * FROM messages").fetchall() == []
            pending = {identity: json.loads(payload) for identity, payload in database.execute(
                "SELECT effect_id, tool_call_json FROM effects WHERE result_json IS NULL")}
            assert pending.keys() == {item["effect_id"] for item in outstanding.values()}
            original = unknown["effect_id"]
            call = pending[original]
            assert call["call_id"] == "check-1" and call["name"] == "run_process"
            assert json.loads(call["arguments"])["operation_id"] == "verify-7"
            rows = database.execute("SELECT event_id, kind, effect_id, payload_json FROM events ORDER BY event_id")
            events = [(number, kind, effect, json.loads(data)) for number, kind, effect, data in rows]
        assert [(record["order"], record["state"], record["content"]["effect_id"], record["content"]["data"])
                for record in records] == events
        assert not any(kind == "published" for _, kind, _, _ in events)
        assert [(kind, data) for _, kind, effect, data in events if effect == original] == [("attempt", call)]
        diagnostic, = [effect for _, kind, effect, data in events
                       if kind == "attempt" and data.get("type") == "dispatch_observation"
                       and data["arguments"]["effect_id"] == original]
        assert diagnostic != original
        fact, = [data for _, kind, effect, data in events if effect == diagnostic and kind == "observation"]
        terminal = fact["dispatch"] if mode == "stream" else fact
        attempted, failed = observations.events()
        assert attempted == {"phase": "attempted", "call": {key: call[key] for key in ("name", "arguments", "call_id")}}
        assert terminal == failed and terminal["phase"] == "failed" and terminal["handler_started"] is True
        assert terminal["registry_observation"] == {"phase": "completed", "handler_started": True,
                                                    "call": attempted["call"], "result": terminal["result"]}
        native = json.loads(terminal["result"]["output"])
        assert (native["operation_id"], native["state"], native["error"]) == ("verify-7", "unknown", "acceptance_unknown")

        with TurnStore(state) as store:
            fresh = ToolObservations()
            registry = ToolRegistry(observe=process_turn_observer(fresh))
            register_process_tools(registry, provider=provider, authorize=authorize)
            durable = DurableStreamingTurnRunner(client, store, tools=registry, tool_observations=fresh)
            blocked(TurnRunner(client, registry, store, tool_observations=fresh), "Try direct")
            blocked(durable, "Try streamed")
            assert fresh.events() == [] and store.messages("chat") == []
            deadline = time.monotonic() + 5
            readback = world.read_process("verify-7")
            while readback["state"] != "exited":
                assert time.monotonic() < deadline, readback
                time.sleep(0.01)
                readback = world.read_process("verify-7")
            assert readback["operation_id"] == native["operation_id"] and readback["exit_code"] == 0
            assert readback["descendants_quiescent"] and readback["stdout"]["eof"] and readback["stderr"]["eof"]
            blocked(durable, "Readback alone cannot release work")
            if mode == "stream":
                durable.reconcile("chat", saved["turn_id"], {
                    "effect": unknown, "readback": readback, "publication": "not published",
                    "decision": "Allow new work; never repeat verification",
                })
                reconciled, = durable.recover("chat")
                assert reconciled["status"] == "reconciled" and store.messages("chat") == []
                effect, = [item for item in reconciled["effects"] if item["call_id"] == "check-1"]
                assert effect["result"]["evidence"]["readback"] == readback
                result = durable.run("chat", "New question")
                assert result.publication["messages"][-1]["content"] == "New answer"
        assert admissions == [expected] and launches == ["verify-7"]
    assert receipt.read_text(encoding="utf-8") == "verified\n"


def _exercise_installed_verification(tmp_path, installed_cli, responses_server, mode, transcript):
    _, target = installed_cli
    base, requests, replies = responses_server
    code = "with open('verified.txt', 'a', encoding='utf-8') as receipt: print('verified', file=receipt)"
    call = {"type": "function_call", "id": "item-1", "status": "completed", "name": "run_process",
            "call_id": "check-1", "arguments": json.dumps(arguments(tmp_path, code, operation_id="verify-7"))}
    created, terminal = stream_events()
    terminal["response"]["output"] = [call]
    if mode == "stream":
        replies.append(sse_reply(sse_wire([created, terminal])))
        successor = stream_events("New answer")
        successor[0]["response"]["id"] = successor[-1]["response"]["id"] = "new-reply"
        replies.append(sse_reply(sse_wire(successor)))
    else:
        replies.append(terminal["response"])
    probe = inspect.getsource(_installed_verification) + "\n_installed_verification()"
    run = subprocess.run([sys.executable, "-I", "-S", "-B", "-W", "error", "-c", probe,
                          str(target), base, mode, str(transcript)], cwd=tmp_path, capture_output=True,
                         text=True, encoding="utf-8", timeout=60, creationflags=subprocess.CREATE_NO_WINDOW)
    print(run.stdout, end="")
    assert run.returncode == 0 and not run.stderr, run.stderr
    assert len(requests) == (2 if mode == "stream" else 1)
    assert all(request["path"] == "/v1/responses" for request in requests)
    prompts = ["Verify once", "New question"] if mode == "stream" else ["Verify once"]
    assert [request["body"]["input"] for request in requests] == [[{"role": "user", "content": text}] for text in prompts]
    assert all(request["body"].get("stream", False) is (mode == "stream") for request in requests)
    header, *records = [json.loads(line) for line in transcript.read_text(encoding="utf-8").splitlines()]
    assert header == {"format": "plaino.transcript", "version": 1}
    assert [record["content"]["data"] for record in records if record["state"] == "attempt"
            and record["content"]["data"].get("call_id") == "check-1"] == [call]
    assert (tmp_path / "verified.txt").read_text(encoding="utf-8") == "verified\n"


def test_reopen_ambiguous_registered_verification(tmp_path, installed_cli, responses_server):
    transcript = Path(__file__).resolve().parents[1] / ".state" / "atdd-process-unknown.jsonl"
    transcript.parent.mkdir(exist_ok=True)
    _exercise_installed_verification(tmp_path, installed_cli, responses_server, "stream", transcript)


def test_direct_ambiguous_registered_verification(tmp_path, installed_cli, responses_server):
    _exercise_installed_verification(tmp_path, installed_cli, responses_server, "direct", tmp_path / "direct.jsonl")


def test_installed_wheel_process_api_works_outside_checkout_without_dispatcher(tmp_path):
    root = Path(__file__).resolve().parents[1]
    wheels = tmp_path / "wheels"
    wheels.mkdir()
    target = tmp_path / "installed"

    def run(*args):
        completed = subprocess.run([str(arg) for arg in args], cwd=tmp_path, capture_output=True,
                                   text=True, encoding="utf-8", timeout=120,
                                   creationflags=subprocess.CREATE_NO_WINDOW)
        assert completed.returncode == 0, completed.stdout + completed.stderr
        return completed.stdout

    run(sys.executable, "-B", "-m", "pip", "wheel", "--no-index", "--no-deps", "--no-build-isolation",
        "--wheel-dir", wheels, root)
    run(sys.executable, "-B", "-m", "pip", "install", "--no-index", "--no-deps", "--target", target,
        next(wheels.glob("*.whl")))
    probe = """import base64, os, pathlib, sys
from functools import partial
sys.path.insert(0, sys.argv[1])
import plaino.process_tools
from plaino.process_tools import LocalProcessProvider, ProcessRequest, ProcessWorld
entries, bodies = [], []
def deferred(request):
    bodies.append(request)
    yield True
class HostPolicy(partial):
    def __call__(self, request):
        entries.append(request)
        return True
with LocalProcessProvider() as provider:
    world = ProcessWorld(provider, authorize=HostPolicy(deferred))
    assert entries == bodies == [] and not provider._handles
    expected = ProcessRequest(sys.executable, ['-I','-c','print(6*7)'], os.getcwd(),
                              'replace', {}, 5, '', 0, 16, 16)
    result = world.run_process('installed', sys.executable, ['-I','-c','print(6*7)'], os.getcwd(),
                               'replace', {}, 5, '', 0, 16, 16)
    assert entries == [expected] and bodies == []
    assert result['state'] == 'exited' and result['exit_code'] == 0
    assert result['direct_child_exited'] and result['descendants_quiescent'] is True
    assert result['stdout']['complete'] and result['stderr']['complete']
    assert base64.b64decode(result['stdout']['base64']) == b'42\\r\\n'
    assert base64.b64decode(result['stderr']['base64']) == b''
assert 'plaino.tools' not in sys.modules
assert pathlib.Path(plaino.process_tools.__file__).is_relative_to(pathlib.Path(sys.argv[1]))
print('installed process API verified')
"""
    assert run(sys.executable, "-I", "-B", "-S", "-c", probe, target).strip() == "installed process API verified"
