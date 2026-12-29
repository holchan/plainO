"""Explicit bounded process attempts with injected authority and native readback."""

from __future__ import annotations

import base64
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from functools import partial
import inspect
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from types import MappingProxyType
from typing import Protocol, TYPE_CHECKING

if TYPE_CHECKING:
    from plaino.session import ToolObservations
    from plaino.tools import ToolRegistry
    from plaino.world_tools import WorldTool


def _text(value: str, name: str, *, empty: bool = False) -> None:
    if (type(value) is not str or (not empty and not value)
            or any(char == "\0" or 0xD800 <= ord(char) <= 0xDFFF for char in value)):
        raise ValueError(f"{name} must be a NUL-free Unicode scalar string")


def _budget(value: int, name: str) -> None:
    if type(value) is not int or not 0 <= value <= 1048576:
        raise ValueError(f"{name} must be an integer between 0 and 1048576")


@dataclass(frozen=True)
class ProcessRequest:
    """Captured inputs. Construction validates but never launches a process.

    timeout_seconds is a monotonic duration starting immediately before launch.
    Environment and argv are detached and made immutable before authorization.
    """

    executable: str
    argv: tuple[str, ...]
    cwd: str
    environment_policy: str
    environment: Mapping[str, str]
    timeout_seconds: float
    stdin: str
    max_input_bytes: int
    max_stdout_bytes: int
    max_stderr_bytes: int

    def __post_init__(self) -> None:
        _text(self.executable, "executable")
        _text(self.cwd, "cwd")
        if not os.path.isabs(self.executable) or not os.path.isabs(self.cwd):
            raise ValueError("executable and cwd must be absolute paths")
        # Windows can implicitly invoke a shell for batch files even with shell=False.
        if self.executable.rstrip(" .").lower().endswith((".bat", ".cmd")):
            raise ValueError("select a shell interpreter explicitly instead of a batch executable")
        if type(self.argv) not in (list, tuple) or len(self.argv) > 1024:
            raise ValueError("argv must contain at most 1024 strings")
        for arg in self.argv:
            _text(arg, "argv entry", empty=True)
        if type(self.environment_policy) is not str or self.environment_policy not in {"replace", "inherit"}:
            raise ValueError("environment_policy must be replace or inherit")
        if not isinstance(self.environment, Mapping) or len(self.environment) > 1024:
            raise ValueError("environment must map at most 1024 names to strings")
        environment = dict(self.environment)
        for key, value in environment.items():
            _text(key, "environment name")
            _text(value, "environment value", empty=True)
            if "=" in key:
                raise ValueError("environment names cannot contain equals")
        if len({key.upper() for key in environment}) != len(environment):
            raise ValueError("environment names must be distinct ignoring case")
        if (type(self.timeout_seconds) not in (int, float)
                or not 0 < self.timeout_seconds <= 3600 or not math.isfinite(self.timeout_seconds)):
            raise ValueError("timeout_seconds must be finite and in (0, 3600]")
        for name in ("max_input_bytes", "max_stdout_bytes", "max_stderr_bytes"):
            _budget(getattr(self, name), name)
        _text(self.stdin, "stdin", empty=True)
        if len(self.stdin.encode("utf-8")) > self.max_input_bytes:
            raise ValueError("stdin exceeds max_input_bytes")
        strings = [self.executable, self.cwd, *self.argv,
                   *(item for pair in environment.items() for item in pair)]
        if sum(len(item.encode("utf-8")) + 1 for item in strings) > 65536:
            raise ValueError("process arguments and environment exceed 65536 bytes")
        object.__setattr__(self, "argv", tuple(self.argv))
        object.__setattr__(self, "environment", MappingProxyType(environment))


@dataclass(frozen=True)
class CapturedOutput:
    data: bytes = b""
    observed_bytes: int = 0
    eof: bool = False

    def to_mapping(self) -> dict:
        return {"base64": base64.b64encode(self.data).decode("ascii"),
                "retained_bytes": len(self.data), "observed_bytes": self.observed_bytes,
                "truncated": self.observed_bytes > len(self.data), "eof": self.eof,
                "complete": self.eof and self.observed_bytes == len(self.data)}


@dataclass(frozen=True)
class ProcessObservation:
    """Provider facts, not an inference from cancellation or elapsed time."""

    exit_code: int | None = None
    descendants_quiescent: bool | None = None
    stdout: CapturedOutput = field(default_factory=CapturedOutput)
    stderr: CapturedOutput = field(default_factory=CapturedOutput)
    input_bytes_written: int = 0
    input_complete: bool = False
    deadline_exceeded: bool = False


class LaunchFailure(Exception):
    """Provider guarantees no process was admitted; diagnostic payloads stay private."""


class AmbiguousLaunch(Exception):
    """Acceptance is uncertain. Optional native handle supports later readback."""

    def __init__(self, handle: object = None):
        super().__init__("process acceptance is unknown")
        self.handle = handle


class ProcessProvider(Protocol):
    """One host-owned provider; no PID-based reconstruction or implicit retries.

    launch returns a native handle; readback is a nonblocking snapshot, and
    cancel requests termination without asserting exit. Provider methods must
    be thread safe and bounded. close releases owned handles/children.
    """

    def launch(self, operation_id: str, request: ProcessRequest) -> object: ...
    def readback(self, handle: object) -> ProcessObservation: ...
    def cancel(self, handle: object) -> None: ...
    def close(self) -> None: ...


@dataclass
class _Attempt:
    request: ProcessRequest
    handle: object = None
    cancel_requested: threading.Event = field(default_factory=threading.Event)
    deadline_exceeded: bool = False
    admission: str = "unknown"
    observation: ProcessObservation = field(default_factory=ProcessObservation)
    error: str | None = None
    lock: threading.RLock = field(default_factory=threading.RLock)


def _deferred_authority(authorize: Callable) -> bool:
    seen = set()
    while authorize is not None and id(authorize) not in seen:
        seen.add(id(authorize))
        # Unwrap known descriptors without running even their binding protocol.
        if isinstance(authorize, (staticmethod, classmethod)):
            authorize = authorize.__func__
            continue
        # inspect unwraps all partials, even when Python invokes an override.
        # Resolve that call implementation first, including partial-valued slots.
        if isinstance(authorize, partial):
            implementation = inspect.getattr_static(type(authorize), "__call__", None)
            authorize = authorize.func if implementation is partial.__call__ else implementation
            continue
        # Some callable objects (e.g. AsyncMock) are recognizable themselves.
        if any(predicate(authorize) for predicate in (
                inspect.iscoroutinefunction, inspect.isasyncgenfunction, inspect.isgeneratorfunction)):
            return True
        # isroutine also includes user-defined callable descriptors, whose
        # __call__ still needs inspection. Stop only at actual implementations.
        if (inspect.isfunction(authorize) or inspect.ismethod(authorize)
                or inspect.isbuiltin(authorize) or inspect.ismethodwrapper(authorize)):
            return False
        # Ordinary class lookup would execute a host descriptor's __get__.
        authorize = inspect.getattr_static(type(authorize), "__call__", None)
    return False


def _process_error(code: str) -> dict:
    messages = {
        "invalid_arguments": "Invalid bounded process request.",
        "duplicate_operation": "Read the original attempt before deciding whether to repeat.",
        "unknown_operation": "No retained operation handle.",
    }
    return {"error": {"code": code, "message": messages[code]}}


class ProcessWorld:
    """In-memory attempt owner. Only run_process can launch, once per operation ID.

    Host authorization is required and is evaluated on the captured request at
    the launch boundary. A preview is only ProcessRequest construction. After an
    ambiguous attempt use read_process; never blindly repeat with another ID.
    The caller owns provider lifetime and must close it after joining callers.
    """

    def __init__(self, provider: ProcessProvider, *, authorize: Callable[[ProcessRequest], bool]):
        if not callable(authorize) or _deferred_authority(authorize):
            raise TypeError("authorize must be a synchronous host callable")
        self.provider = provider
        self._authorize = authorize
        self._attempts: dict[str, _Attempt] = {}
        self._lock = threading.Lock()

    def run_process(self, operation_id: str, executable: str, argv: list[str], cwd: str,
                    environment_policy: str, environment: dict, timeout_seconds: float,
                    stdin: str, max_input_bytes: int, max_stdout_bytes: int,
                    max_stderr_bytes: int) -> dict:
        try:
            _text(operation_id, "operation_id")
            if len(operation_id) > 128:
                raise ValueError("operation_id exceeds 128 characters")
            request = ProcessRequest(executable, argv, cwd, environment_policy, environment,
                                     timeout_seconds, stdin, max_input_bytes,
                                     max_stdout_bytes, max_stderr_bytes)
        except (ValueError, TypeError):
            return _process_error("invalid_arguments")
        attempt = _Attempt(request)
        with self._lock:
            if operation_id in self._attempts:
                return _process_error("duplicate_operation")
            self._attempts[operation_id] = attempt
        # No request text is treated as host authority, executable code or a shell.
        try:
            decision = self._authorize(request)
            if inspect.iscoroutine(decision) or inspect.isgenerator(decision):
                decision.close()
            allowed = decision is True
        except Exception:
            allowed = False
        if not allowed:
            attempt.admission = "denied"
            return self._result(operation_id, attempt)
        if attempt.cancel_requested.is_set():
            attempt.admission = "cancelled_before_launch"
            return self._result(operation_id, attempt)
        deadline = time.monotonic() + request.timeout_seconds
        try:
            handle = self.provider.launch(operation_id, request)
        except LaunchFailure:
            attempt.admission = "launch_failed"
            return self._result(operation_id, attempt)
        except AmbiguousLaunch as error:
            with attempt.lock:
                attempt.handle = error.handle
                attempt.error = "acceptance_unknown"
                return self._result(operation_id, attempt)
        except Exception:
            attempt.error = "acceptance_unknown"
            return self._result(operation_id, attempt)
        if handle is None:
            attempt.error = "acceptance_unknown"
            return self._result(operation_id, attempt)
        with attempt.lock:
            attempt.handle = handle
            attempt.admission = "launched"
        cleanup_deadline = None
        while True:
            with attempt.lock:
                self._observe(attempt)
                if attempt.error or self._settled(attempt.observation):
                    return self._result(operation_id, attempt)
                now = time.monotonic()
                if cleanup_deadline is None and (attempt.cancel_requested.is_set() or now >= deadline):
                    attempt.deadline_exceeded = now >= deadline
                    attempt.cancel_requested.set()
                    cleanup_deadline = now + 1.0
                    try:
                        self.provider.cancel(handle)
                    except Exception:
                        attempt.error = "cancellation_unknown"
                        raise
                if cleanup_deadline is not None and now >= cleanup_deadline:
                    attempt.error = "completion_unknown"
                    return self._result(operation_id, attempt)
            time.sleep(0.01)

    @staticmethod
    def _settled(observation: ProcessObservation) -> bool:
        return (observation.exit_code is not None and observation.descendants_quiescent is True
                and observation.stdout.eof and observation.stderr.eof)

    def _observe(self, attempt: _Attempt) -> None:
        with attempt.lock:
            if attempt.handle is None:
                return
            try:
                observation = self.provider.readback(attempt.handle)
                self._validate_observation(observation, attempt.request)
                self._validate_progress(attempt.observation, observation)
            except Exception:
                attempt.error = "readback_unknown"
            else:
                attempt.observation = observation
                if observation.deadline_exceeded:
                    attempt.deadline_exceeded = True
                    attempt.cancel_requested.set()
                attempt.error = None

    @staticmethod
    def _validate_observation(observation: ProcessObservation, request: ProcessRequest) -> None:
        if not isinstance(observation, ProcessObservation):
            raise ValueError("invalid provider observation")
        if observation.exit_code is not None and type(observation.exit_code) is not int:
            raise ValueError("invalid exit observation")
        if observation.descendants_quiescent is not None and type(observation.descendants_quiescent) is not bool:
            raise ValueError("invalid quiescence observation")
        for stream, limit in ((observation.stdout, request.max_stdout_bytes),
                              (observation.stderr, request.max_stderr_bytes)):
            if (not isinstance(stream, CapturedOutput) or type(stream.data) is not bytes
                    or len(stream.data) > limit or type(stream.observed_bytes) is not int
                    or stream.observed_bytes < len(stream.data) or type(stream.eof) is not bool):
                raise ValueError("invalid output observation")
        if (type(observation.input_bytes_written) is not int
                or not 0 <= observation.input_bytes_written <= len(request.stdin.encode("utf-8"))
                or type(observation.input_complete) is not bool
                or (observation.input_complete and observation.input_bytes_written != len(request.stdin.encode("utf-8")))
                or type(observation.deadline_exceeded) is not bool):
            raise ValueError("invalid input observation")

    @staticmethod
    def _validate_progress(previous: ProcessObservation, current: ProcessObservation) -> None:
        if ((previous.exit_code is not None and previous.exit_code != current.exit_code)
                or (previous.descendants_quiescent is True and current.descendants_quiescent is not True)
                or current.input_bytes_written < previous.input_bytes_written
                or (previous.input_complete and not current.input_complete)
                or (previous.deadline_exceeded and not current.deadline_exceeded)):
            raise ValueError("provider observation regressed")
        for before, after in ((previous.stdout, current.stdout), (previous.stderr, current.stderr)):
            if (after.observed_bytes < before.observed_bytes or not after.data.startswith(before.data)
                    or (before.eof and (not after.eof or after.observed_bytes != before.observed_bytes))):
                raise ValueError("provider output observation regressed")

    def _find(self, operation_id: str) -> _Attempt | None:
        _text(operation_id, "operation_id")
        with self._lock:
            return self._attempts.get(operation_id)

    def read_process(self, operation_id: str) -> dict:
        attempt = self._find(operation_id)
        if attempt is None:
            return _process_error("unknown_operation")
        self._observe(attempt)
        return self._result(operation_id, attempt)

    def cancel_process(self, operation_id: str) -> dict:
        attempt = self._find(operation_id)
        if attempt is None:
            return _process_error("unknown_operation")
        attempt.cancel_requested.set()
        with attempt.lock:
            if attempt.handle is not None:
                # A late request records caller intent without cancelling an
                # already settled effect. Reconcile ambiguous completion first.
                if not self._settled(attempt.observation):
                    self._observe(attempt)
                if not self._settled(attempt.observation):
                    try:
                        self.provider.cancel(attempt.handle)
                    except Exception:
                        attempt.error = "cancellation_unknown"
            return self._result(operation_id, attempt)

    def _result(self, operation_id: str, attempt: _Attempt) -> dict:
        with attempt.lock:
            observed = attempt.observation
            if attempt.admission in {"denied", "launch_failed", "cancelled_before_launch"}:
                state = attempt.admission
            elif attempt.error:
                state = "unknown"
            elif self._settled(observed):
                state = "exited"
            else:
                state = ("running" if attempt.admission == "launched"
                         and not (observed.exit_code is not None and observed.descendants_quiescent is None)
                         else "unknown")
            return {"operation_id": operation_id, "state": state,
                    "error": attempt.error, "exit_code": observed.exit_code,
                    "direct_child_exited": observed.exit_code is not None,
                    "descendants_quiescent": observed.descendants_quiescent,
                    "cancellation_requested": attempt.cancel_requested.is_set(),
                    "deadline_exceeded": attempt.deadline_exceeded,
                    "stdout": observed.stdout.to_mapping(), "stderr": observed.stderr.to_mapping(),
                    "input_bytes_written": observed.input_bytes_written,
                    "input_complete": observed.input_complete}


class _PipeCapture:
    def __init__(self, pipe, budget: int):
        self.pipe = pipe
        self.budget = budget
        self.data = bytearray()
        self.count = 0
        self.eof = False
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._drain, daemon=True)

    def _drain(self) -> None:
        try:
            while chunk := self.pipe.read(8192):
                with self.lock:
                    self.count += len(chunk)
                    self.data.extend(chunk[:max(0, self.budget - len(self.data))])
            with self.lock:
                self.eof = True
        except OSError:
            pass  # EOF remains false: a failed read is visibly incomplete.
        finally:
            self.pipe.close()

    def snapshot(self) -> CapturedOutput:
        with self.lock:
            return CapturedOutput(bytes(self.data), self.count, self.eof)


class _JobProcess(subprocess.Popen):
    """Popen pipes/readback with atomic Windows job membership at creation.

    CPython's Windows Popen accepts only handle-list startup attributes. Keep its
    pipe/handle lifecycle, replacing the native creation boundary to also supply
    PROC_THREAD_ATTRIBUTE_JOB_LIST. No post-creation assignment or fallback.
    This private adapter is used only with LocalProcessProvider's fixed options.
    """

    def __init__(self, job, *args, **kwargs):
        self._job = job
        try:
            super().__init__(*args, **kwargs)
        except BaseException:
            # Popen closes its pipes on interrupted construction, but no caller
            # receives this instance to release a native process handle.
            try:
                job.close()
            finally:
                if hasattr(self, "_handle"):
                    try:
                        self.wait(timeout=1)
                    finally:
                        self._handle.Close()
            raise

    def _execute_child(self, args, executable, preexec_fn, close_fds, pass_fds,
                       cwd, env, startupinfo, creationflags, shell,
                       p2cread, p2cwrite, c2pread, c2pwrite, errread, errwrite, *unused):
        import ctypes as c
        from ctypes import wintypes as w

        class Startup(c.Structure):
            _fields_ = [("cb", w.DWORD), ("reserved", w.LPWSTR),
                        ("desktop", w.LPWSTR), ("title", w.LPWSTR),
                        ("x", w.DWORD), ("y", w.DWORD), ("xsize", w.DWORD),
                        ("ysize", w.DWORD), ("xchars", w.DWORD), ("ychars", w.DWORD),
                        ("fill", w.DWORD), ("flags", w.DWORD), ("show", w.WORD),
                        ("reserved_size", w.WORD), ("reserved_bytes", w.LPVOID),
                        ("stdin", w.HANDLE), ("stdout", w.HANDLE), ("stderr", w.HANDLE)]

        class StartupEx(c.Structure):
            _fields_ = [("startup", Startup), ("attributes", w.LPVOID)]

        class ProcessInfo(c.Structure):
            _fields_ = [("process", w.HANDLE), ("thread", w.HANDLE),
                        ("pid", w.DWORD), ("tid", w.DWORD)]

        kernel = self._job.kernel
        signatures = {
            "InitializeProcThreadAttributeList": ([w.LPVOID, w.DWORD, w.DWORD, c.POINTER(c.c_size_t)], w.BOOL),
            "UpdateProcThreadAttribute": ([w.LPVOID, w.DWORD, c.c_size_t, w.LPVOID,
                                            c.c_size_t, w.LPVOID, w.LPVOID], w.BOOL),
            "DeleteProcThreadAttributeList": ([w.LPVOID], None),
            "CreateProcessW": ([w.LPCWSTR, w.LPWSTR, w.LPVOID, w.LPVOID, w.BOOL,
                                w.DWORD, w.LPVOID, w.LPCWSTR, w.LPVOID,
                                c.POINTER(ProcessInfo)], w.BOOL),
        }
        for name, (arguments, result) in signatures.items():
            function = getattr(kernel, name)
            function.argtypes, function.restype = arguments, result
        initialized = False
        info = ProcessInfo()
        try:
            size = c.c_size_t()
            kernel.InitializeProcThreadAttributeList(None, 2, 0, c.byref(size))
            if not size.value:
                raise c.WinError(c.get_last_error())
            attributes = c.create_string_buffer(size.value)
            if not kernel.InitializeProcThreadAttributeList(attributes, 2, 0, c.byref(size)):
                raise c.WinError(c.get_last_error())
            initialized = True
            handles = (w.HANDLE * 3)(int(p2cread), int(c2pwrite), int(errwrite))
            jobs = (w.HANDLE * 1)(self._job.handle)
            for attribute, value in ((0x20002, handles), (0x2000D, jobs)):
                if not kernel.UpdateProcThreadAttribute(attributes, 0, attribute, value,
                                                        c.sizeof(value), None, None):
                    raise c.WinError(c.get_last_error())
            startup = StartupEx()
            startup.startup.cb = c.sizeof(startup)
            startup.startup.flags = 0x100  # STARTF_USESTDHANDLES
            startup.startup.stdin, startup.startup.stdout, startup.startup.stderr = handles
            startup.attributes = c.cast(attributes, w.LPVOID)
            command = c.create_unicode_buffer(subprocess.list2cmdline(args))
            environment = c.create_unicode_buffer("\0".join(
                f"{key}={env[key]}" for key in sorted(env, key=str.upper)) + "\0\0")
            sys.audit("subprocess.Popen", executable, command.value, cwd, env)
            # The kernel assigns the job as part of CreateProcessW. Owner death
            # at any point after creation closes the sole job handle and kills
            # even a child that has not yet been resumed or monitored.
            self._job.creation_attempted = True
            if not kernel.CreateProcessW(executable, command, None, None, True,
                                         creationflags | 0x80000 | 0x400, environment,
                                         cwd, c.byref(startup), c.byref(info)):
                self._job.creation_attempted = False
                raise c.WinError(c.get_last_error())
            self._child_created = True
            self._handle = subprocess.Handle(info.process)
            info.process = None  # Popen now owns the process handle.
            self.pid = info.pid
        finally:
            if info.thread:
                kernel.CloseHandle(info.thread)
            if info.process:
                kernel.CloseHandle(info.process)
            if initialized:
                kernel.DeleteProcThreadAttributeList(attributes)
            self._close_pipe_fds(p2cread, p2cwrite, c2pread, c2pwrite, errread, errwrite)


class _WindowsJob:
    """Kernel job owns the suspended child from its creation onward."""

    def __init__(self):
        import ctypes
        from ctypes import wintypes as w

        class IO(ctypes.Structure):
            _fields_ = [(name, ctypes.c_ulonglong) for name in (
                "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

        class BasicLimits(ctypes.Structure):
            _fields_ = [("ProcessTime", ctypes.c_longlong), ("JobTime", ctypes.c_longlong),
                        ("Flags", w.DWORD), ("MinWorkingSet", ctypes.c_size_t),
                        ("MaxWorkingSet", ctypes.c_size_t), ("ActiveProcessLimit", w.DWORD),
                        ("Affinity", ctypes.c_size_t), ("Priority", w.DWORD), ("Scheduling", w.DWORD)]

        class Limits(ctypes.Structure):
            _fields_ = [("Basic", BasicLimits), ("IO", IO), ("ProcessMemory", ctypes.c_size_t),
                        ("JobMemory", ctypes.c_size_t), ("PeakProcess", ctypes.c_size_t),
                        ("PeakJob", ctypes.c_size_t)]

        class Accounting(ctypes.Structure):
            _fields_ = [("UserTime", ctypes.c_longlong), ("KernelTime", ctypes.c_longlong),
                        ("PeriodUserTime", ctypes.c_longlong), ("PeriodKernelTime", ctypes.c_longlong),
                        ("PageFaults", w.DWORD), ("TotalProcesses", w.DWORD),
                        ("ActiveProcesses", w.DWORD), ("TerminatedProcesses", w.DWORD)]

        self.ctypes = ctypes
        self.Accounting = Accounting
        self.kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        signatures = {
            "CreateJobObjectW": ([w.LPVOID, w.LPCWSTR], w.HANDLE),
            "SetInformationJobObject": ([w.HANDLE, ctypes.c_int, w.LPVOID, w.DWORD], w.BOOL),
            "QueryInformationJobObject": ([w.HANDLE, ctypes.c_int, w.LPVOID, w.DWORD, w.LPVOID], w.BOOL),
            "TerminateJobObject": ([w.HANDLE, w.UINT], w.BOOL),
            "CloseHandle": ([w.HANDLE], w.BOOL),
        }
        for name, (args, result) in signatures.items():
            function = getattr(self.kernel, name)
            function.argtypes, function.restype = args, result
        self.handle = None
        self.creation_attempted = False
        try:
            self.handle = self.kernel.CreateJobObjectW(None, None)
            if not self.handle:
                raise OSError("cannot create process ownership job")
            limits = Limits()
            limits.Basic.Flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE; no breakaway.
            if not self.kernel.SetInformationJobObject(self.handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
                raise OSError("cannot configure process ownership job")
        except BaseException:
            self.close()
            raise

    def resume(self, process: subprocess.Popen) -> None:
        c = self.ctypes
        # Popen closes the initial thread handle. Resume via the retained native
        # process handle, never by opening a process from a potentially reused PID.
        resume = c.WinDLL("ntdll").NtResumeProcess
        resume.argtypes, resume.restype = [c.c_void_p], c.c_long
        if resume(int(process._handle)) < 0:
            raise OSError("cannot resume owned child")

    def active(self) -> int:
        info = self.Accounting()
        if not self.kernel.QueryInformationJobObject(self.handle, 1, self.ctypes.byref(info),
                                                      self.ctypes.sizeof(info), None):
            raise OSError("cannot observe process ownership job")
        return info.ActiveProcesses

    def terminate(self) -> None:
        if not self.kernel.TerminateJobObject(self.handle, 1):
            raise OSError("cannot terminate process ownership job")

    def close(self) -> None:
        if self.handle:
            if not self.kernel.CloseHandle(self.handle):
                raise OSError("cannot close process ownership job")
            self.handle = None


class _LocalHandle:
    def __init__(self, process, job, request, deadline):
        self.process, self.job = process, job
        self.stdout = _PipeCapture(process.stdout, request.max_stdout_bytes)
        self.stderr = _PipeCapture(process.stderr, request.max_stderr_bytes)
        self.input_bytes_written = 0
        self.input_complete = False
        self.deadline_exceeded = False
        self.monitor_failed = False
        self.released = False
        self.lock = threading.RLock()
        self.writer = threading.Thread(target=self._write, args=(request.stdin.encode("utf-8"),), daemon=True)
        self.monitor = threading.Thread(target=self._watch, args=(deadline,), daemon=True)

    def _watch(self, deadline: float) -> None:
        try:
            try:
                self.process.wait(timeout=max(0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                with self.lock:
                    self.deadline_exceeded = True
            with self.lock:
                # Also stop descendants after a normal direct-child exit. The
                # provider owns this policy even without any world readback.
                if self.job.handle:
                    self.job.terminate()
        except OSError:
            with self.lock:
                self.monitor_failed = True

    def _write(self, data: bytes) -> None:
        try:
            offset = 0
            while offset < len(data):
                count = self.process.stdin.write(data[offset:offset + 8192])
                if not count:
                    break
                offset += count
                with self.lock:
                    self.input_bytes_written = offset
            with self.lock:
                self.input_complete = offset == len(data)
        except (BrokenPipeError, OSError):
            pass  # Partial write is retained; it is never reported complete.
        finally:
            self.process.stdin.close()


class LocalProcessProvider:
    """Windows reference provider with hidden launches and kernel job ownership.

    Explicitly unsupported on other platforms. A separate provider can implement
    another OS's containment/readback guarantees without changing ProcessWorld.
    close kills owned jobs, including when the host exits and the OS closes them.
    """

    def __init__(self):
        if os.name != "nt":
            raise RuntimeError("LocalProcessProvider requires Windows job objects")
        self._handles: set[_LocalHandle] = set()
        self._lock = threading.RLock()
        self._closed = False

    def launch(self, operation_id: str, request: ProcessRequest) -> object:
        if not isinstance(request, ProcessRequest):
            raise LaunchFailure()
        deadline = time.monotonic() + request.timeout_seconds
        # Validate native command/environment limits before creating any child.
        environment = dict(os.environ) if request.environment_policy == "inherit" else {}
        # Windows environment names are case insensitive; emit one entry per
        # name so the native block preserves an overlay with different casing.
        environment.update({key.upper(): value for key, value in request.environment.items()})
        command = [request.executable, *request.argv]
        command_units = len(subprocess.list2cmdline(command).encode("utf-16-le")) // 2
        environment_units = sum(len((key + "=" + value).encode("utf-16-le")) // 2 + 1
                                for key, value in environment.items()) + 1
        if command_units >= 32767 or environment_units > 32767 or not Path(request.cwd).is_dir():
            raise LaunchFailure()
        with self._lock:
            if self._closed:
                raise LaunchFailure()
            job = None
            process = None
            handle = None
            try:
                job = _WindowsJob()
                process = _JobProcess(job, command, executable=request.executable, cwd=request.cwd,
                                           env=environment, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                           stderr=subprocess.PIPE, bufsize=0, shell=False, close_fds=True,
                                           creationflags=subprocess.CREATE_NO_WINDOW | 0x4)  # CREATE_SUSPENDED
                handle = _LocalHandle(process, job, request, deadline)
                self._handles.add(handle)
                handle.stdout.thread.start()
                handle.stderr.thread.start()
                handle.writer.start()
                job.resume(process)
                handle.monitor.start()
                return handle
            except BaseException as error:
                registered = handle is not None and handle in self._handles
                if registered:
                    # Keep registered handles for readback/close, even when a
                    # host interruption prevents launch from returning one.
                    for terminate in (job.terminate, process.kill):
                        try:
                            terminate()
                        except OSError:
                            pass
                else:
                    # Until registration succeeds, this frame owns every
                    # resource. Close the job even if handle construction or
                    # registration was interrupted before a monitor existed.
                    try:
                        if job is not None:
                            job.close()
                    finally:
                        if process is not None:
                            try:
                                process.wait(timeout=1)
                            finally:
                                try:
                                    for pipe in (process.stdin, process.stdout, process.stderr):
                                        pipe.close()
                                finally:
                                    process._handle.Close()
                if not isinstance(error, Exception):
                    raise  # Host interruptions are never ordinary tool results.
                if process is not None or (job is not None and job.creation_attempted):
                    # Possible native acceptance remains ambiguous even if the
                    # Popen constructor never returned. Cleanup is not readback.
                    raise AmbiguousLaunch(handle if registered else None) from None
                raise LaunchFailure() from None

    def _owned(self, handle: object) -> _LocalHandle:
        if handle not in self._handles:
            raise ValueError("handle is not owned by this provider")
        return handle

    def readback(self, handle: object) -> ProcessObservation:
        with self._lock:
            handle = self._owned(handle)
            with handle.lock:
                if handle.monitor_failed:
                    raise OSError("process lifetime observation failed")
                exit_code = handle.process.poll()
                active = handle.job.active()
                if exit_code is not None and active:
                    # Children cannot outlive the direct child under this provider.
                    handle.job.terminate()
                    active = handle.job.active()
                return ProcessObservation(exit_code, active == 0,
                                          handle.stdout.snapshot(), handle.stderr.snapshot(),
                                          handle.input_bytes_written, handle.input_complete,
                                          handle.deadline_exceeded)

    def cancel(self, handle: object) -> None:
        with self._lock:
            self._owned(handle).job.terminate()

    def close(self) -> None:
        errors = []
        with self._lock:
            self._closed = True
            handles = tuple(handle for handle in self._handles if not handle.released)
            for handle in handles:
                try:
                    with handle.lock:
                        handle.job.close()  # Kill-on-close also covers descendants.
                except OSError as error:
                    errors.append(error)
        deadline = time.monotonic() + 1.0
        for handle in handles:
            try:
                handle.process.wait(timeout=max(0, deadline - time.monotonic()))
                for thread, pipe in ((handle.stdout.thread, handle.process.stdout),
                                     (handle.stderr.thread, handle.process.stderr),
                                     (handle.writer, handle.process.stdin), (handle.monitor, None)):
                    if thread.ident is not None:
                        thread.join(timeout=max(0, deadline - time.monotonic()))
                        if thread.is_alive():
                            raise TimeoutError("process I/O cleanup remains unobserved")
                    elif pipe is not None:
                        pipe.close()
                if handle.job.handle:
                    raise OSError("process ownership job remains open")
                handle.process._handle.Close()
                handle.released = True
            except (OSError, TimeoutError, subprocess.TimeoutExpired) as error:
                errors.append(error)
        if errors:
            raise ExceptionGroup("process cleanup remains incomplete", errors)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def _unique_fields(pairs: list) -> dict:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate process field")
    return fields


def _capture_from_result(stream: dict) -> CapturedOutput:
    capture = CapturedOutput(base64.b64decode(stream["base64"], validate=True),
                             stream["observed_bytes"], stream["eof"])
    if (type(capture.observed_bytes) is not int or capture.observed_bytes < len(capture.data)
            or type(capture.eof) is not bool or type(stream["retained_bytes"]) is not int
            or type(stream["complete"]) is not bool or type(stream["truncated"]) is not bool
            or stream != capture.to_mapping()):
        raise ValueError("invalid process capture")
    return capture


def _process_settled(call: dict, result: dict) -> bool:
    try:
        if (result["type"] != "function_call_output" or result["call_id"] != call["call_id"]
                or type(result["output"]) is not str or type(call["arguments"]) is not str):
            return False
        arguments = json.loads(call["arguments"], object_pairs_hook=_unique_fields)
        native = json.loads(result["output"], object_pairs_hook=_unique_fields)
        if type(native) is not dict or type(arguments) is not dict or "operation_id" not in arguments:
            return False
        if set(native) == {"error"}:
            codes = (("invalid_arguments", "duplicate_operation") if call["name"] == "run_process"
                     else ("unknown_operation",))
            return any(native == _process_error(code) for code in codes)
        operation_id = arguments.pop("operation_id")
        _text(operation_id, "operation_id")
        if (native["state"] not in ("denied", "launch_failed", "cancelled_before_launch", "exited")
                or native["operation_id"] != operation_id or len(operation_id) > 128 or native["error"] is not None
                or type(native["cancellation_requested"]) is not bool
                or type(native["deadline_exceeded"]) is not bool
                or type(native["input_complete"]) is not bool
                or type(native["input_bytes_written"]) is not int or native["input_bytes_written"] < 0):
            return False
        observed = ProcessObservation(native["exit_code"], native["descendants_quiescent"],
                                      _capture_from_result(native["stdout"]),
                                      _capture_from_result(native["stderr"]),
                                      native["input_bytes_written"], native["input_complete"],
                                      native["deadline_exceeded"])
        if call["name"] == "run_process":
            ProcessWorld._validate_observation(observed, ProcessRequest(**arguments))
        if native["state"] != "exited":
            return (native["direct_child_exited"] is False and observed == ProcessObservation()
                    and (native["state"] != "cancelled_before_launch" or native["cancellation_requested"]))
        return (native["direct_child_exited"] is True
                and type(observed.exit_code) is int and ProcessWorld._settled(observed))
    except (KeyError, TypeError, ValueError, RecursionError):
        return False


def process_turn_observer(observations: ToolObservations) -> Callable[[dict], None]:
    """Adapt registry completion to native settlement for either turn runner.

    Pass the same caller-owned ToolObservations to the runner. A failed terminal
    preserves the serialization fact without discharging the attempted effect.
    """
    def observe(event: dict) -> None:
        if (event.get("phase") == "completed" and event.get("handler_started") is True
                and event["call"].get("name") in ("run_process", "cancel_process")
                and not _process_settled(event["call"], event.get("result"))):
            event = {**event, "phase": "failed", "registry_observation": deepcopy(event)}
        return observations(event)

    return observe


def _process_definitions(world):
    properties = {
        "operation_id": {"type": "string"}, "executable": {"type": "string"},
        "argv": {"type": "array", "items": {"type": "string"}}, "cwd": {"type": "string"},
        "environment_policy": {"type": "string", "enum": ["replace", "inherit"]},
        "environment": {"type": "object"}, "timeout_seconds": {"type": "number"},
        "stdin": {"type": "string"}, "max_input_bytes": {"type": "integer"},
        "max_stdout_bytes": {"type": "integer"}, "max_stderr_bytes": {"type": "integer"},
    }
    identity = {"operation_id": {"type": "string"}}

    def schema(fields):
        return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}

    return [
        ("run_process", "Run an explicitly authorized bounded executable and argv.", schema(properties), world.run_process),
        ("read_process", "Read a retained native process handle; never relaunch.", schema(identity), world.read_process),
        ("cancel_process", "Request termination; observe exit separately.", schema(identity), world.cancel_process),
    ]


def process_world_tool(world: ProcessWorld, *, binding: str) -> WorldTool:
    """Select an existing process owner for exact-grant dispatch, without launching."""
    from plaino.world_tools import WorldPreconditionError, WorldTool

    if not isinstance(world, ProcessWorld):
        raise TypeError("world must be a ProcessWorld")
    if type(binding) is not str or not binding.strip():
        raise ValueError("select a trusted process binding revision")

    def preflight(operation_id, **arguments):
        try:
            _text(operation_id, "operation_id")
            if len(operation_id) > 128:
                raise ValueError("operation_id exceeds 128 characters")
            ProcessRequest(**arguments)
        except (TypeError, ValueError) as error:
            raise WorldPreconditionError("invalid_arguments") from error

    name, description, parameters, execute = _process_definitions(world)[0]
    return WorldTool(name, description, parameters, "external", binding, preflight, execute,
                     settled=_process_settled)


def register_process_tools(registry: ToolRegistry, *, provider: ProcessProvider,
                           authorize: Callable[[ProcessRequest], bool]) -> ProcessWorld:
    """Atomically install explicit run/read/cancel tools without launching children."""
    world = ProcessWorld(provider, authorize=authorize)
    registry.register_many(_process_definitions(world))
    return world
