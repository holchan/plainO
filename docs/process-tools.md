# Bounded process tools

`plaino.process_tools` runs explicitly dispatched executables through a caller-owned
`ProcessProvider`. It is independently usable without chat, a model, a workspace
product or a tool registry. Import, request construction, registration and tool
specification inspection launch nothing. The supplied `LocalProcessProvider` is a
Windows reference implementation using kernel Job Objects; construction on other
platforms fails explicitly. Another provider can implement the same contract.

This example runs a verification command, checks its actual exit observation and
reads its captured bytes. Run from the repository root with `src` on `PYTHONPATH`:

```python
import base64
import json
import sys
from tempfile import TemporaryDirectory

from plaino.process_tools import LocalProcessProvider, register_process_tools
from plaino.tools import ToolRegistry

with TemporaryDirectory() as directory, LocalProcessProvider() as provider:
    registry = ToolRegistry()
    world = register_process_tools(
        registry, provider=provider,
        # Example host policy: accept only this verification interpreter/code.
        # Production policy must load current host authority at this boundary.
        authorize=lambda request: (
            request.executable == sys.executable
            and request.argv == ("-I", "-c", "assert 6 * 7 == 42; print('verified')")
            and request.cwd == directory
            and request.environment_policy == "replace"
            and not request.environment
        ),
    )
    definitions = registry.specifications()  # no launch
    result = registry.dispatch({
        "call_id": "verification-call", "name": "run_process",
        "arguments": json.dumps({
            "operation_id": "verification-attempt", "executable": sys.executable,
            "argv": ["-I", "-c", "assert 6 * 7 == 42; print('verified')"],
            "cwd": directory, "environment_policy": "replace", "environment": {},
            "timeout_seconds": 5, "stdin": "", "max_input_bytes": 0,
            "max_stdout_bytes": 1024, "max_stderr_bytes": 1024,
        }),
    })
    observation = json.loads(result["output"])
    assert observation["state"] == "exited" and observation["exit_code"] == 0
    assert observation["descendants_quiescent"] is True
    assert base64.b64decode(observation["stdout"]["base64"]) == b"verified\r\n"
    assert world.read_process("verification-attempt")["exit_code"] == 0
```

## Process calls in turns

Registry completion means the handler returned serializable data, not that a
child stopped. Opt in to native settlement with one `ToolObservations` per
serialized registry/runner pair. Given a host-owned client, provider, current
authorization policy and open `TurnStore`:

```python
from plaino.process_tools import process_turn_observer, register_process_tools
from plaino.session import ToolObservations
from plaino.streaming_store import DurableStreamingTurnRunner
from plaino.tools import ToolRegistry

observations = ToolObservations()
registry = ToolRegistry(observe=process_turn_observer(observations))
world = register_process_tools(registry, provider=provider, authorize=authorize)
runner = DurableStreamingTurnRunner(client, store=store, tools=registry,
                                    tool_observations=observations)
```

`plaino.session.TurnRunner` accepts the same keywords. The adapter neither
dispatches nor changes the handler result. For an unsettled launch or cancellation
(`unknown`, `running`, malformed or mismatched result), it forwards one failed
handler-started terminal with the original `registry_observation`. The runner
retains that diagnostic separately, leaves the effect unknown and stops before
continuation or publication. A read-only lookup, known pre-launch refusal or
observed exit remains a completed dispatch. A nonzero exit is settled, not a
successful verification.

After reopening the database, inspect `--state FILE --state-status --durable-stream`
and `--state FILE --export-transcript FILE.jsonl` with the same `--session-id`.
Match the pending call to its operation ID (for example `check-1` to `verify-7`).
With the original world and provider still alive, use `world.read_process("verify-7")`
and check the exit, both EOFs, descendant quiescence and actual verification
output. Neither readback nor cancellation releases the turn. For an unpublished
stream, establish all pending outcomes, then explicitly call
`runner.reconcile(session_id, turn_id, evidence)` with the matching effect IDs,
readback, publication status and host decision. The runner records the host's
attestation; it cannot authenticate it. Send a new prompt, not a replay.

If the native handle is gone, use independent provider or external audit evidence
that identifies the original operation and establishes its outcome. A PID, elapsed
time or a new world's missing lookup is insufficient. Without adequate evidence,
keep the turn unresolved; do not launch another verifier.

## Inputs and authorization

`ProcessWorld(provider, *, authorize)` exposes `run_process`, `read_process` and
`cancel_process`. `register_process_tools(registry, *, provider, authorize)` returns
the world and installs these three names atomically using `register_many`.
Collisions install none. Provider lifetime belongs to the host; close it after
joining active callers. No global provider or implicit authorization is installed.

`run_process` requires every field shown above. The executable and working directory
must be absolute. `argv` contains arguments after the executable, preserving empty
strings, whitespace and metacharacters literally. No shell is inferred from text;
batch executables (`.cmd`/`.bat`) are rejected because Windows may invoke a shell
implicitly. To use a shell, explicitly choose its interpreter as `executable` and
provide its arguments. The host policy must authorize that interpreter and command.
Execution is trusted host access, not a sandbox for malicious programs.

`environment_policy="replace"` uses only supplied environment entries;
`"inherit"` explicitly inherits the host environment at launch and overlays supplied
entries. Names must be nonempty, contain no equals, and be distinct ignoring case.
No implicit PATH lookup, environment expansion or shell parsing occurs. Inherited
environment values are never returned by the API, but a child can print them.

`timeout_seconds` is a finite duration in `(0, 3600]`, converted to a monotonic
deadline immediately before launch. Once cancellation or timeout is observed, the
world requests provider cancellation and waits up to one additional second for
cleanup observations. Launch/readback/cancel must themselves be bounded provider
operations; this interface cannot preempt a blocking third-party provider method.
The local provider also enforces its deadline independently of world readback,
using an owned monitor that terminates the kernel job.
The OS process-creation call can also exceed the requested duration before a handle
exists. This is a wall-time and capture boundary, not a CPU/memory/network quota.

`stdin` is UTF-8 text; its encoded length must fit `max_input_bytes`. All three byte
budgets must be integers in `[0, 1048576]`. The provider drains both output streams
concurrently after the retention budget fills, discarding excess bytes. There are
at most 1024 arguments and 1024 environment entries, and at most 65536 UTF-8 bytes
across executable, cwd, arguments and supplied environment (including separators).
The Windows provider also checks native command/environment size and cwd before
creating a child. NULs and surrogate code points are rejected in all text inputs.

`ProcessRequest` validates the same request fields without execution and detaches
arguments/environment into immutable values. The host receives that snapshot in
`authorize(request)` immediately before launch. Only literal `True` permits the
attempt; exceptions or other return values deny it. Permission data in arguments
cannot override host policy. The host owns authentication, current grants and any
atomic consumption of one-use authority; see [tool-permissions.md](tool-permissions.md).
Keep secrets out of tool arguments, outputs and observations retained by the
[registry](tools.md); stdin/environment are ordinary caller-selected payloads.

Construction rejects statically recognizable coroutine, generator and
async-generator authorization implementations with the fixed
`TypeError("authorize must be a synchronous host callable")`, without invoking
the policy or provider. Ordinary `functools.partial` objects and transparent
subclasses are followed to the callable they invoke, including callable instances.
A partial subclass with its own or inherited `__call__` override is classified by
that override, rather than its stored function. A synchronous override can therefore
return `True` without entering a stored deferred function, or deliberately consume
a stored generator itself. Outer partials follow the callable they actually retain;
Python may flatten nested partials when constructing them.

Classification continues through partial-valued `__call__` implementations using
the same rules. Recognizable deferred callable objects (including coroutine-marked
objects) remain rejected before resolving their type's call implementation.
User-defined callable descriptors are also classified by their `__call__`
implementation, even when Python's inspection helpers label them as routines.
Effective `__call__` lookup uses static inspection without invoking descriptor
binding or call bodies during construction or registration. Built-in
`staticmethod` and `classmethod` descriptors are inspected through their stored
functions. An arbitrary descriptor's binding result cannot be predicted; the
runtime literal-`True` check still governs authorization.

A synchronous wrapper's result cannot be predicted by this inspection. At the
launch boundary the wrapper is invoked once; a returned coroutine, generator,
async generator or custom awaitable denies the attempt and is never scheduled or
iterated. Newly returned native coroutines and generators are closed without
entering their bodies; other deferred values remain unexecuted. Only literal
`True` authorizes launch, regardless of a result's truthiness. Denial retains the
operation ID, so another invocation with that ID cannot reevaluate authority or
launch; later deliberate work needs a fresh identity.

## Observations and recovery

Results contain stable `operation_id`, `state`, actual `exit_code` or null,
`direct_child_exited`, `descendants_quiescent` (true/false/null),
`cancellation_requested`, `deadline_exceeded`, `input_bytes_written` and
`input_complete`. Input completion means the bytes were written into the pipe,
not that the program consumed them. Each stdout/stderr capture contains exact
bytes as `base64`, retained and observed byte counts, `truncated`, `eof` and
`complete`. `truncated` means observed bytes exceeded retained bytes. `complete`
requires EOF and no truncation; an unfinished stream can be incomplete without
observed truncation. Base64 preserves binary output and byte budgets exactly.

States are `denied`, `cancelled_before_launch`, `launch_failed`, `running`, `exited`
or `unknown`. Cancellation observed during authorization prevents launch. `exited`
requires a direct exit code, observed descendant quiescence and EOF on both output
streams. Exit zero by itself does not establish successful verification of an
unobserved execution. Cancellation request, direct-child exit and all descendants
stopped remain separate facts. Cancellation does not undo external consequences.
The local provider stops any remaining descendants when the direct child exits.
`cancel_process` records the request and reconciles an unsettled handle before
requesting termination. Once exit, descendant quiescence and both output EOFs are
known, a late cancellation makes no provider cancellation call and preserves the
settled result. A provider rejecting redundant cancellation cannot erase that exit.

Invalid requests return `error.code="invalid_arguments"` before authorization or
launch. A denied request launches no child. An unavailable executable or rejected
native preflight returns `launch_failed` without inventing an exit code. Error
messages never echo OS/provider diagnostics or request payloads. Missing operation
IDs return `unknown_operation`; duplicates return `duplicate_operation` and cannot
launch again, even using a new registry call ID.

`ProcessProvider.launch(operation_id, request)` returns an opaque native handle.
`readback(handle)` returns `ProcessObservation` with `CapturedOutput` values;
`cancel(handle)` requests termination and `close()` releases provider ownership.
Observations also carry `deadline_exceeded` so a provider's own timeout remains
visible. Methods must be thread safe and promptly return. `LaunchFailure` guarantees no
admitted execution; `AmbiguousLaunch(handle=None)` represents uncertain acceptance
and can preserve a native reconciliation handle. Other launch exceptions are
conservatively unknown. Readback observations are validated against byte budgets
and factual types before publication. Regressing observations retain earlier
known facts and report unknown readback. Providers must enforce their own promised
resource bounds when an observation/transport fails.

After ambiguous acceptance/readback, the world returns `unknown` with a fixed
error category. It never retries launch. Call `read_process(operation_id)` to
reconcile the retained native handle, or `cancel_process(operation_id)` to request
termination; neither reconstructs a handle from a PID. Reconciliation can publish
later known exit/output facts. A cancellation request alone never produces an
`exited` result. Without a retained handle, completion stays unknown and requires
provider-specific external readback before any deliberate repeat.

The world retains IDs, handles and observations only in memory. It provides no
durable restart, PID reopening, automatic eviction, external-effect rollback or
exactly-once guarantee across new world instances. The host owns retention and
durable attempt/recovery records. A restarted local world cannot safely adopt an
old PID. The Windows job handle owns descendants: `CreateProcessW` creates the
suspended child inside a non-breakaway kill-on-close job using
`PROC_THREAD_ATTRIBUTE_JOB_LIST`. There is no interval between child creation and
job ownership. It is then resumed through its retained native process handle.
This requires Windows 10 or later with job-list startup attributes; unsupported
attributes or incompatible enclosing jobs fail launch without a fallback to
post-creation assignment. The private CPython Windows `Popen` adapter retains its
pipe and native-handle lifecycle while supplying the job-list and inherited-pipe
attributes at the native creation boundary.
Job active-process readback establishes quiescence, and
kernel handle closure on owner exit kills remaining descendants. No visible console
is requested. This does not reconcile files, remote services or other external
effects that a process already changed.

Startup cleanup also covers `BaseException`, including `KeyboardInterrupt` and
`SystemExit` caught by an embedding host. Before handle registration, the launch
frame closes the job, observes direct-child exit and releases its pipes and native
handles. After registration, the provider requests termination and retains the
handle for readback and `close()`. Host interruptions propagate to the caller;
they do not publish success or trigger a retry. Ordinary failures after possible
native creation remain ambiguous even when startup cleanup has run.

## Verification

Run in the configured Python environment on Windows:

```powershell
python -B -m pytest tests/test_process_tools.py -q -o pythonpath=src
```

Tests use real child processes and independent kernel handles for exit,
descendant cleanup and owner-crash evidence, including owner death after suspended
creation and before resume or monitor setup. They exercise nonzero/unavailable
execution, exact binary output, environment policy, literal argv, bounded
stdin/stdout/stderr, timeout, cancellation, unsupported atomic job assignment and
resume failure. Interrupted startup is exercised with a live host, real suspended
children, independent kernel exit witnesses and resource cleanup assertions before
registration and during resume. Fixture providers establish late-cancellation reconciliation, handle
substitution, admission and ambiguous readback behavior only; they establish no
real-model or remote-provider competence. The guide example and an installed wheel
in an isolated temporary target are exercised by tests.
