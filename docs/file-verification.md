# Verify a reviewed file snapshot

`plaino.file_verification.file_verification_tool(files, world, *, verifier, binding)`
selects one external `WorldTool`, named `verify_file`. The host supplies existing
`ScopedFiles` and `ProcessWorld` owners and an immutable `ProcessRequest` with empty
stdin, a replacement environment, timeout and input/output byte limits. The trusted
executable must consume stdin as **data**, not execute it or reopen the source path.
The helper installs no process provider, grants or turn owner. Construction and
tool presentation read no source and launch nothing. Ordinary CLI chat is unchanged.

For example, in a host that already owns `root` and `provider`:

```python
import sys
from plaino.file_tools import ScopedFiles
from plaino.file_verification import file_verification_tool
from plaino.process_tools import ProcessRequest, ProcessWorld

verifier = ProcessRequest(
    executable=sys.executable,
    argv=("-I", "-c", "import sys; data=sys.stdin.buffer.read(); assert data; print('checked')"),
    cwd=str(root), environment_policy="replace", environment={},
    timeout_seconds=10, stdin="", max_input_bytes=65536,
    max_stdout_bytes=1024, max_stderr_bytes=1024,
)
world = ProcessWorld(provider, authorize=lambda request: (
    request.executable == verifier.executable and request.argv == verifier.argv
    and request.cwd == verifier.cwd and request.environment_policy == "replace"
    and request.environment == verifier.environment
    and request.timeout_seconds == verifier.timeout_seconds
    and request.max_input_bytes == verifier.max_input_bytes
    and request.max_stdout_bytes == verifier.max_stdout_bytes
    and request.max_stderr_bytes == verifier.max_stderr_bytes
))
definition = file_verification_tool(ScopedFiles(root), world, verifier=verifier, binding="local-check-v1")
```

The example launch policy checks configuration; a real host must also recheck its
current authority/cancellation policy there. It receives the **captured** stdin.
Changing the live source then does not change that request. The host must trust
the executable and its implementation: this is not a sandbox, executable pin,
semantic proof or guarantee that the child actually interprets every delivered byte.

Select this definition through [WorldTools](world-tools.md), sharing one
`ToolObservations` with `DurableStreamingTurnRunner` and using `tools.bind_stream(runner)`.
Approve `tools.proposal("verify_file", {"operation_id": "verify-7", "path": "version.txt",
"revision": "sha256:<64 lowercase hex digits>"})` using an exact one-use `GrantStore`
grant. Obtain the whole-file revision from explicit prior inspection or search.
Only these three arguments are exposed; no command, environment, input text or
fallback path is model-controlled. The permission binds all three, plus the root,
root identity, file budgets, complete verifier configuration and trusted `binding`.
Change `binding` when provider or authorization policy changes; keep selected owners
and configuration immutable while in use.

After grant admission, inspection and a revision-checked complete `read_file`
capture must fit both file limits and the verifier's input limit. Stale, missing,
unsafe, invalid UTF-8 and oversized sources are refused without launching. A change
between inspection and capture also refuses. UTF-8 is re-encoded without newline
translation, preserving CRLF. The same `operation_id` reaches the existing process
owner and its launch-time authorization; the child never receives the source path
unless the host itself put one in its trusted configuration.

Output includes the approved path/revision, `input_bytes`, `verified`, `native` and
`error`; it does not copy stdin. The pin and byte count describe captured input when
`native` is present. A pre-capture refusal has zero input bytes and no native result.
This verifies a **snapshot**, not path stability after capture. Native output may
contain data printed by the trusted verifier, subject to its output budgets.

`verified` requires a settled zero exit, complete delivered input, complete stdout
and stderr, and no timeout or cancellation. A nonzero exit, truncated output or
incomplete input can settle an attempt but cannot report a successful check.
The definition's settlement hook projects the exact captured request and correlated
native output through `process_world_tool(...).settled`; it does not dispatch or
claim again. Its temporary projection is consumed at settlement, not a recovery
journal. Direct callers must invoke this hook too; serialized output is not proof.

Unknown launches and malformed outcomes retain failed dispatch diagnostics and an
unresolved original attempt. Reopen and inspect the original turn/admission first;
neither a spent grant nor native readback clears that fence. Use independent
readback plus the owning turn's explicit reconciliation contract before new work.
Do not relaunch under another operation ID to discover what happened.

Run `python -B -m pytest -q -s -W error -p no:cacheprovider tests/test_file_verification.py`
with `src` on `PYTHONPATH`. The installed tests use isolated wheel installation,
scripted loopback SSE, exact SQLite grants and real bounded Windows children, not a
live model. They change the path at launch authorization, check captured bytes and
continuation after reopen, and preserve an unresolved lost-acknowledgement database.
