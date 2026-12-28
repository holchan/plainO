# Read one pinned JSON value

Given `workspace/settings.json` containing
`{"production":{"python":"3.13"},"staging":{"python":"3.14"}}`, a trusted
host can select the staging token without sending the document to a model:

```python
from plaino.file_tools import ScopedFiles
from plaino.json_value import JsonValueLimits, read_json_value, read_json_value_tool

limits = JsonValueLimits()
files = ScopedFiles("workspace", max_source_bytes=limits.max_source_bytes,
                    max_read_bytes=limits.max_source_bytes)
metadata = files.inspect_file("settings.json")["source"]
arguments = {"path": "settings.json", "revision": metadata["revision"],
             "pointer": "/staging/python"}
selected = read_json_value(files, **arguments, limits=limits)
if "error" in selected:
    raise ValueError(selected["error"]["code"])
print(selected["text"], selected["value"])  # "3.14" 3.14
```

Success contains only `path`, `revision`, `pointer`, the exact original
`text`, zero-based half-open `start` and `end` character offsets and the
decoded scalar `value`. To check the token independently, slice
`path.read_bytes().decode("utf-8")[start:end]` on the same revision. This
preserves CRLF, string quotes, escapes and number spelling. Decoded numbers
use Python's JSON integer and float conversions, not exact decimal arithmetic.

Use RFC 6901 string pointers, not URI fragments. `""` addresses the root;
`/` addresses an empty member name. `/a~1b/~0key/0` takes the first element
of `~key` under `a/b`. Arrays accept only `0` or ASCII decimal integers
without leading zeros. JSON `null` gives `value=None`; a missing location
returns `error.code` of `not_found`.

## Limits and refusals

Even `ScopedFiles.inspect_file` reads and decodes the whole source. Both the
direct reader and tool constructor raise `ValueError` before inspection if
`ScopedFiles.max_source_bytes` (constructor argument, default 1 MiB) exceeds
the JSON limit (default 65,536 bytes), even for a small file. Set the file
budget as shown above or use a stricter one. An oversized file then returns
`source_too_large` before decoding. The whole file must also fit
`max_read_bytes`. The actual read checks the original revision again; a
replacement cannot silently change the pin. A stale source needs new review.

`JsonValueLimits` counts depth from zero at the root (default 64, maximum
128), every value including containers but not object keys (10,000 by
default), and original token bytes including quotes (4,096 by default).
The complete document must validate before success, even after a match.
Malformed JSON or pointers, non-scalar Unicode, duplicate decoded member
names, nonfinite numbers, selected containers, invalid indices and budget
overruns return `{"error": {"code": ..., "message": ...}}`, not excerpts or
partial results. Invalid host limit configuration raises `ValueError`.

## Grant one location

Direct Python reads are trusted host operations. For a model turn, register
`read_json_value_tool(files, binding="workspace-settings-v1", limits=limits)`
with [WorldTools](world-tools.md) instead of exposing a file-wide tool. Change
the binding when the root, provider or policy changes. Registration and
argument preflight do not open files. Use the approved `arguments` above,
not a model-selected replacement, when issuing a one-use grant:

```python
from plaino.tool_permissions import grant_permission

proposal = world.proposal("read_json_value", arguments)
grants.create(grant_permission(proposal, source="user", user_event_id=approval_id,
                               grant_id="once", now=now, expires_at=now + 60, one_use=True))
with world.bind_stream(runner):
    result = runner.run("settings", "Read staging Python only", model=model)
```

The host supplies the authenticated approval, clock, model and grant selection.
The durable runner and `world` share the same store and observations. Changing
path, revision or pointer cannot spend this grant. Admission consumes it before
file access, so a stale or invalid document can still cost one use. Reopening
is not renewed permission; reconcile unknown effects rather than retrying.

Run `python -B -m pytest -q -s -W error -p no:cacheprovider tests/test_json_value.py`
with `src` on `PYTHONPATH` and the build/test dependencies installed. The
installed example uses a fresh wheel and scripted loopback SSE, not a live
provider. It prints the verified value from the tool receipt and retains the
synthetic turn at `.state/setting.sqlite` inside pytest's isolated `tmp_path`;
it does not read or replace state from the process working directory.
