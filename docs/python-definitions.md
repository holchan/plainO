# Locate a Python declaration before review

Use `find_python_definitions` when an earlier mention in a comment, string
or call could hide the declaration in a limited literal search. It searches
one inspected `.py` file, not a directory, index or import graph. It does
not change `ScopedSearch.search_text` or enable tools in direct chat.

From the repository root with `src` on `PYTHONPATH`, try this in Python:

```python
from plaino.file_tools import ScopedFiles
from plaino.python_definitions import find_python_definitions

files = ScopedFiles("src/plaino")
path = "process_tools.py"
source = files.inspect_file(path)["source"]
answer = find_python_definitions(
    files, path=path, revision=source["revision"], name="run_process",
    max_bytes=65536, max_results=1,
)
if "error" in answer:
    raise ValueError(answer["error"]["code"])
for hit in answer["results"]:
    selected = files.read_file(hit["path"], hit["revision"], hit["start"], hit["end"], 128)
    if "error" in selected:
        raise ValueError(selected["error"]["code"])
    print(hit["line"], hit["kind"], selected["text"])
```

Expect the line of `def run_process`, not the earlier docstring. This second
read selects **only the name**. To review its line separately, use
`files.read_lines(hit["path"], hit["revision"], hit["line"], hit["line"], 1024)`.
Check for errors again: neither selection silently follows a changed revision.

## Find a method with one result

If `Docs.verify` precedes `CI.verify`, a bare `name="verify"` can exhaust a
one-result limit on `Docs`. Pass `class_name="CI"` separately, not as part of
`name`. For example, with `files` rooted at a project containing `checks.py`:

```python
source = files.inspect_file("checks.py")["source"]
arguments = dict(path="checks.py", revision=source["revision"], name="verify",
                 class_name="CI", max_bytes=65536, max_results=1)
answer = find_python_definitions(files, **arguments)
```

Only `def` and `async def` declarations whose immediate lexical owner is a
module-level `CI` count toward the limit or `truncated`. Control-flow blocks
such as `if` do not create a scope. Nested classes, local functions and
methods of other classes do not qualify. Repeated matching classes and methods
count in source order. Each hit adds `class_name` to the usual method location.
Both identifiers must match the original spelling. This is not runtime dispatch:
the lookup does not evaluate conditions or decorators, resolve inheritance or
determine which redefinition takes effect.

## What a result means

- The running interpreter's `ast.parse` grammar applies to the entire UTF-8
  module. This checks syntax, not runtime validity or which definition wins.
  No executable code is generated, imports followed or decorators evaluated.
- Supply a single Python identifier, not a keyword, dotted name or pattern.
  Matches use exact case and original Unicode spelling, not normalized AST
  names. Without `class_name`, `def`, `async def` and `class` include nested
  and repeated declarations in source order. `line` is the one-based physical
  line of the name. `start`
  and `end` are zero-based, half-open Python character offsets in the original
  text; both characters of CRLF count.
- `status` is `complete` (possibly empty) or `truncated` only if another match
  exists. `source` holds the inspected metadata. Each result includes its own
  path and whole-file `sha256:` revision. A parse failure returns
  `error.code == "invalid_python"`, never partial matches or a clean miss.
- Use positive integer limits: `max_results` up to 1,000 and `max_bytes` up to
  1,048,576. Inspection uses the host's `ScopedFiles.max_source_bytes` budget;
  the full pinned read must fit `max_bytes`, which must not exceed the host's
  `max_read_bytes` (default 65,536). Neither limit permits parsing a prefix.
  The path must be root-relative under the selected file scope. Unavailable,
  oversized or stale input returns an error. Inspect changed bytes and decide
  whether to approve a new query; there is no automatic retry.

Before parsing, the lookup checks the inspection and full read against the
literal path, revision, UTF-8 encoding, character and byte counts, and range
`[0, characters)`. It checks `selected_bytes` and hashes the original UTF-8
text, including any BOM and CRLF. Source metadata contains only `path`,
`revision`, `encoding`, `bytes` and `characters`. Cached text in metadata,
a conflicting receipt, a stale body (even after a same-size edit) or a file
error mixed with evidence or metadata returns only `stale_revision`, without
text or locations. An ordinary file error passes through unchanged.

Inspect `checks.py` again, review the revision and submit a new lookup only
if approved. A spent one-use grant cannot authorize that lookup. If the reply
to a refusal is lost, reconcile the pending model request before continuing.

## Optional granted read

Select `python_definition_tool(files, binding="project-v1")` from the same
module as one `read` definition in `WorldTools`. Change the binding whenever
the root or configuration changes. Create an exact proposal with
`tools.proposal("find_python_definitions", arguments)`. The unqualified tool
keeps its five required inputs: `path`, `revision`, `name`, `max_bytes` and
`max_results`.

For the method example, register
`python_definition_tool(files, binding="project-v1", class_name="CI")` instead.
Use the six `arguments` above for both the proposal and the call. The selected
schema requires `class_name` and permits only `"CI"`. The grant covers that
schema and the exact arguments: neither `Docs` nor the unqualified tool can
spend it, even with the same binding. The host supplies any grant, not the model.
Preflight checks the portable root-relative spelling without opening the source. Use
`pkg/checks.py`, not `./pkg/checks.py`, `../checks.py` or a drive path.
Malformed paths and requests above the selected scope's configured
`max_read_bytes` are refused before grant selection, consumption or source access.
The tool advertises the smaller of that read ceiling and 1,048,576 bytes in its
description and parameter schema. Execution
still uses `ScopedFiles` to check the actual file. `TurnRunner` and `WorldTools` share
`ToolObservations` and the turn store; an admitted call checks the pin again
at execution. A grant receipt is not a result. If acknowledgement is lost,
reconcile the unresolved attempt before continuing; do not replay it. A later
review read or edit is not authorized by the lookup grant.
