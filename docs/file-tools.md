# Scoped local file tools

Use `plaino.file_tools.register_file_tools` to explicitly add `inspect_file` and
`read_file` to a `plaino.tools.ToolRegistry`. The caller supplies an allowed root,
chooses what files to expose and authorizes each dispatch. Nothing is registered
globally. Registration checks the root and configuration, but does not read file
contents, list directories or execute proposed calls.

```python
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from plaino.file_tools import register_file_tools
from plaino.tools import ToolRegistry

with TemporaryDirectory() as directory:
    root = Path(directory)
    (root / "notes.txt").write_bytes("Aé🙂Z".encode("utf-8"))
    observations = []
    registry = ToolRegistry(observe=observations.append)
    files = register_file_tools(
        registry, allowed_root=root,
        max_source_bytes=1024, max_read_bytes=64,
    )
    definitions = registry.specifications()  # no file contents are read
    inspected = registry.dispatch({
        "call_id": "inspect-1", "name": "inspect_file",
        "arguments": json.dumps({"path": "notes.txt"}),
    })
    source = json.loads(inspected["output"])["source"]
    selected = registry.dispatch({
        "call_id": "read-1", "name": "read_file",
        "arguments": json.dumps({
            "path": "notes.txt", "revision": source["revision"],
            "start": 1, "end": 3, "max_bytes": 6,
        }),
    })
    evidence = json.loads(selected["output"])
    assert evidence["kind"] == "evidence"
    assert evidence["text"] == "é🙂"
    assert evidence["selected_bytes"] == 6
    assert [event["phase"] for event in observations] == [
        "attempted", "completed", "attempted", "completed",
    ]
```

## API and selection

`register_file_tools(registry, *, allowed_root, max_source_bytes=1048576,
max_read_bytes=65536, cancellation=None)` returns the `ScopedFiles` instance used
by the handlers.
Both limits must be positive integers. An invalid or missing root raises a
sanitized `ValueError`. The two fixed names must be available. Registration uses
one public `registry.register_many` batch: both tools become available together.
If either name collides, `ValueError` leaves the registry's definitions and
preexisting handlers unchanged. Configuration or definition validation failures
also install neither tool. Concurrent overlapping registrations have one complete
winner; specifications cannot expose a partially installed file-tool batch.
Registration performs no content reads, and handlers run only on explicit dispatch.

`ScopedFiles(allowed_root, *, max_source_bytes=1048576, max_read_bytes=65536,
cancellation=None)`
also works directly, with these methods returning JSON-compatible dictionaries:

| Method | Required arguments | Result |
| --- | --- | --- |
| `inspect_file` | `path` | `{"kind":"file_metadata","source":{...}}` |
| `read_file` | `path`, `revision`, `start`, `end`, `max_bytes` | `{"kind":"evidence","source":{...},"start":1,"end":3,"text":"é🙂","selected_bytes":6}` |
| `read_lines` | `path`, `revision`, `start_line`, `end_line`, `max_bytes` | Evidence with character offsets, requested line bounds and `total_lines` |

`source` contains the root-relative `path`, `revision`, `encoding: "utf-8"`,
original file `bytes` and decoded Unicode `characters`. A revision is
`sha256:` followed by the lowercase SHA-256 digest of **all original bytes**,
including any BOM and CR/LF. Touching a file leaves its content revision stable;
identical replacement bytes also have the same revision. This is content evidence,
not a file identity, authorization token, retained snapshot or historical lookup.

Inspection reads and validates the complete bounded file but returns no text.
Reading takes a new bounded snapshot, verifies the supplied revision, then returns
exactly the selected text. A changed revision returns `stale_revision`, without
the changed contents. Inspect again, reconsider the selection and dispatch with
a new call ID. Later changes cannot alter an already returned observation.

Offsets are half-open Python Unicode character indices: `0 <= start <= end <=
characters`. They are not UTF-8 byte, UTF-16 code-unit, grapheme or line indices.
Combining marks count separately. No newline conversion, BOM removal, replacement
decoding, trimming or implicit range expansion occurs. Empty selections and files
are supported. UTF-8 output size must fit the call's nonnegative `max_bytes`,
which must also be no greater than the configured `max_read_bytes`. Overflow is
an error, never partial/truncated output. The source limit bounds full-file work,
even for a small selection. Limits cover source and selected text bytes, excluding
JSON escapes and metadata; the registry caller owns protocol request/output limits.

After acquiring and strictly decoding the whole source, reading checks its
revision and range before counting the selection's UTF-8 bytes. Counting uses
chunks of at most 4,096 characters, within 64 KiB of live counting/encoding scratch
independent of selection length, and stops once the call's `max_bytes` is exceeded.
Selections no longer than one chunk count scalar widths without copying a slice.
A character-count lower bound rejects obvious overflow before slicing. The result
substring is created only after admission; a rejected selection allocates neither
its complete slice nor a complete encoded buffer. Full-source size, change and
UTF-8 checks still apply, including invalid encoding outside the selected range.

This scratch bound excludes original acquisition buffers and decoded source,
caller-owned storage, admitted result text, registry observations/output encoding
and total process memory. It does not avoid whole-source reading, decoding or
revision hashing, retain a source cache, or change the output limits above.

### Read a line window

`read_lines(path, revision, start_line, end_line, max_bytes)` uses one-based
inclusive line bounds. Both must be positive integers (booleans are rejected),
with `start_line <= end_line`. CRLF is one delimiter; lone CR and LF are also
delimiters. Every literal terminator stays in its line. Unicode U+2028 and other
characters remain ordinary content. A nonterminated last line is selectable;
a final terminator adds no phantom line, and an empty source has zero lines.
An empty source or an end beyond `total_lines` returns `invalid_range`, without
clamping. Malformed bounds return `invalid_arguments`; reversed bounds return
`invalid_range`. The revision and byte-limit rules above apply unchanged.

For original bytes decoding to `A\r\né🙂\né\rZ`, lines 2 through 3 return
`text: "é🙂\né\r"`, `start: 3`, `end: 9`, `selected_bytes: 11`,
`start_line: 2`, `end_line: 3`, and `total_lines: 4`. `source` is unchanged.
Pass those `start` and `end` offsets to `read_file` at the same revision to obtain
identical evidence text and source. A BOM remains an original character.

Line scanning checks cancellation between chunks of at most 4,096 characters,
with constant scratch space and no list of lines or copy of a rejected window.
It scans the complete decoded source to report `total_lines`, then uses the
existing selected-byte admission before slicing the result. The source is still
fully acquired, validated and hashed under `max_source_bytes`; invalid UTF-8
outside the requested lines remains `invalid_encoding`. Selection does not cache,
archive, adopt instructions, dispatch work or submit a provider request.

`register_file_tools` continues to register exactly `inspect_file` and `read_file`.
Hosts can explicitly opt in to line reads with the real registry:

```python
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from plaino.file_tools import register_file_tools
from plaino.tools import ToolRegistry

with TemporaryDirectory() as directory:
    root = Path(directory)
    (root / "notes.txt").write_bytes("A\r\né🙂\né\rZ".encode("utf-8"))
    registry = ToolRegistry()
    files = register_file_tools(registry, allowed_root=root)
    registry.register("read_lines", "Read revision-pinned source lines as evidence", {
        "type": "object", "properties": {
            "path": {"type": "string"}, "revision": {"type": "string"},
            "start_line": {"type": "integer"}, "end_line": {"type": "integer"},
            "max_bytes": {"type": "integer"},
        },
        "required": ["path", "revision", "start_line", "end_line", "max_bytes"],
        "additionalProperties": False,
    }, files.read_lines)
    source = files.inspect_file("notes.txt")["source"]
    output = registry.dispatch({
        "name": "read_lines", "call_id": "lines-1",
        "arguments": json.dumps({
            "path": "notes.txt", "revision": source["revision"],
            "start_line": 2, "end_line": 3, "max_bytes": 11,
        }),
    })
    assert output["type"] == "function_call_output" and output["call_id"] == "lines-1"
    evidence = json.loads(output["output"])
    assert evidence["text"] == "é🙂\né\r" and evidence["total_lines"] == 4
    assert files.read_file("notes.txt", source["revision"], 3, 9, 11)["text"] == evidence["text"]
```

## Cooperative cancellation

Both configuration APIs accept an optional caller-owned
`plaino.cancellation.CancellationToken`. Any other value raises
`TypeError("cancellation must be a CancellationToken or None")` before root
resolution/stat or registry registration. Construction, registration and
specifications never checkpoint or change the token, even if already requested.
With `None`, tool definitions, method arguments, outputs and file errors are
unchanged. The token is configuration, not an advertised tool argument.

```python
from plaino.cancellation import CancellationRequested, CancellationToken
from plaino.file_tools import ScopedFiles

token = CancellationToken(turn_id="selected-read")
files = ScopedFiles(root, cancellation=token)  # an existing allowed directory
token.request("stop selected acquisition")
try:
    files.inspect_file("notes.txt")
except CancellationRequested as error:
    assert error.reason == "stop selected acquisition"
    assert error.turn_id == "selected-read"
```

After argument validation, handlers checkpoint before opening the root, before
acquiring each descendant component, before each source `os.read`, after source
acquisition before decoding, before hashing, between line-scan and selection-count
chunks of at most 4,096 characters, and before returning metadata or evidence. A request
already present on a valid call raises before any acquisition handle opens or
contents are read. Once a checkpoint observes cancellation, no metadata, partial
text or completed evidence is returned; all acquired handles close during
unwinding, including on Windows where open handles deny replacement.

Direct methods propagate `CancellationRequested` with the literal first reason
and `turn_id`. For registered tools, pass the same token to
`register_file_tools(..., cancellation=token)`. Explicit dispatch instead returns
the registry's correlated `function_call_output` with the original `call_id`,
`handler_error` and `exception_type: "CancellationRequested"`. Observations are
`attempted` then `failed`, with no `completed` evidence observation. The call ID
remains consumed. Neither API retries, resets the token, records `mark_stopped`,
nor creates another execution owner. Use a new uncancelled scope and, through
the registry, a new call ID for deliberate subsequent acquisition.

Cancellation is cooperative: a single blocking native read, whole-source decode
or hash already in progress is not preempted. A request may race with a return
after the final checkpoint. This capability establishes no remote-stop fact;
the caller owns any independent stop observations or effect reconciliation.

## Paths and operating-system boundary

Paths are exact, nonempty root-relative names using `/` between components. There
is no globbing, environment/home expansion, directory listing, recursive scan,
search, subprocess, file mutation or network API. Reject absolute/drive/UNC paths,
`.`/`..`, empty components, backslashes, control characters, Windows reserved
device names, alternate streams, trailing spaces/dots and Windows punctuation.
This portable subset deliberately rejects some valid POSIX names.

Caller-supplied relative paths must contain only Unicode scalar values. All
direct `ScopedFiles` methods reject any surrogate code point (`U+D800` through
`U+DFFF`), including adjacent high/low code units, before opening the root,
statting a descendant or reading contents. They return
`{"error":{"code":"invalid_path","message":"Use a root-relative path with forward slashes."}}`
without echoing the supplied path. Code units are never combined, replaced or
normalized. Path validation precedes read selection validation; the registry's
argument admission is an additional independent boundary.

Valid supplementary characters and combining sequences in directory and leaf
names keep their exact spelling in source metadata. No Unicode normalization
occurs. A literal ASCII name such as `notes-uD800.txt` remains ordinary text.
Revisions still hash all original file bytes, and selections retain Python
character offsets.

The caller's root is resolved once at configuration, making any root alias an
explicit caller choice. Its filesystem identity is checked on each operation;
replacing the root requires a new `ScopedFiles`. Descendant symlinks (even those
pointing inside the root) and Windows reparse points, including junctions, are
rejected. Only regular files reached through ordinary directories are supported.

On POSIX, directory-relative descriptors and `O_NOFOLLOW` prevent path-component
swaps from following links. Size, timestamps and identity are checked across the
read and the final named entry. On Windows, `CreateFileW` opens reparse points
without following them; directory handles prevent rename/delete and the file
handle denies writers and replacement while bytes are read. A sharing conflict
is visible as `file_unavailable`. Handles close on success and failure.

These tools are not a sandbox against malicious processes with write access to
the root. POSIX does not provide a transactional snapshot: a writer capable of
altering content while restoring metadata, or relocating opened directories, is
outside the guarantee. Hard links, mounts and ordinary files containing secrets
cannot be distinguished by pathname containment. Expose a dedicated root whose
contents and writers the caller trusts. Select an explicit safe file; there is no
credential-name classifier or redaction of deliberately requested text. Environment
values, absolute resolved paths and raw OS exception messages are not returned.

## Failures and observations

File failures return `{"error":{"code":"...","message":"..."}}` without
file contents or absolute root paths. Codes are:

| Code | Action |
| --- | --- |
| `invalid_path` | Choose an ordinary relative path in the supported subset. |
| `unsafe_path` | Select a regular source without symlinks or reparse points. |
| `not_regular_file` | Select a regular file through ordinary directories. |
| `not_found` | Choose an existing file. |
| `file_unavailable` | Check permissions, sharing conflicts and path safety. |
| `source_too_large` | Select a smaller source or explicitly configure a higher source budget. |
| `invalid_encoding` | Supply a UTF-8 source; no lossy decoding is performed. |
| `source_changed` | Inspect again, or reconfigure if the allowed root was replaced. |
| `stale_revision` | Inspect again and choose a range in the new revision. |
| `invalid_arguments` / `invalid_range` | Correct the revision, offsets or integer limits. |
| `read_too_large` | Select fewer UTF-8 bytes within the configured limit. |

Through the registry, malformed/schema-invalid arguments fail before handler
entry with the registry's `invalid_arguments`. Expected file errors are handler
**data**: the registry terminal phase is `completed`, and consumers must inspect
the output's `error` field. It means the file operation returned an error, not that
text was read successfully. Unexpected handler exceptions remain registry
`handler_error` failures. [Tool dispatch](tools.md) defines call-ID consumption,
observer failures and caller-owned retention; these tools add no retry/replay loop.

The caller decides whether to retain observations or publish selected text into a
model turn. Text is labelled evidence and never becomes governing instructions,
executes commands or enters context automatically. A caller can explicitly wrap
returned text in `plaino.context.Record` with a `Source` whose role is `file`, then
select passages for `assemble(..., selected=...)`. No context scope or instruction
authority is granted by a path, revision or file contents.
