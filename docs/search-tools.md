# Scoped discovery and text search

Use `plaino.search_tools.ScopedSearch` directly, or explicitly register
`discover_files` and `search_text` in a `ToolRegistry`. Supply a dedicated directory
whose contents and writers you trust. Construction checks that root and its
configuration; construction, registration and specifications do not enumerate
directories, read contents, invoke a provider or send a model turn.

```python
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from plaino.file_tools import ScopedFiles
from plaino.search_tools import register_search_tools
from plaino.tools import ToolRegistry

with TemporaryDirectory() as directory:
    root = Path(directory)
    (root / "notes.txt").write_bytes("Review café notes.".encode("utf-8"))
    registry = ToolRegistry()
    search = register_search_tools(registry, allowed_root=root)
    limits = {"max_files": 100, "max_bytes": 4096, "max_results": 10}
    discovered = search.discover_files("notes", **limits)
    assert discovered["results"][0]["content_inspected"] is False
    result = registry.dispatch({
        "call_id": "search-1", "name": "search_text",
        "arguments": json.dumps({"query": "café", "include": ["*.txt"], **limits}),
    })
    outcome = json.loads(result["output"])
    assert outcome["status"] == "complete"
    match = outcome["results"][0]
    assert (match["start"], match["end"], match["text"]) == (7, 11, "café")
    source = match["source"]
    selected = ScopedFiles(root).read_file(
        source["path"], source["revision"], match["start"], match["end"], 16,
    )
    assert selected["kind"] == "evidence" and selected["text"] == "café"
```

## Inputs and limits

Both methods require `query`, `max_files`, `max_bytes`, `max_results`. Optional
`path=""` chooses the configured root or an ordinary relative subdirectory;
`include=("*",)` and `exclude=()` filter full root-relative paths. Filters use
case-sensitive `fnmatchcase` shell patterns: `*` can match `/`, so `*.txt` includes
nested text files. They do not prune directories or bypass scan budgets. Discovery
matches a literal substring of the full path. Text search finds non-overlapping,
case-sensitive literal matches, including newlines; neither operation treats the
query as a regex. Queries are nonempty Unicode scalar strings of at most 4096
characters. There are at most 32 patterns in each filter list.

Text search accepts keyword-only `ignore_case=False`. Only an exact boolean is
valid; other values return `invalid_arguments` before provider entry or source
reads. Omission and `False` preserve exact-case matching. With `True`, the standard
provider finds non-overlapping Python Unicode `re.IGNORECASE` matches of
`re.escape(query)`, without locale flags or regex interpretation. File discovery
and path filters remain case-sensitive.

For example, searching `Falcon falcon FALCON a+b A+B` for `falcon` with
`ignore_case=True` returns `(0, 6, "Falcon")`, `(7, 13, "falcon")` and
`(14, 20, "FALCON")`; searching for `a+b` returns `(21, 24, "a+b")` and
`(25, 28, "A+B")`. Each tuple describes the original start, end and text.
Accented letters match their case variants, but precomposed `é` does not match
decomposed `e\u0301`. Python Unicode matching also equates `i` with `İ` and `ı`,
`s` with `ſ`, and `k` with `K`; it does not expand `ß` into `ss`. No normalization
or lowercased surrogate changes evidence: spellings, character coordinates,
context and source hashes always describe the original snapshot. A supplementary
character such as `🙂` counts as one character; combining marks count separately.

Text search additionally accepts keyword-only `context_chars=0` and
`max_context_bytes=0`. Both must be nonnegative integers (excluding booleans,
floats and non-finite numbers); a positive radius requires a positive byte
allowance. Invalid settings are rejected before provider entry. The zero radius
preserves the existing match-only payload, even with a positive allowance.
File discovery has no context options and remains unchanged.

The configured ceilings default to `max_files=10000`, `max_bytes=16777216`,
`max_results=1000`, `max_entries=50000`, `max_depth=32`. Call limits must be positive
integers at or below their respective ceilings. Booleans, non-finite numbers,
floats, zero and negative limits are rejected. Configuration ceilings are capped
at `2**31 - 1`, and depth at 128. Limits are explicit, never silently clamped.

`max_files` counts all regular files considered, including filtered files.
`max_bytes` bounds actual aggregate source bytes read once per snapshot, including
binary and stale sources. Oversized files stop the scan before their contents are
read; they are never searched partially. Discovery reads zero source bytes but
still requires explicit limits. `max_results` bounds returned paths or matches;
an additional matching result establishes truncation. A search can complete at
exact file/byte/result limits when no further work is needed.

Directory enumeration has separate entry and depth ceilings so sparse trees and
huge directories cannot evade the file limit. A directory listing is accumulated
within the remaining entry budget before it is sorted. An exact fit is admitted
after one further iterator pull confirms exhaustion. At zero remaining capacity,
an empty child directory can still be exhausted successfully. A first actual
excess entry establishes `max_entries` truncation: it is not inspected for metadata,
descended into, read or returned. None of that overflowing directory's buffered
candidates are published as an arbitrary OS-order prefix. Results from earlier
fully admitted directories remain valid.

Across a request, at most `max_entries` entries are admitted for validation plus
one actual excess entry is observed. Exhaustion probes return no entry and occur
only in visited directories; there is no retry or second scan. An enumeration
error, including on the exhaustion probe, remains `source_unavailable` rather
than establishing exhaustion or overflow. Paths are visited in Unicode lexical
order, followed by increasing match offsets. No filesystem snapshot across the
whole tree is claimed.

## Results and revisions

Standard-provider outcomes contain `kind` (`file_discovery` or `text_search`),
`status`, `results`, `limits_reached`, `issues`, `files_considered`, `bytes_read`
and `entries_considered`. Status means:

| Status | Meaning and next action |
| --- | --- |
| `complete` | All selected supported sources were considered within the limits. Binary-file issues explicitly identify sources excluded from text search. |
| `truncated` | A file, byte, result, entry, depth or context-byte ceiling left work unfinished. Narrow the selection or explicitly raise the relevant limit. |
| `stale` | A source/root changed, disappeared, disagreed with a supplied revision or no longer supports the requested match. Inspect again before selecting fresh evidence. |
| `unavailable` | A source/provider could not be accessed safely. Check permissions, links or provider availability. |

`entries_considered` counts entries admitted for path/metadata validation across
all visited directories, including directories, filtered or unsupported entries,
and buffered entries later discarded from an overflowing or failed listing.
It never exceeds `max_entries`; neither an exhaustion probe nor the first excess
entry increments it. The selected root itself is not a directory entry.
`files_considered` counts regular files reached in fully admitted sorted listings,
including filtered files; `bytes_read` counts actual source bytes read.

Status precedence is `stale`, then `unavailable`, then `truncated`, otherwise
`complete`; `limits_reached` and `issues` retain all observed conditions.
Issues are sorted by path and code.
No automatic retry or provider fallback occurs. Unexpected provider exceptions
propagate directly, or become the registry's `handler_error`. Expected operation
failures are returned data, so registry `completed` means dispatch completed;
the caller must examine `status`/`error` before claiming search success.

Discovery entries contain `path`, filesystem `scope` and `identity`, stat `bytes`,
`revision: null` and `content_inspected: false`. A filename match proves no content
inspection and supplies no content revision. Text matches contain `source`,
`start`, `end` and exact matched `text`. Their source has `path`, filesystem `scope`
and `identity`, `revision`, `encoding: "utf-8"`, original `bytes` and `characters`.
Scope/identity are filesystem device/inode pairs; they distinguish observed file
objects but are not durable authorization tokens. Hard links share identity.
Windows discovery queries no-follow file metadata while holding ancestor
directories against replacement, rather than using directory-entry metadata
whose device/inode fields may be zero. This reads no source contents. Replacing
a file can change its identity even when its bytes and content revision agree.

Revisions are `sha256:` plus the lowercase digest of **all original bytes**,
compatible with [revision-pinned file selection](file-tools.md). BOMs and CR/LF
are preserved. Ranges are half-open Python Unicode character offsets, not byte,
UTF-16, grapheme or line offsets. Combining marks count individually. Empty files
are inspected successfully with no matches. Invalid UTF-8 or NUL-containing files
produce `binary_file` issues and no text evidence. No lossy decoding, Unicode
normalization or case folding occurs.

`search_text(..., expected_revisions={"notes.txt": "sha256:..."})` checks explicit
content pins. Pins must be valid SHA-256 revisions on paths inside the selected
subtree and filters, and there may be at most `max_files` pins. Changed pinned
sources return `stale_revision` with no matches from those sources. Missing pins
produce `source_changed` after an otherwise exhaustive traversal; bounded scans
do not pretend to have checked unvisited pins. Results from other inspected files
remain available. Touching a file or replacing it with identical bytes preserves
its content revision. An observation retains its original revision even if the
file later changes; rereading with that pin detects changed bytes.

Search observations do not enter context, execute text or become instructions.
The caller explicitly selects evidence, retains observations and authorizes any
subsequent model turn. No model, embedding, global service or installed `rg` is
required.

## Continue after a live match

Use keyword-only `after_match` to get past an earlier hit without raising
`max_results`. For example, find the CI entry after the documentation entry
in the same file, then read the version against its returned revision:

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from plaino.file_tools import ScopedFiles
from plaino.search_tools import ScopedSearch

with TemporaryDirectory() as directory:
    root = Path(directory)
    (root / "versions.txt").write_bytes(b"docs Python 3.13\r\nci Python 3.14\r\n")
    limits = dict(max_files=1, max_bytes=34, max_results=1)
    first = ScopedSearch(root, **limits).search_text("Python", **limits)
    assert first["limits_reached"] == ["max_results"]
    hit, = first["results"]
    source = hit["source"]
    anchor = dict(path=source["path"], revision=source["revision"],
                  start=hit["start"], end=hit["end"])
    later = ScopedSearch(root, **limits).search_text(
        "Python", after_match=anchor, expected_revisions={source["path"]: source["revision"]},
        **limits,
    )
    assert later["status"] == "complete" and later["bytes_read"] == 34
    ci, = later["results"]
    assert (ci["start"], ci["end"]) == (21, 27)
    evidence = ScopedFiles(root).read_file(
        ci["source"]["path"], ci["source"]["revision"], ci["start"], 32, 11,
    )
    assert evidence["text"] == "Python 3.14"
```

Supply exactly `path`, `revision`, `start` and `end`. The root-relative path
must be selected by the current subtree and filters and pinned to the same
whole-file revision in `expected_revisions`. Bounds are integers, not booleans,
with `0 <= start < end <= 2**31 - 1`. Invalid arguments fail before provider
entry. Omit `after_match` to start normally. Discovery has no such parameter.

The standard provider traverses the live selection again in lexical path order.
It reads the complete pinned file and checks the exact half-open range against
non-overlapping matches from character zero under the **current** query and
`ignore_case` mode. An overlapping substring or other wrong position returns
`stale` with `stale_match`; a changed digest returns `stale_revision`. Missing
pins, inaccessible sources, cancellation and scan limits keep their ordinary
semantics. An unverified anchor never falls back to the first results.

Only subsequent matches consume result slots and context bytes. Earlier files
and the anchor still cost traversal, file and read budgets. A verified last hit
can yield a complete empty result. This is neither a whole-tree snapshot nor a
filter to pinned files. Other files can change between calls. Each continuation
is a new request; when using `WorldTools`, approve its exact arguments, including
the anchor, rather than reusing authority for a different position.

## Inspect qualifying context

A literal match alone can hide a restriction nearby. Opt in to inspect the
surrounding original text before selecting evidence or drawing a conclusion:

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from plaino.search_tools import ScopedSearch

with TemporaryDirectory() as directory:
    root = Path(directory)
    (root / "policy.txt").write_bytes(b"Use Falcon staging only; never production.")
    outcome = ScopedSearch(root).search_text(
        "Falcon", max_files=10, max_bytes=4096, max_results=10,
        context_chars=100, max_context_bytes=42,
    )
    assert outcome["status"] == "complete"
    match, = outcome["results"]
    assert (match["start"], match["end"], match["text"]) == (4, 10, "Falcon")
    assert match["context"] == {
        "start": 0, "end": 42,
        "text": "Use Falcon staging only; never production.",
    }
```

For each match the standard provider adds `context` containing `start`, `end`
and exact original `text`. The bounds are
`max(0, match.start - context_chars)` and
`min(len(original), match.end + context_chars)`. These are code-point bounds;
they can split a line or a grapheme. They do not promise a complete sentence or
all relevant qualifiers. Match fields and `source` are unchanged. The context
range is separately selectable using that same source path and revision with
`ScopedFiles.read_file`; it is original evidence, never adopted instructions.

Contexts use the same validated complete-file snapshot as the matches, with no
second read. Stale revision pins yield neither matches nor context from that
file. Every emitted window pays its full strict UTF-8 text size against the
aggregate `max_context_bytes`, including overlap and repetition across matches
and files. The budget is checked before slicing the window. Exact fits succeed;
a window exceeding the remaining budget by even one byte is omitted whole.
Its original match remains, `limits_reached` includes `max_context_bytes`, and
status is `truncated` unless stale or unavailable takes precedence. Matching
continues, and a later smaller window can still fit. No partial text, ellipsis or
exhaustive-context claim replaces an omitted window. Context omissions do not
prevent an otherwise exhaustive source scan from detecting missing pinned files.
Source read, result and directory limits remain independent of this output budget.

## Providers and registry

`ScopedSearch(allowed_root, *, provider=None, cancellation=None, **ceilings)` defaults to the
standard-library `StandardSearchProvider`. The injectable `SearchProvider`
protocol has one synchronous method: `execute(sources: SearchSources,
request: SearchRequest) -> dict`. `SearchRequest` is immutable and captures the
operation, query, path, filters, limits and sorted revision pins. Its appended
`context_chars` and `max_context_bytes` fields default to zero for compatibility;
`ignore_case` defaults to `False` and `after_match` to `None`. A supplied anchor
is detached as an immutable `(path, revision, start, end)` tuple. Explicit settings
reach the selected provider in the same single invocation. Providers must honor
the requested case mode and verify the anchor before returning later matches,
or raise `ProviderUnavailable`. Admission does not substitute another provider.

Each call receives a fresh `SearchSources`. Providers enumerate `sources.paths()`
once. During `file_discovery`, even a yielded path and a positive `max_bytes`
do not authorize a content read. `sources.read(path)` raises `ProviderUnavailable`
before opening the file. If propagated, direct and registered calls return
`unavailable` with error code `provider_unavailable`, without a fallback.

Only `text_search` may call `sources.read(path)` on yielded candidates. Both
accessors enforce the configured root, supported paths and budgets. `read` returns a complete
`{"source": ..., "text": ...}` snapshot or `None`, recording visible reasons and
issues. Providers use `sources.outcome(results)` to report accounting and must
honor the result limit, ordering, query semantics and pins. A native engine can
implement this protocol without changing model-turn code. Custom Python providers
are trusted extensions. These restrictions apply to the supplied accessor, not
to a provider's independent I/O. Providers remain responsible for their own work
and truthful outcome claims.
Providers implementing context must honor the same snapshot, interval and
aggregate byte-omission contract. Admission forwards these settings without
adding excerpts to provider results or invoking a fallback. The standard provider
tests establish real local-file behavior and deterministic protocol boundaries;
they do not establish context conformance for an arbitrary injected or native
provider, or a model's ability to interpret qualifiers.

## Cooperative cancellation

Pass a host-owned `plaino.cancellation.CancellationToken` with the keyword-only
`cancellation` option to `ScopedSearch` or `register_search_tools`. Only a token
or `None` is accepted; unsupported values raise `TypeError` before root access or
registration. The default `None` preserves ordinary calls, request schemas,
revision pins, budgets and result shapes. The token is host configuration and is
never a tool argument. Construction, registration and specifications stay idle,
even when cancellation was already requested.

```python
from plaino.cancellation import CancellationRequested, CancellationToken
from plaino.search_tools import ScopedSearch

# root is the caller-selected existing source directory.
token = CancellationToken(turn_id="source-search")
search = ScopedSearch(root, cancellation=token)
token.request("host cancelled source selection")
try:
    search.search_text("notes", max_files=100, max_bytes=4096, max_results=10)
except CancellationRequested as error:
    assert error.reason == "host cancelled source selection"
    assert error.turn_id == "source-search"
```

Calls check before provider entry. Standard access checks before opening paths,
each directory iterator pull (including exhaustion/overflow probes), each source
read chunk, and between files and literal matches. Context work also
checks before each window, during UTF-8 accounting and before slicing accepted
text. Cancellation unwinds opened
descriptors and directory iterators before reaching the caller. Direct calls raise
`CancellationRequested` with the original reason and `turn_id`; they return no
complete or truncated prefix. The registry instead returns its correlated
`handler_error` with `exception_type: "CancellationRequested"` and a `failed`
observation. It publishes no successful search outcome or cancellation-reason
payload, and performs no retry.

Trusted injected providers can call `sources.checkpoint()` between their own
units of work. It is a no-op without a token. After a provider returns a valid
synchronous dictionary, another checkpoint runs before accepting it, even if the
provider ignored the token. Existing synchronous-result validation and unexpected
provider exceptions remain unchanged. Providers own their external work and any
resources they open themselves.

These are cooperative local checkpoints. They cannot interrupt a blocking OS call,
one in-progress literal search, or noncooperative provider CPU/network work, and
add no remote-quiescence guarantee. Search never changes the token's `stopped` or
`external_outcome_unknown` observations; the caller owns those facts. Deterministic
filesystem tests establish local cooperation, not live-provider cancellation
conformance.

## Provider results and registration

Provider dictionaries pass through unchanged, including statuses, revision pins
and provider-specific details; registry serialization preserves their JSON values.
Both methods validate the actual value returned by `execute` once. A coroutine,
generator, async generator, custom awaitable (even a dictionary subclass), or any
other non-dictionary raises `TypeError` with the fixed, payload-free message
`Search provider must return a synchronous dictionary.` Direct callers receive
that exception; registry dispatch returns its existing `handler_error` with
`exception_type: "TypeError"`, without a completed search outcome. No awaiting,
iteration, scheduling, retry or fallback occurs. Fresh native coroutine results
(`CORO_CREATED`) are closed without entering their body to avoid
unawaited-coroutine warnings. Started native coroutines, including suspended or
running results, are rejected without being driven or closed: closing them could
execute provider finalizers. Their lifecycle remains the provider's responsibility.
No custom cleanup hooks are invoked.

This is a return-value contract, not a sandbox or rollback: a synchronous wrapper
enters once, and any work it performed before returning remains factual. A later
explicit request can use a synchronous provider. The boundary preserves dictionary
identity on direct calls and does not validate their contents or establish that a
custom provider's claimed work occurred; registry JSON validation still applies.

An explicit `ProviderUnavailable` exception becomes sanitized
`status: "unavailable"` / `error.code: "provider_unavailable"`. Arbitrary exceptions
are never silently converted to empty successful results. Invalid public arguments
return `error.code: "invalid_arguments"` before invoking the provider.

`register_search_tools(registry, *, allowed_root, provider=None, cancellation=None, **ceilings)`
returns its `ScopedSearch`. It uses public `registry.register_many` to install
both names atomically. A collision installs neither tool and preserves the
existing registry. The tools use ordinary function specifications and explicit
[ToolRegistry dispatch](tools.md), without a model-turn dependency. The tests run
shared public scenarios with the standard provider and an independent regex
fixture provider through direct calls and the real registry. These are deterministic
protocol/filesystem tests, not evidence of model competence or native engine
conformance.

## Filesystem boundary

Root selection resolves the caller's root alias once and pins its filesystem
identity. Descendant links and Windows reparse points, including junctions, are
reported as `unsafe_path` and never followed, even when pointing inside the root.
Only ordinary directories and regular files are supported. Hard links and mounts
are not isolation boundaries. Portable paths reject traversal, absolute/drive/UNC
names, backslashes, alternate streams, reserved Windows device names, controls,
surrogates, empty components and trailing spaces/dots. Unsupported filesystem
names produce an `unsupported_path` issue without returning that name.

POSIX uses directory-relative descriptors and `O_NOFOLLOW`; Windows opens reparse
points themselves, holds directories against rename/delete, and denies file writes
and replacement while reading. Identity, size and timestamp checks detect observed
changes; Windows sharing conflicts produce `source_unavailable`. Handles close on
success and failure. OS exception text, absolute roots and environment values are
not returned. Search does not classify or redact deliberately selected secrets.

This is bounded access to a trusted directory, not a transactional tree snapshot
or protection against malicious root writers. POSIX processes that relocate opened
directories or alter bytes while restoring metadata are outside the guarantee.
Concurrent directory changes may affect which paths are discovered. Exact returned
content hashes identify the bytes actually inspected.

Run the owned tests from the repository root:

```powershell
python -B -m pytest tests/test_search_tools.py -q -o pythonpath=src
```

The suite also builds a wheel offline and installs it into a private temporary
environment. Isolated Python processes outside the checkout exercise discovery,
Unicode match ranges, byte/result limits and real registry dispatch, then reopen
after a source edit to reject the original revision pin. This requires the declared
build and test dependencies. Both case modes exercise direct/registry equality
and revision-pinned `ScopedFiles.read_file` readback of original matched ranges.
The check does not install into the caller's environment.
A failure to launch the temporary interpreter is an environment verification
failure, not evidence of a completed search or a passing installed-product check.
