# Compare search hits without returning the gap

Use `ScopedFiles.read_ranges(path, revision, ranges, max_bytes)` to read several
windows of one UTF-8 file. The host chooses the windows and their order. Search
is a separate acquisition: check that the hits refer to the same scoped path
and revision before combining them.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from plaino.file_tools import ScopedFiles, file_ranges_world_tool
from plaino.search_tools import ScopedSearch

with TemporaryDirectory() as directory:
    path = "version.txt"
    (Path(directory) / path).write_bytes(b"3.13\nPRIVATE\n3.14\n")
    search = ScopedSearch(directory)
    files = ScopedFiles(directory, max_read_bytes=8)
    hits = []
    for version in ("3.14", "3.13"):
        result = search.search_text(version, max_files=1, max_bytes=18, max_results=2)
        assert result["status"] == "complete"
        hit, = result["results"]
        hits.append(hit)
    assert hits[0]["source"] == hits[1]["source"]
    revision = hits[0]["source"]["revision"]
    ranges = [{"start": hit["start"], "end": hit["end"]} for hit in hits]
    evidence = files.read_ranges(path, revision, ranges, max_bytes=8)
    assert evidence["selected_bytes"] == 8
    print([window["text"] for window in evidence["ranges"]])
    assert files.read_ranges(path, revision, ranges, 7)["error"]["code"] == "read_too_large"
    tool = file_ranges_world_tool(files, binding="review-root-v1")
    assert tool.name == "read_ranges"
```

This prints `['3.14', '3.13']`. The result has `kind: "evidence"`, one
`source` (relative path, revision, encoding, byte and character counts), an
ordered `ranges` list and aggregate `selected_bytes`. Each window contains
`start`, `end`, literal `text` and its own `selected_bytes`.

Supply a list of 1 to 64 objects with exactly `start` and `end`. These are
integer Python character offsets, not byte positions or booleans:
`0 <= start <= end <= characters`. The end is exclusive. Empty windows cost
zero. Repeats and overlaps count in full each time. No sorting, merging,
context expansion, normalization or truncation occurs. The nonnegative integer
`max_bytes` covers selected UTF-8 text, not metadata or JSON overhead, and
cannot exceed `max_read_bytes`. An invalid last window or excess byte returns
only an error, never earlier windows. Cooperative cancellation raises
`CancellationRequested` on the direct API.

The [scoped file reader](file-tools.md) still reads and validates the **whole
file** locally once per admitted batch, subject to `max_source_bytes`. Unselected
text is not in the result, but file size, offsets and the whole-content hash
are disclosed. The `sha256:` revision covers all original bytes, including line
endings. A change even in a gap invalidates the pin. Identical bytes retain the
same revision; it is neither file identity nor permission to read.

## Offer one authorized read

Direct reads are host calls, not grant checks. To offer just this operation,
pass `tools=[tool]` to [WorldTools](world-tools.md) while the root is available.
Choose a new binding when the provider, root or limits change. The ordinary
`register_file_tools` catalogue remains `inspect_file` and `read_file`.

Approve `tools.proposal("read_ranges", arguments)` for the exact four arguments,
including list order. Presentation, proposal, argument preflight and grant
selection do not inspect file contents. A reordered request does not match or
consume the original grant. With `tools.bind_stream(runner)`, one admitted call
has one claim, one dispatch and one correlated result. The selected text may
enter both the turn journal and the provider continuation as evidence.

Only execution checks the current snapshot against the pin. A changed valid
source returns `stale_revision` without text; the committed one-use grant stays
spent. Nothing automatically retries the read. Search or inspect again, review
the new windows and authorize a new call if appropriate.
