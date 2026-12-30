# Search only reviewed file revisions

Choose `PinnedSearchProvider` when the revision map must also be the **entire
content-read set**. With the [standard provider](search-tools.md), pins check
individual files but other files can still match and consume the byte budget.

```python
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from plaino.pinned_search import PinnedSearchProvider
from plaino.search_tools import ScopedSearch

reviewed = b"Python 3.14\n"
pins = {"version.txt": "sha256:" + sha256(reviewed).hexdigest()}
with TemporaryDirectory() as directory:
    root = Path(directory)
    (root / "draft.txt").write_bytes(b"Python 3.13\n")
    (root / "version.txt").write_bytes(reviewed)
    search = ScopedSearch(root, provider=PinnedSearchProvider())
    outcome = search.search_text(
        "Python", max_files=2, max_bytes=12, max_results=4,
        expected_revisions=pins, context_chars=6, max_context_bytes=12,
    )
    assert outcome["status"] == "complete" and outcome["bytes_read"] == 12
    hit, = outcome["results"]
    assert hit["source"]["path"] == "version.txt"
    assert hit["context"]["text"] == "Python 3.14\n"
```

Use a trusted directory and pins from the review, not hashes recomputed from
whatever happens to be on disk at search time. Keys are literal root-relative
paths, including brackets. The usual subtree and glob filters must admit every
pin. An empty or omitted map and `discover_files` return `error.code` of
`pinned_text_required` before enumeration. Use a separate default `ScopedSearch`
for discovery.

## What a result proves

One bounded metadata traversal still counts unselected files and entries.
Only pinned files can spend source bytes. Verification reads the current bytes
of a selected file, even if they turn out to be stale or binary. The standard
literal matcher preserves original Unicode ranges, case behavior, context,
ordering, filesystem identities and revisions. Each snapshot is checked at its
own read; the set is not a simultaneous filesystem snapshot.

`complete` covers the pinned set, not the whole tree. For example, a sibling
`.venv` junction stays visible as an `unsafe_path` issue and counts toward
the entry limit. It does not block matches if every pin was verified, no
limit intervened and every issue names an unsafe path that is neither a pin
nor an ancestor of one. The standard provider still reports `unavailable`.

Timing matters: a directory listing reports links before any pin below that
directory is read. A later `unsafe_path` can name the directory being reopened
even when the unsafe component is a shared ancestor. Such a warning blocks
the result. If no pin is below the warning's parent, only warnings observed
before the first verified file are eligible.

Links are never followed. If a pin names a link or lies beneath one, no
matches are released, even from other verified files. Review the intended
regular file under an approved root and request a new search with its explicit
path and revision. Recheck authorization and revision for any later read or edit.

Only `complete` releases matches. Check `status` before interpreting an empty
list as no matches. A changed or provably missing pin is `stale`; a matching
revision that is not text reports `binary_file` and cannot complete. A scan
cutoff cannot prove a pin absent. `stale`, `unavailable` and `truncated` keep
accounting, `issues` and `limits_reached`, but withhold all matches and context,
including when a result or context limit is exceeded. Review the reasons before
making a new explicit request. There is no automatic retry or fallback.

## Authorize just the read

Pass `provider=PinnedSearchProvider()` to `register_search_tools`. It registers
both names; expose only the `search_text` specification and the returned
search object's `search_text` handler as a [read WorldTool](world-tools.md).
Bind the resolved root, its identity and provider policy version. Approve the
exact arguments, including pins and limits. A consumed grant records admission,
not a successful match or permission to edit.

With build and test dependencies installed and `src` on `PYTHONPATH`, run
`python -B -W error -m pytest -q -s -p no:cacheprovider tests/test_pinned_search.py`
from the checkout. The isolated wheel example uses real files, a scripted
loopback Responses peer and a reopened SQLite store, not a live model.
