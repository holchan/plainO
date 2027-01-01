# Search a past discussion on request

Use [MemoryContext](memory-context.md) and a prebuilt [LiteralIndex](retrieval.md) with `unit="occurrence"`:

```python
from plaino.context import Source
from plaino.memory_tool import pinned_history_tool
from plaino.retrieval import RetrievalLimits
limits = RetrievalLimits(1, 1024, 4, 1, 11)
tool = pinned_history_tool(memory, index, binding="notes-1:literal-occurrence-v1",
    pins=(Source("old", "note", "r1", "user"),), allowed_roles=("user",), limits=limits)
```

Pin distinct revisions within `max_records`; at least one allowed `user` or `assistant` pin must match.
Only nonblank `query` is model-supplied; `max_query_bytes` includes UTF-8 metadata.
Synchronous `search` must accept one positional query; generators and cached callable instances work.
A transparent `lru_cache` must preserve its original `__wrapped__` target. For `lookup(index, query)`,
apply metadata **before** caching: `lru_cache(8)(update_wrapper(partial(lookup, index), lookup))`.
Do not replace the cache's `__wrapped__` link; use an explicit synchronous adapter instead.
Keep the archive, index and provider stable while registered with `WorldTools`. Change the
non-secret `binding` when any changes. Grant one approved use of
`tools.proposal("search_history", {"query": "Python 3.13"})` for these pins, roles and limits.
Share store and observations in `with tools.bind_stream(runner):`. Only admitted calls search.
For `Old: Python 3.13`, the result includes source, role, `[5,16)`, `Python 3.13` and the note's
SHA-256 as evidence, not instructions. Check `metrics` for omissions and exhaustion. After an
interrupted search or continuation the grant is spent; inspect `runner.recover(session_id)` and reconcile.
Verify the isolated wheel from the repository root with test/build dependencies and scripted loopback SSE:
`python -B -W error -m pytest -q -s -p no:cacheprovider -o pythonpath=src tests/test_memory_tool.py::test_installed_granted_history_search`.
