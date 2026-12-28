# Named Responses SSE

By default, `plaino.streaming.iter_sse(chunks, event_type_from_name=False)`
ignores SSE `event:` fields and
returns JSON objects without requiring a `type`. If the provider puts the
Responses type in the frame name, select that profile at the byte boundary:

```python
from plaino.streaming import iter_sse

chunks = [b'event: response.created\r\n', b'data: {"response":{"id":"resp_read"}}\r\n\r\n']
event, = iter_sse(chunks, event_type_from_name=True)
assert event == {"type": "response.created", "response": {"id": "resp_read"}}
```

The option is keyword-only and must be an actual `bool`. It is checked before
the chunk reader is acquired. With it enabled, one nonblank `event:` field may
provide the top-level `type` when the JSON object has no `type`. A JSON type is
never rewritten: it must be a nonblank string and, when a name is present,
must match that name exactly. Repeated or conflicting discriminators, a blank
name, or a JSON object with neither source raises `ValueError` without
including the payload. Earlier events remain delivered.
The event name is reset at every SSE frame, including a frame with no `data`.
For example, `event: heartbeat` followed by a blank line emits nothing and
cannot supply a type for the next frame. An identical repeated `event:` field
in one frame is still an error.

All other parser behavior remains unchanged: split UTF-8 and line endings,
multiple `data` lines, comments, `[DONE]`, cancellation, byte limits, and
owned-reader cleanup use the same parser and lifecycle. The dictionaries
returned by `iter_sse` are normalized derived events; they are not a lossless
copy of the original SSE wire framing. Unknown event types pass through.
`[DONE]` ends decoding; it does not establish remote completion.

`event_type_from_name=True` is a host-selected input shape. It does not change
provider declarations, the built-in `ResponsesClient`, or tool authority. A
host's injected `stream(payload)` can yield from the decoder inside its HTTP
response context. `DurableStreamingTurnRunner` still owns continuation and
dispatch. A conflicting terminal record does not authorize a read; the
attempt remains unresolved on reopen and needs reconciliation before reentry.

From the repository root with test and wheel-build dependencies installed,
run `python -B -W error -m pytest -q -s -p no:cacheprovider tests/test_named_sse.py::test_named_sse_installed_tool_turn`.
This compares an installed host's two transports over scripted loopback HTTP,
not a live model service. It reads a pinned local file and retains the named
turn journal at `.state/atdd-named.sqlite`.
