# Reading a response event tail

Use `plaino.response_tail.read_response_tail` only with a provider that retains
numbered SSE events and guarantees gap-free replay **after** a cursor. The host
must verify current read authority and the original endpoint and account.
Supply a synchronous `open_tail(response_id, *, starting_after)` that performs
one authorized read, handles authentication, ID encoding, HTTP status, media
type and timeouts, and transfers a closeable iterable of bytes. The reader
closes it and any distinct closeable iterator on success or failure.

Serialize access to the session. Take a fresh, complete bounded recovery row;
a detached row cannot establish freshness. For example, given one interrupted
turn and its pinned IDs:

```python
import json
from plaino.event_output import EventOutputLimits
from plaino.response_tail import read_response_tail
from plaino.store import TurnStore

with TurnStore("tail.sqlite", read_only=True) as store:
    row, = store.recovery_page("release", limit=1, max_effects=3, max_bytes=100_000)["rows"]
tail = read_response_tail(
    row, session_id="release", turn_id=turn_id, effect_id=effect_id,
    open_tail=provider_specific_read_endpoint, limits=EventOutputLimits(max_events=500),
    max_stream_bytes=1_000_000,
)
for event in tail.events:
    if event.event_type == "response.output_text.delta":
        print(event.event.text, end="")
if tail.terminal is not None:
    observed = json.loads(tail.terminal.event.raw)["response"]
    print(observed["id"], observed["status"])
```

Before opening, plainO checks the initial no-tools chat (ordinary or prepared
text ending in user input), unknown model and publication, committed diagnostic,
and each retained occurrence against the turn, model effect, response and raw
prefix from `response.created` #0. One event adapter bounds prefix and suffix;
`max_stream_bytes` separately limits new SSE bytes. Only progress and assistant
text output are supported. Gaps, duplicates, conflicting identities and invalid
terminals raise rather than producing an answer. `cancellation` is cooperative:
it cannot interrupt blocking I/O or cancel remote work.

`ResponseTail.events` contains only new nonterminal occurrences, linked by
`event.reference`. EOF or `[DONE]` alone is incomplete. Only a separately
observed `response.completed` whose `response.incomplete_details` is null or
missing, with completed assistant text, sets `complete`. A completed terminal
that declares any non-null `incomplete_details` (for example a token cutoff,
`{}`, `false`, `0`, an empty string or `[]`) is a contradiction: readback
raises a payload-free `ValueError` ("completed response declares incomplete
details") and returns no partial tail, so the recovering host cannot mistake
a cutoff for a finished answer. A `response.incomplete` terminal carrying its
reason remains inspectable with `complete=False`.
Nothing resubmits, publishes, or settles either unknown effect. Continuation
requires separate evidence-backed reconciliation. Unnumbered streams may still
support JSON inspection. Loopback tests prove the protocol, not live retention.
