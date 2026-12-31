# Reading a response event tail

Use `plaino.response_tail.read_response_tail` only with a provider that retains
numbered SSE events and guarantees gap-free replay **after** a cursor. The host
must verify current read authority and the original endpoint and account.
Supply a synchronous `open_tail(response_id, *, starting_after)` that performs
one authorized read, handles authentication, ID encoding, HTTP status, media
type and timeouts, and transfers a closeable iterable of bytes. The reader
closes it and any distinct closeable iterator on success or failure.
Each release is attempted once. An admission failure remains the primary error
if cleanup also fails, with the cleanup failure chained as its cause. A cleanup
failure on its own propagates; no tail is returned in either case.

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
if tail.complete:
    observed = json.loads(tail.terminal.event.raw)["response"]
    for message in observed["output"]:
        for part in message["content"]:
            print(part["text"], end="")
```

Before opening, plainO checks the initial no-tools chat (ordinary or prepared
text ending in user input), unknown model and publication, committed diagnostic,
and each retained occurrence against the turn, model effect, response and raw
prefix. This request has no parent. Every `response.previous_response_id` must
be absent or null. A conflict in the prefix prevents the read; a conflict in
the suffix closes the reader and raises `ValueError` ("response tail parent
mismatch") without returning any of the tail. After checking the sequence,
the reader checks the parent before interpreting the response output.

`response.created` must be the first local event. Its wire number comes from
the saved `NumberedStreamingTurnLimits.first_sequence`, or zero for ordinary
`StreamingTurnLimits`. The reader never guesses an offset from the events.
For example, after creation #7 and preview `Python ` #8, the opener receives
`starting_after=8`. The new delta `3.14` #9 and terminal #10 have local
`input_index` values 2 and 3 and sources `events/2` and `events/3`.
`event.reference.sequence` preserves 9 and 10. Read the answer `Python 3.14`
from the terminal, not by joining previews.

Before opening, the reader checks the prefix against the recorded stream
limits, including event and output counts, raw and output characters, and
JSON structure. These limits apply only to the saved evidence. The caller's
`EventOutputLimits` cover the prefix and suffix together, without resetting
the counters at the cursor. `max_stream_bytes` limits only new SSE bytes.

Only progress and assistant text output are supported. Gaps, duplicates,
conflicting identities and invalid terminals raise rather than producing an
answer. `cancellation` is cooperative: it cannot interrupt blocking I/O or
cancel remote work.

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
