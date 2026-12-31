# Check a reviewed read before selecting a grant

`plaino.read_continuation.measure_read_continuation` purely forecasts ResponsesClient POST two, after parent/call identifiers and before WorldTools claims. It acquires nothing and performs no network, journal, permission or progression work. Retain an authorized native ScopedFiles.read_file review and its original max_bytes allowance. Use the same root/binding; execution must return a fresh native read, never the preview. Reviewed evidence proves neither currentness nor authority.
Serialize the session and use its store, token, ToolObservations and active bounded recovery row. For returning sessions, use the pre-submission after_id cursor or locate the active turn in bounded pages. In select_grant:
```python
from plaino.read_continuation import measure_read_continuation
row, = store.recovery_page("ci", after_id=cursor, limit=1, max_effects=3, max_bytes=64000)["rows"]
pending, = [effect for effect in row["effects"] if effect["call_id"] == call["call_id"]]
fit = measure_read_continuation(
    row, session_id="ci", turn_id=row["turn_id"], effect_id=pending["effect_id"], call=call,
    reviewed=reviewed, reviewed_max_bytes=reviewed_allowance, max_post_bytes=1024)
```
Catch ValueError or a false refusal_fits: request the CancellationToken and return None. Otherwise return the independently selected exact GrantSelection only when success_fits; return None to withhold before claim. Pass selector/token to WorldTools; use cancel=token with TurnRunner, or cancellation=token inside `with tools.bind_stream(runner):` for durable SSE. None alone sends no_grant, not cancellation.
The frozen decision retains session/turn/effect/call/parent identities, stream mode, limit, inclusive fit flags and byte counts. It counts the complete UTF-8 body: spaces, escaping, nested registry string, model, instructions and any tools sent; not headers, tokens or first-request planning.

## Choose the answer request

By default the forecast includes repeated tool definitions, even with `max_tool_rounds=1`.
For a parent-retaining endpoint that accepts results without definitions, construct
one [AnswerContinuation](answer-continuation.md) around your `ResponsesClient`:

```python
from plaino.answer_continuation import AnswerContinuation
from plaino.providers import ProviderCapabilities

answer = AnswerContinuation(client, capabilities=ProviderCapabilities(
    message_roles={"user", "assistant"}, instructions=True, function_calls=True, streaming=True))
```

Pass `presentation=answer` to `measure_read_continuation` in the selector above.
Pass **the same instance** as the client to `TurnRunner` or `DurableStreamingTurnRunner`
and run with `max_tool_rounds=1`. The host owns this pairing and the one-round
limit: only the durable stream proposal records the limit for verification.
Measurement neither selects a provider nor submits a request. After checking the recorded evidence,
it previews both success and `no_grant` with `answer.validate_request` in the
recorded mode. Only the second POST omits tools. Both canonical attempts retain
the definitions. Unsupported presentations or failed previews raise `ValueError`;
there is no fallback.

## Keep the selected stream policy

The calculator reconstructs the complete saved `StreamingTurnLimits` or
`NumberedStreamingTurnLimits` snapshot. It does not replace missing ceilings with
defaults or discard `first_sequence`. A host that selects numbered streams can
compose the same answer presentation and selector with the existing runner:

```python
from plaino.streaming_store import DurableStreamingTurnRunner
from plaino.streaming_turn import NumberedStreamingTurnLimits

runner = DurableStreamingTurnRunner(
    answer, store, tools=tools, limits=NumberedStreamingTurnLimits(first_sequence=7))
```

Use the selector's `presentation=answer`, `tools.bind_stream(runner)` and
`max_tool_rounds=1` as above. Each response must number every occurrence from 7,
including progress, unknown metadata and the terminal. Zero is also a valid
origin. During measurement each number must be a non-bool integer exactly equal
to the saved origin plus its event index. Missing, duplicate, regressing or
gapped numbers and malformed limits raise a content-free `ValueError` before
sizing. Event count, raw/event text, output count/text, depth and node ceilings
still apply. Ordinary limits do not opt into sequence enforcement.

## Evidence and recovery

Only one pending read and one completed call in the preceding observed Responses round are supported. Literal arguments, path, SHA-256, range, UTF-8 size and allowance must match. Prepared submissions require schema, project/session/revision binding and exact model/input/instructions correspondence. Every recorded tool must be a complete, uniquely named WorldTools definition, even when omitted on the wire.
SSE finalized declarations must match terminal output under recorded raw-event, output-event and output-text character bounds. Exceeding an output budget raises ValueError before sizing; incomplete previews are not finalized. The live publication marker is not a competing unknown. Invalid/unsupported evidence raises ValueError, including malformed paths and wire-distinct numbers ([64] versus [64.0]).
Only a fit may reach ordinary exact grant selection. WorldTools/ScopedFiles still enforce authority/revision; other refusals can spend a grant without stale disclosure. Never truncate, shorten the selection, reuse approval or predict other outcomes from a fit.
Cancellation observes a correlated cancelled read without claim/POST two. JSON reopens proposed without unknowns; durable SSE retains unknown publication and next-model effects, not an unknown read. A lost admitted reply retains the observed read/receipt and unknown second-model effect: reconcile, never replay. Measurement never observes or settles anything.
Inspect `python -B -m plaino.cli --state ci.db --session-id ci --state-status` (add --durable-stream for SSE).
Run `python -B -W error -m pytest -q -s -p no:cacheprovider tests/test_read_continuation.py`.
Installed hosts use scripted loopback peers, not live models. For the same 144-byte
`ci.toml` review, the first POST is 533 bytes for JSON or 532 for SSE. At a
1,024-byte cap the answer presentation returns `Python 3.14` with one grant claim;
the default withholds the grant. Forecasts for POST two in bytes:

| Presentation | JSON success / no_grant | SSE success / no_grant |
| --- | ---: | ---: |
| Default | 1037 / 687 | 1036 / 686 |
| `presentation=answer` | 638 / 288 | 637 / 287 |

Exactly 638 JSON or 637 SSE bytes suffice. One byte less sends only the refusal
after the initial request and leaves the grant usable. A longer parent ID can
put even the refusal over budget; cancel before claiming in that case.
Separately approved [0,16) reads fit the default presentation at 875/874 bytes.
These are fixture measurements, not service limits or merged-tree installed qualification. Output-budget regressions require valid exact-boundary controls and rejection one below, without mutating supplied evidence during measurement.

The numbered installed scenarios use the same 144-byte review and a peer that
restarts numbering at 7 on each response. They retain `first_sequence` in the
reopened journal and join the one-use receipt to the selected read attempt.
At both 1,024 and exactly 637 bytes, POST bodies are `[532, 637]` and the answer
is `Python 3.14`. At 636 bytes the forecast stays 637/287, sends the existing
`no_grant` result in `[532, 287]`, and publishes `Select fewer lines` without a
read, receipt or world admission. A lost second response instead retains the
observed read and receipt, unknown next-model/publication IDs and no answer.
Fresh CLI inspection and host reentry leave those records unchanged and send no
third POST; inspection is not reconciliation. Numbering does not establish
provider completeness or settle a lost acknowledgement.

Installed scenario nodeids (run with the pytest options above):

- `tests/test_read_continuation.py::test_installed_numbered_answer_projection_fits_reviewed_read`
- `tests/test_read_continuation.py::test_installed_numbered_answer_projection_refuses_before_claim`
- `tests/test_read_continuation.py::test_installed_numbered_read_followup_survives_reopen_without_replay`

These use an isolated installed wheel and real HTTP/SQLite with scripted replies,
not an authorized live-service compatibility check. The host reports its actual
Python runtime separately from the answer about the reviewed configuration.
