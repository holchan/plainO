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
The frozen decision retains session/turn/effect/call/parent identities, stream mode, limit, inclusive fit flags and byte counts. It counts the complete UTF-8 body: spaces, escaping, nested registry string, model, instructions and repeated tools; not headers, tokens or first-request planning.
Only one pending read and one completed call in the preceding observed Responses round are supported. Literal arguments, path, SHA-256, range, UTF-8 size and allowance must match. Prepared submissions require schema, project/session/revision binding and exact model/input/instructions correspondence. Every repeated tool must be a complete, uniquely named WorldTools definition.
SSE finalized declarations must match terminal output under recorded raw-event, output-event and output-text character bounds. Exceeding an output budget raises ValueError before sizing; incomplete previews are not finalized. The live publication marker is not a competing unknown. Invalid/unsupported evidence raises ValueError, including malformed paths and wire-distinct numbers ([64] versus [64.0]).
Only a fit may reach ordinary exact grant selection. WorldTools/ScopedFiles still enforce authority/revision; other refusals can spend a grant without stale disclosure. Never truncate, shorten the selection, reuse approval or predict other outcomes from a fit.
Cancellation observes a correlated cancelled read without claim/POST two. JSON reopens proposed without unknowns; durable SSE retains unknown publication and next-model effects, not an unknown read. A lost admitted reply retains the observed read/receipt and unknown second-model effect: reconcile, never replay. Measurement never observes or settles anything.
Inspect `python -B -m plaino.cli --state ci.db --session-id ci --state-status` (add --durable-stream for SSE).
Run `python -B -W error -m pytest -q -s tests/test_read_continuation.py`. Independent installed hosts use scripted loopback peers, not live models: the 144-byte fixture projects 1037/1036 bytes (JSON/SSE); a 1024-byte cap withholds via 687/686-byte refusal. Separately approved [0,16) reads fit at 875/874 bytes.
These are fixture measurements, not service limits or merged-tree installed qualification. Output-budget regressions require valid exact-boundary controls and rejection one below, without mutating supplied evidence during measurement.
