# Continue governed chat with a JSON-only endpoint

Keep the same `--state`, `--session-id`, `--governing-state` and `--project-scope`
as the original `plaino.cli --durable-stream` chat. For a replacement endpoint
that implements direct Responses requests but not SSE, save this host as
`json_chat.py` in your working directory with plainO installed:

```python
from plaino.cli import main
from plaino.providers import ProviderCapabilities, ResponsesProvider
from plaino.responses import ResponsesClient
from plaino.session import TurnRunner
from plaino.snapshot_events import SnapshotEvents
from plaino.store import TurnStore
from plaino.tools import ToolRegistry


def json_client(**settings):
    capabilities = ProviderCapabilities({"user", "assistant"}, instructions=True)
    return SnapshotEvents(ResponsesProvider(ResponsesClient(**settings), capabilities=capabilities))


def components(state_enabled):
    return json_client, ToolRegistry, TurnRunner, TurnStore if state_enabled else None


if __name__ == "__main__":
    raise SystemExit(main(components=components))
```

With the credential in `OPENAI_API_KEY`, substitute the configured URL and model:

```sh
python json_chat.py --base-url https://example.org/json/v1 --model example --durable-stream --state .state/json-chat.sqlite --session-id release --governing-state .state/rules.sqlite --project-scope catalogue "Which version now?"
```

The CLI still reloads current rules and published history. Its durable proposal
records the local event request (`stream: true`), not a transcript of the HTTP
exchange. `SnapshotEvents(provider).stream(payload)` admits the text request
immediately against the provider's roles, instructions and snapshot limits.
Use a string or a list of messages with string content or `input_text` parts,
including for prior assistant messages. Empty and whitespace-only text stays
in place, but the request must contain some nonblank text. Tools, `output_text`
input parts, parent IDs and extra request fields are rejected. Closing before the first
read sends nothing. First read calls `create` once (`stream: false` on the
wire); there is no streaming capability change, retry, fallback or polling.
Use the ordinary CLI for direct chat, not this event-only client factory.

History is explicit input, not a provider continuation. The receipt must omit
the top-level `previous_response_id` or set it to JSON `null`. Any other value,
even an empty string, conflicts with the parentless request. On first read the
adapter raises `ResponsesProtocolError` without attaching the provider failure
or emitting an event. This check precedes status handling, even if the receipt
claims completion and also reports an error. Neither the response ID nor the
claimed parent is trusted for recovery. The answer stays out of chat history
and is not displayed.

For an admitted receipt, one local `response.<status>` event wraps the detached native `response`.
Its sibling `plaino_transport` is `{"operation":"responses.create","stream":false}`.
There are no synthetic deltas or provider timings. A completed receipt must
contain nonblank assistant text or a refusal somewhere in its output. Other
empty text occurrences are preserved. A non-null `incomplete_details` conflicts
with completion and prevents publication. The durable CLI displays the answer
only after publication. Inspect `stream.raw_evidence` in the publication
for the labelled receipt, subject to the CLI's usual redaction and event limits.
Queued and in-progress receipts end the reader without completing the turn;
incomplete, failed, malformed or interrupted replies cannot publish either.
Inspect the saved session without sending work:

```sh
python -m plaino.cli --state-status --durable-stream --state .state/json-chat.sqlite --session-id release
```

After a parent conflict, prior published turns remain intact. The new turn
shows `needs_reconciliation` with unknown model and publication effects. The
prepared request and governing revision remain saved. Reconcile those effects
before sending more work; changing endpoints does not clear them. Closing a
reader is not remote cancellation.
