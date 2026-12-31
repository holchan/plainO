# Continue governed chat with string messages

Some Responses endpoints accept `{"role":"user","content":"Which Python?"}`
but reject an `input_text` array. A Python host can select that representation
without editing the journal, changing the model or replacing the turn runner.
The ordinary CLI and `ResponsesProvider` still send their original message shapes.

```python
from plaino import cli
from plaino.providers import ProviderCapabilities, ResponsesProvider
from plaino.responses import ResponsesClient
from plaino.session import TurnRunner
from plaino.store import TurnStore
from plaino.string_messages import StringMessageResponses
from plaino.tools import ToolRegistry

def strings(**options):
    capabilities = ProviderCapabilities(
        message_roles={"user", "assistant"}, instructions=True, streaming=True,
    )
    provider = ResponsesProvider(ResponsesClient(**options), capabilities=capabilities)
    return StringMessageResponses(provider)

def components(state_enabled):
    return strings, ToolRegistry, TurnRunner, TurnStore if state_enabled else None

def main(argv):
    return cli.main(argv, components=components)
```

Pass `main` the usual CLI arguments, including the selected `--base-url`,
`--model`, and credential environment variable name. To reopen a governed
session, retain `--durable-stream --state switch.sqlite --session-id release`
and the same `--governing-state` file and `--project-scope`. Each prompt reloads
current rules. An explicit `--archive-evidence` selection stays a literal JSON
string in a user message, not a new instruction. Only select an endpoint
authorized to receive this history, evidence and current instructions.

## Use a JSON-only endpoint

If the service also requires `stream: false`, replace the `components` function
above with this composition for `--durable-stream`:

```python
from plaino.snapshot_events import SnapshotEvents

def snapshots(**options):
    capabilities = ProviderCapabilities(message_roles={"user", "assistant"}, instructions=True)
    provider = ResponsesProvider(ResponsesClient(**options), capabilities=capabilities)
    return SnapshotEvents(StringMessageResponses(provider))

def components(state_enabled):
    return snapshots, ToolRegistry, TurnRunner, TurnStore if state_enabled else None
```

`StringMessageResponses` is itself a `ResponsesProvider`. Configure roles,
instructions and any `snapshot_limits` on the inner provider once.
It preserves delegated inspection and cancellation when
declared by that provider; neither operation is inferred from a receipt.
Opening `snapshots(...).stream(request)` checks the full typed input and rejects
multipart messages before returning a reader. Closing it unread sends nothing.
The first read sends one scalar request. The same limits apply to the JSON
receipt. Empty messages survive alongside usable text.

The journal keeps the typed request and one `responses.create` observation,
not synthetic text deltas. This does not enable native streaming, tools or
response parents. A queued receipt preserves its response ID without publishing
an answer or polling. Inspect the saved session as described below before
attempting further work. For ordinary direct `create`, use the string provider
without `SnapshotEvents`.

## Inspect before submitting

```python
client = strings(base_url="http://127.0.0.1:8080/v1")
request = {"model": "release-model", "instructions": "Use Python 3.14",
           "input": [{"role": "user", "content": [{"type": "input_text", "text": "Which Python?"}]}],
           "stream": True}
canonical = client.validate_request(request, streaming=True)
native = client.native_request(request, streaming=True)
assert canonical == request
assert native["input"] == [{"role": "user", "content": "Which Python?"}]
```

Construction and inspection do no I/O. Both results are detached. The wrapped
provider checks the full canonical snapshot against its configured limits before
projection. `native_request` shows the payload delegated by `create` (default)
or `stream` (`streaming=True`). An explicit `stream` field must agree with the
operation; if absent, `ResponsesClient` adds it during HTTP serialization.

The dialect accepts string `input` or an ordered array of user/assistant
messages with optional `type: "message"`. Each `content` is a string or exactly
one `{"type":"input_text","text":...}` part. Empty strings and Unicode are
preserved. `instructions` stays separate. Provider declarations can further
restrict roles, instructions and streaming; the adapter never discovers them
by probing. It rejects extra message or part fields, media, multiple parts,
instruction roles, tool calls, nonempty tools and other request fields such as
`previous_response_id`. It does not join text or choose a fallback endpoint.

Responses, stream closure and errors pass through. The durable runner retains
typed input and original provenance paths for `read_submitted_passage` on a
recovery page. A disconnected stream may leave an unknown attempt; changing
the client does not clear it. Inspect the same journal and session, replacing
`release` with the session ID used for the interrupted submission:

```console
python -m plaino.cli --state-status --durable-stream --state switch.sqlite --session-id release
```

Omitting `--session-id` inspects `chat`, which may have no turns. If the turn
shows `needs_reconciliation`, verify the provider outcome and local publication,
then follow the [CLI reconciliation steps](cli.md#governed-durable-streaming)
using the same session ID in both the readback file and the command.

Run `python -B -W error -m pytest -q -s -p no:cacheprovider tests/test_string_messages.py`
from the repository with `src` on `PYTHONPATH` and the build and test dependencies
installed. The tests install a wheel into a temporary target and exercise the CLI
outside the checkout. Scripted loopback replies establish local HTTP and journal
behavior, not vendor support or model instruction following.
