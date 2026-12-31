# Continue saved chat with Cohere v2

To switch a saved ordinary Responses conversation, keep the same `--state`
file and `--session-id` and inject a different client factory into
`plaino.cli.main`. The Python host chooses the protocol, not the model name.
No SDK, registry, or second continuation loop is required.

Supply a synchronous client whose `create(native_request)` posts one JSON
object to `/v2/chat` and returns the decoded JSON dictionary. The host owns
the URL, authentication, timeout, wire limits and decoding. Disable automatic
retries and reject duplicate JSON keys during decoding; the adapter cannot
recover duplicates from a dictionary. For example, given your `NativeHTTP`
client class accepting `base_url`, `api_key` and `timeout`:

```python
from plaino.cli import main
from plaino.cohere_chat import CohereChatProvider
from plaino.providers import ProviderCapabilities
from plaino.session import TurnRunner
from plaino.store import TurnStore
from plaino.tools import ToolRegistry

text = ProviderCapabilities(message_roles={"user", "assistant"},
                            instructions=True, usage=True)

def cohere(**config):
    return CohereChatProvider(NativeHTTP(**config), capabilities=text)

def components(state_enabled):
    return cohere, ToolRegistry, TurnRunner, TurnStore if state_enabled else None

exit_code = main([
    "--state", "conversation.sqlite", "--session-id", "chat",
    "--base-url", "https://api.cohere.com", "--api-key-env", "COHERE_API_KEY",
    "--model", "configured-model", "--instructions", "Use Python 3.14.",
    "And now?",
], components=components)
```

Use your configured model and credential environment variable. The runner
loads published pairs and adds the fresh prompt once. Only this invocation's
`instructions` become a leading system message. Omission adds nothing, an
empty string stays explicit, and null is invalid. Historical system and
developer messages are not accepted, even when instructions are enabled.

## Atomic use and limits

Without a CLI or store, construct `provider = CohereChatProvider(client,
capabilities=text)`. `provider.require(text)` checks the declaration.
`provider.validate_request({"model": "configured-model", "input": "Which version?"})`
returns a detached public request without sending it. Only `provider.create(request)`
submits it. Preflight explicitly if necessary: `TurnRunner` records an attempt
before entering `create`.

String input becomes one user message. A nonempty input list preserves declared
user and assistant roles, string content and ordered `input_text` parts (native
`text` blocks). Optional `type: "message"`, `tools: []` and `stream: false`
are accepted. The native fields are `model`, `messages` and `stream: false`.
Extra request fields, parent IDs, calls, media and streaming are unsupported.
There is no cancellation or remote inspection operation.

`request_limits` applies independently to public and native requests;
`result_limits` covers the entire native reply, including metadata. Both
default to `SnapshotLimits()` (depth 64 from zero, 100,000 occurrences including
keys and repeated aliases, 8 MiB in Python's default ASCII `json.dumps`
spelling). Values must be finite JSON with scalar Unicode and string keys.

## Replies and recovery

`COMPLETE` maps one nonblank ID and one assistant message to completed output.
Blocks `"Use"` and `" 3.14."` print `Use 3.14.` with no inserted separator.
`provider_evidence` retains a detached native reply. Only nonnegative integer
`usage.tokens.input_tokens` and `output_tokens` are reported. Missing counts
remain unavailable; `billed_units` is evidence, never a substitute.

Requests send explicit messages, never a parent. Replies must also be parentless:
an absent or null top-level `previous_response_id` is accepted; any other value
(including an empty string, false or an earlier saved response ID) raises
`ResponsesProtocolError` before normalization. Quoted text and nested metadata
do not claim a parent. This rule also applies to text-bearing `MAX_TOKENS` replies.
There is no response receipt, payload diagnostic, fallback or automatic retry.
The disputed reply is neither printed nor published or forwarded as history.
Inspect `python -B -m plaino.cli --state conversation.sqlite --session-id chat --state-status`:
the local turn remains `needs_reconciliation`, with the same `unknown` model
request effect. Reopening on either provider cannot resend it or submit another
prompt until caller-owned reconciliation; published history remains readable.

`MAX_TOKENS` returns an incomplete observation. If the identified assistant
message explicitly has `content: []`, the adapter returns `output: []` rather
than inventing a message. Nonempty text blocks remain partial output. The
direct CLI exits 1 without printing an answer or retrying. Neither the question
nor the partial answer enters published history. Ask a new question with the
same state and session, even through another provider: it uses only published
exchanges and the current instructions.

Missing or null content and `COMPLETE` with `content: []` are invalid.
A malformed, ambiguous or oversized reply raises
`ResponsesProtocolError`; client failures raise `ResponsesTransportError`.
Neither supplies a settlement receipt. After a lost reply, inspect the same
journal with `--state FILE --state-status` and reconcile the unknown attempt
before sending again. Switching providers does not clear the fence.

Run `python -B -m pytest -q -s -W error -p no:cacheprovider tests/test_cohere_chat.py`
from the checkout with the test and wheel build dependencies installed. The
installed CLI cases use scripted loopback HTTP, not live Cohere credentials.
The successful switch prints its temporary `v2-chat.sqlite` path for inspection.
