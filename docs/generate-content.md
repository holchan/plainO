# Continue a saved chat through generateContent

Choose the adapter explicitly. Your synchronous `client.generate_content(model, body)`
owns the endpoint, credentials, HTTP timeouts, bounded reads and unambiguous JSON
decoding. Return a dictionary; never retry an uncertain send.

```python
from plaino.generate_content import GenerateContentProvider
from plaino.providers import ProviderCapabilities
from plaino.session import TurnRunner
from plaino.store import TurnStore

def continue_release(client):
    text = ProviderCapabilities(message_roles={"user", "assistant"}, instructions=True, usage=True)
    provider = GenerateContentProvider(client, capabilities=text)
    with TurnStore("switch.sqlite") as store:
        return TurnRunner(provider, store=store).run(
            "release", "And now?", model="alt", instructions="Use Python 3.14")
```

For an existing session, serialize sends. In `plaino.cli.main`, have `components(state)`
return the adapter factory (accepting `base_url`, `api_key`, `timeout`), `ToolRegistry`,
`TurnRunner` and `TurnStore`. Reuse `--state` and `--session-id` with current `--instructions`.

Before running, `validate_request` and `native_request` preview detached canonical
and `(model, body)` values without binding client descriptors or sending. Set `request_limits`
and `result_limits` with `SnapshotLimits` for canonical/native inputs and native replies.
Each user/assistant message maps to one user/model `contents` item. Strings, ordered
`input_text` parts and evidence stay literal. Only supplied instructions enter
`systemInstruction.parts`, even if empty. No streaming, parent IDs, media or tools.

Completion requires a nonblank `responseId` and one unblocked index-zero `STOP` model
candidate with visible text (`thought` absent or false). Thoughts and string `thoughtSignature`
values stay only in full `provider_evidence`. With `usage=True`, only reported prompt,
candidate and cached token counts map to usage, including zero.

An otherwise valid `MAX_TOKENS` reply can omit `content`, send `{}` or send
`{"parts": []}`. The adapter preserves the original shape, response ID and usage
as evidence of an incomplete response. Direct chat stops without publishing or
retrying. `--state-status` shows a `proposed` turn with an `observed` effect;
the effect result holds the response. Ask a distinct question through direct
Responses with the same state and session ID. Only published exchanges enter
its history, not the interrupted question. Supply the current instructions again.
This does not resume the cutoff or switch the session to streaming.

A conflicting or null role, roleless nonempty parts, blocked evidence or a
textless `STOP` is invalid. Invalid or lost replies leave an `unknown` effect
and `needs_reconciliation` before another send, even through Responses.
Tests use scripted loopback HTTP, not a live service.
