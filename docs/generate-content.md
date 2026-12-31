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
values stay only in full `provider_evidence`. With `usage=True`, reported prompt,
candidate and cached token counts map to usage, including zero. Detailed fields
are ignored by default, while the detached native evidence retains them.

To read reported totals across a saved chat's provider switch, opt in at both
the adapter and the runner:

```python
provider = GenerateContentProvider(client, capabilities=text, include_usage_details=True)
runner = TurnRunner(provider, store=store, include_usage_details=True)
```

`include_usage_details` requires a bool. The adapter maps `totalTokenCount` to
`usage.total_tokens` and `thoughtsTokenCount` to
`usage.output_tokens_details.reasoning_tokens`, only when reported and non-null.
Zero is a reported count; null or absent means unknown, never zero. No usage is
exposed when the usage capability is off. Reporting options leave native requests
and snapshot limits unchanged and cause no extra calls.

The runner retains the flat `total_tokens` and `reasoning_tokens` counters in its
telemetry alongside each published exchange. Reopen `TurnStore`, then pass the
published model rounds' distinct IDs and telemetry snapshots to `summarize_usage`.
A complete total requires a report from every supplied round. The adapter does
not derive totals, subtract thoughts from candidate counts, estimate tokens or
establish billing. Invalid detailed counts reject the reply without exposing its
payload; recovery still requires reconciliation before another send.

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
