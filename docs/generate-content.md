# Continue a saved chat through generateContent

A Python host can change protocols without converting its journal. Choose the
adapter explicitly; a model name never selects a service. Supply a synchronous
`client.generate_content(model, body)` that returns a decoded JSON dictionary.
The client owns authentication, endpoint construction, HTTP timeouts, bounded
reads and unambiguous JSON decoding. It must not retry an uncertain send.

```python
from plaino.generate_content import GenerateContentProvider
from plaino.providers import ProviderCapabilities
from plaino.session import TurnRunner, prepare_conversation_history
from plaino.store import TurnStore


def continue_release(client):
    text = ProviderCapabilities(message_roles={"user", "assistant"}, instructions=True)
    provider = GenerateContentProvider(client, capabilities=ProviderCapabilities(
        message_roles={"user", "assistant"}, instructions=True, usage=True))
    provider.require(text)
    with TurnStore("switch.sqlite") as store:
        history = prepare_conversation_history(store.messages("release"))
        request = {"model": "alt", "instructions": "Use Python 3.14",
                   "input": [*history, {"role": "user", "content": "And now?"}]}
        model, body = provider.native_request(request)
        return TurnRunner(provider, store=store).run(
            "release", "And now?", model=model, instructions=request["instructions"])
```

This assumes an existing `release` session. For ordinary terminal chat, call
`plaino.cli.main(argv, components=...)` with a factory returning your client
factory, `ToolRegistry`, `TurnRunner` and `TurnStore`. The client factory takes
`base_url`, `api_key` and `timeout` and returns the adapter. Keep the same
`--state` and `--session-id`; supply the current `--instructions` on each run.
The CLI itself does not discover a generateContent endpoint.

## Text boundary

`validate_request` returns a detached canonical request. `native_request`
returns the detached `(model, body)` arguments. Neither submits work or reserves
an attempt. The runner rebuilds the request from current history and records
an attempt before `create`; serialize access to a session and preflight before
running if admission is uncertain. `request_limits` bounds both canonical input
and native body; `result_limits` bounds decoded native evidence. Both take
`plaino.providers.SnapshotLimits` and count repeated references again.

Each declared user or assistant message becomes one `contents` entry with role
`user` or `model`. Strings and ordered `input_text` parts stay literal, including
quoted evidence envelopes. Only separate instructions enter `systemInstruction.parts`;
omission differs from empty text. Streaming, parent IDs, tools, media, other
roles and extra request semantics are unsupported.

A nonblank `responseId` and one index-zero `STOP` model candidate with visible
text produce a completed answer. The full decoded reply stays in
`provider_evidence`, including `modelVersion` when reported. With `usage=True`,
only present nonnegative integer `promptTokenCount`, `candidatesTokenCount` and
`cachedContentTokenCount` map to input, output and cached usage. Zero is real;
no totals are inferred. `MAX_TOKENS` is an incomplete observation, never a
publication. Truncated thought text stays only in native evidence. A prompt block code
or nonempty block message overrides `STOP`; ambiguous, thought or function replies cannot
complete a turn. Invalid replies and transport exceptions leave an unknown attempt; even
switching back to Responses requires reconciliation before another send.

The installed-wheel test `tests/test_generate_content.py::test_installed_cli_switch_to_generate_content_and_drop`
uses real loopback HTTP, scripted replies and a dropped connection. It does not
establish live service compatibility, remote completion or model behavior.
