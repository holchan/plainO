# Check a provider before continuing saved chat

After CLI chat with `--state switch.sqlite --session-id release`, a user-only provider
cannot carry the saved answer. Check a replacement with synchronous `native.create`:

```python
from plaino.chat_completions import ChatCompletionsProvider
from plaino.composition import compose_host, preview_direct_request
from plaino.providers import ProviderCapabilities
from plaino.store import TurnStore

roles = ProviderCapabilities(message_roles={"user", "assistant", "developer"}, instructions=True)
provider = ChatCompletionsProvider(native, instruction_role="developer", capabilities=roles)
options = dict(model="next", instructions="Use Python 3.14.")
with TurnStore("switch.sqlite") as store:
    runner = compose_host(provider, store=store).turns
    request = preview_direct_request(runner, "release", "What should we use?", **options)
```

For ordinary text on any `TurnRunner`, the detached result contains published dialogue,
one new question, separate instructions (even `""`) and only nonempty tools. Missing or
deferred `validate_request(payload, streaming=False)` raises `TypeError`. Inspect
`UnsupportedCapability.capability` for incompatibility. Invalid receipts, surrogates,
cycles, depth over 128 or changed requests raise `ValueError`.

Serialize session and configuration access. Local point-in-time validation is not admission,
authorization, remote acceptance or a promise to send these bytes. Preview never sends,
dispatches or writes. Only `runner.run` submits; after a dropped reply it still blocks
with `needs_reconciliation` even if preview succeeds.
