# Continue a granted read through Messages

Reopen a `TurnStore` session published via `ResponsesClient`. Bind `WorldTools` and
`ToolObservations` to a [one-use grant](world-tools.md) for a [file selection](file-tools.md).
Pin the whole file revision. Use half-open Unicode character offsets and a UTF-8 byte cap:
`start=1, end=5, max_bytes=4` selects `3.14` from `π3.14#`. The host owns routing, credentials,
timeouts and body limits. Disable retries. No SDK or streaming is required or provided.

```python
from plaino.messages_turn import MessagesTurn
from plaino.providers import ProviderCapabilities
from plaino.session import TurnRunner
caps = ProviderCapabilities({"user", "assistant"}, instructions=True, function_calls=True)
adapter = MessagesTurn(client, capabilities=caps, max_tokens=127)
runner = TurnRunner(adapter, world, store, tool_observations=observations)
turn = runner.run("blocks", "Read version.txt", model="chosen", max_tool_rounds=1,
                  instructions="Use only the selected passage.")
```

Use a fresh adapter and positive cap per serialized turn. Only synchronous `client.create(request)`
sends; the actual wrapper must accept one positional request and return a decoded reply. Both
limits default to `SnapshotLimits()`. Either role supports text and evidence; only instructions
become `system`. Non-strict functions require both roles. For one advertised `tool_use`, a matching
parent, call, model, instructions and tools let `TurnRunner` continue once. The wire repeats the
prefix and assistant blocks, then adds the exact user `tool_result` without a parent ID.

Only `end_turn` text finishes. Truncation stays in `provider_evidence` without dispatch or publication.
`stop_sequence` requires a matched string; otherwise omit it or use null. Invalid or competing fields,
second calls and lost replies leave unknown attempts. Reopen both stores, inspect `store.recover(session_id)`
and the grant receipt, and reconcile with separate evidence. Never replay.
