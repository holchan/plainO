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
become `system`. Non-strict functions require both roles. A `tool_use` stop admits exactly one
advertised tool block and zero or more exact native text blocks before or after it. Text becomes
assistant dialogue, never instructions. The detached `provider_evidence` retains every original
block in order. A matching parent, call, model, instructions and tools let `TurnRunner` continue
once, regardless of the tool block's position. The wire repeats the prefix and all original
assistant blocks, then adds the exact user `tool_result` without a parent ID.

Only `end_turn` text finishes. Truncation stays in `provider_evidence` without dispatch or publication.
`stop_sequence` requires a matched string; otherwise omit it or use null. Invalid or competing fields,
second calls and lost replies leave unknown attempts. Reopen both stores, inspect `store.recover(session_id)`
and the grant receipt, and reconcile with separate evidence. Never replay.

The installed checks below seed saved dialogue through the ordinary CLI and scripted loopback
Responses HTTP, then switch a reopened journal to Messages for the pinned read above. The peer
checks text on both sides of the tool and the exact correlated continuation. A fresh installed
process inspects SQLite; after a dropped answer, a deliberate Responses retry sends no request
and performs no further read. The earlier published dialogue, original call, consumed grant,
observed read and unresolved model attempt remain inspectable. This is protocol and local
durability evidence, not a live provider or remote reconciliation guarantee.

```powershell
python -B -W error -m pytest -p no:cacheprovider -q -s tests/test_messages_turn.py::test_installed_mixed_blocks_finish_one_granted_read
python -B -W error -m pytest -p no:cacheprovider -q -s tests/test_messages_turn.py::test_installed_mixed_blocks_lost_followup_stays_fenced
```
