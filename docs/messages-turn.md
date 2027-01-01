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
adapter = MessagesTurn(client, capabilities=caps, max_tokens=127, namespace="new")
lookup_id = adapter.journal_call_id("call_0")  # plaino:v1:6e6577:63616c6c5f30
runner = TurnRunner(adapter, world, store, tool_observations=observations)
turn = runner.run("release", "Read version.txt", model="chosen", max_tool_rounds=1,
                  instructions="Use only the selected passage.")
```

If the saved `release` session already used `call_0` on Responses, keep that session and
its published dialogue. Give the independent Messages service a stable, nonsecret namespace
(`new` here). Use one namespace per service/account ID domain across restarts, not per model,
turn or retry. The host selects it explicitly; the adapter does not infer or authenticate it.
Omitting `namespace` leaves native IDs unchanged. When mixing scoped and unscoped services,
reserve `plaino:v1:` for projected IDs: check legacy IDs and keep unscoped issuers out of that
prefix. No existing record is rewritten.

As with [scoped Responses calls](provider-call-ids.md), use nonblank Unicode scalar text of
at most 128 characters. Case, whitespace and Unicode spelling matter. The ID is `plaino:v1:`
followed by the lowercase hex of the namespace's UTF-8 bytes, `:`, then the same encoding of
the entire native ID. `journal_call_id` only computes a lookup key. Neither lookup nor
`validate_request` sends work or grants a read. Inspect a changed file again and approve the
exact revision and range with a separate grant.

Scoped replies expose `provider_namespace`, `model` and `native_call_ids` (journal to native).
Only canonical calls and their outputs use the projected ID; the journal and grant receipt
agree on it. The native blocks and `tool_result.tool_use_id` still say `call_0`. A raw or
foreign output ID cannot continue the turn. Both request forms and both native and projected
replies, including evidence and mapping, must fit their respective snapshot limits.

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
and the grant receipt, and reconcile with separate evidence. A lost follow-up leaves the read
observed and the grant spent, but the answer unknown. A replacement runner reports
`needs_reconciliation`. Never replay or rotate namespaces to bypass that fence. Reusing an
already recorded call in the same domain cannot authorize another execution.

The installed checks below seed saved dialogue through the ordinary CLI and scripted loopback
Responses HTTP, then switch a reopened journal to Messages for the pinned read above. The peer
checks text on both sides of the tool and the exact correlated continuation. A fresh installed
process inspects SQLite; after a dropped answer, a deliberate Responses retry sends no request
and performs no further read. The earlier published dialogue, original call, consumed grant,
observed read and unresolved model attempt remain inspectable. This is protocol and local
durability evidence, not a live provider or remote reconciliation guarantee.

The last two checks start with a granted Responses read of `3.13`, change the file and
reopen the same conversation with a scoped Messages read of `3.14`. Both peers use `call_0`.

```powershell
python -B -W error -m pytest -p no:cacheprovider -q -s tests/test_messages_turn.py::test_installed_mixed_blocks_finish_one_granted_read
python -B -W error -m pytest -p no:cacheprovider -q -s tests/test_messages_turn.py::test_installed_mixed_blocks_lost_followup_stays_fenced
python -B -W error -m pytest -p no:cacheprovider -q -s tests/test_messages_turn.py::test_installed_messages_read_after_unscoped_responses_history
python -B -W error -m pytest -p no:cacheprovider -q -s tests/test_messages_turn.py::test_installed_scoped_messages_lost_answer_fences_reentry
```
