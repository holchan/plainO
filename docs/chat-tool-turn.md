# One tool round with Chat Completions

Use a fresh `ChatCompletionsToolTurn` for each serialized activation. For ordinary
chat use the [reusable text adapter](chat-completions.md). Supply a synchronous
`client.create(native_request) -> dict`, an open `TurnStore` and `WorldTools` bound
to that store and session. Pin the file revision and grant one use of
`world.proposal("read_file", {"path": "version.txt"})`. Only `TurnRunner` dispatches.

```python
from plaino.chat_completions import ChatCompletionsToolTurn
from plaino.providers import ProviderCapabilities
from plaino.session import TurnRunner

def verify_version(client, model, store, world):
    caps = ProviderCapabilities(message_roles={"developer", "user", "assistant"},
                                instructions=True, function_calls=True)
    turn = ChatCompletionsToolTurn(client, capabilities=caps, instruction_role="developer")
    runner = TurnRunner(turn, world, store, tool_observations=world.observations)
    return runner.run(world.session_id, "Verify the version in version.txt.",
                      model=model, instructions="Use Python 3.14", max_tool_rounds=1)
```

Declare `assistant`, input roles and `function_calls`. Instructions need `instructions=True`
and a declared `developer` or `system` role. Construction, `require` and `validate_request`
do no I/O. Each `create` validates again, including host overrides, before client entry.
`request_limits` and `result_limits` take `SnapshotLimits`, including the full reconstructed
request. The host owns transport and timeouts. No streaming or retries.

Use unique function names and registry object schemas. Non-strict fields may be optional.
With `strict: true`, close every object (`additionalProperties: false`) and require all fields.
Each strict schema allows 10 object/array levels including the root, 5,000 properties, 1,000
enum values and 120,000 Unicode code points across property names and string enum values.
Enums over 250 entries allow 15,000 string code points each in total. The registry checks arguments.

Only choice zero is accepted: a text or refusal `stop` (calls absent, null or `[]`) or one
`tool_calls` proposal. Empty text may accompany a call or refusal. `provider_evidence` keeps
the detached reply. The call preserves its ID as `call_id` and exact arguments, without an item ID.
Continue once with `previous_response_id`, one correlated `function_call_output` and unchanged
model, instructions and tools. Preserve strict property order even inside objects and array items.
The wire repeats the prefix, then the assistant call and a `tool` message with `tool_call_id`
and exact output, not a parent ID or reply metadata. Only a stop can follow.

A final reply or failed submission closes the activation. After a lost answer, inspect
`store.recover(session_id)`: the read stays observed; reconcile the unknown model attempt
before reentry. Do not repeat the read.

With `PYTHONPATH=src` and build/test dependencies, run:

```text
python -B -W error -m pytest -q -s -p no:cacheprovider tests/test_chat_tool_turn.py::test_installed_native_tool_round_and_lost_followup
```

The installed comparison with Responses uses scripted loopback HTTP, real files and grants.
It prints `Verified version: 3.14` and retains `.state/atdd-native-tools.sqlite`, not live model proof.
