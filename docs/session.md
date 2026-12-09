# Direct conversational turns

`plaino.session.TurnRunner(client, tools=None, store=None, *, tool_observations=None)`
owns one synchronous model/tool continuation. `run(session_id, user_input, model="gpt-4.1",
max_tool_rounds=8, cancel=None)` sends ordinary chat with one `client.create(payload)`
request. It does not construct a workflow or extract memory. Construction and
obtaining tool definitions do not execute work; calling `run` does.

This minimal example uses an explicit deterministic provider boundary:

```python
from plaino.session import TurnRunner

class ExampleClient:
    def create(self, payload):
        return {
            "id": "example-response", "status": "completed",
            "output": [{"type": "message", "role": "assistant", "content": [
                {"type": "output_text", "text": "Hello"},
            ]}],
        }

runner = TurnRunner(ExampleClient())
result = runner.run("chat", "Hi", model="example-model")
assert result.messages[-1] == {"role": "assistant", "content": "Hello"}
assert result.telemetry["response_count"] == 1
```

## Public boundaries

The client implements `create(payload: dict) -> dict`, matching
`plaino.responses.ResponsesClient`. Requests contain explicit model and input
messages. The runner reads prior messages from the supplied store, strips local
message IDs, and adds the submitted user text. A continuation uses the returned
`previous_response_id` and correlated tool outputs. There are no implicit retries.

`tools` implements `specifications() -> list[dict]` and `dispatch(call) -> dict`,
matching `plaino.tools.ToolRegistry`. Its definitions are captured for the turn
and supplied in every model request. Only explicit `function_call` output items
are admitted for dispatch. They require a nonempty `call_id`, nonempty name and
JSON-string arguments; an item `id` is never a substitute correlation ID.
The registry validates schemas, arguments and handler results. Successful values
and validation failures before handler entry feed correlated outputs to the model.
A dispatch result must have type
`function_call_output`, the same `call_id`, and a string `output`.

For tools, explicitly connect a `ToolObservations` bridge to the registry's public
`observe` callback and the runner's `tool_observations` argument. The runner uses
terminal `phase` and `handler_started` facts, never the shape of handler data, to
distinguish success from dispatch failure. A successful handler may return an
`error` object. Missing wiring stops before dispatch; missing or mismatched
terminal evidence after dispatch leaves the attempt unknown and stops the turn.
The bridge's `events()` returns detached snapshots. To retain additional caller
observations, compose a callback that calls the bridge and your observer
synchronously. Do not change registry private state. Serialize access to a
bridge/registry/runner pair; it is not an observer subscription or concurrent router.

The runner rejects a repeated call ID within a turn before another dispatch.
The real registry additionally fences consumed IDs for its lifetime; the durable
store enforces call-ID uniqueness across its database. A duplicate stops the turn
for reconciliation; it does not produce a replacement success or replay a handler.
Mappings of callables and SDK keyword-call conventions are not implicit adapters.

`store` implements the transactional public operations:

| Operation | Meaning |
| --- | --- |
| `messages(session_id)` | Read canonical published conversation records |
| `events(session_id)` | Read ordered proposal/attempt/observation/publication events for admission checks |
| `begin_turn(session_id, turn_id, request)` | Commit the captured initial model request as a proposal |
| `record_attempt(turn_id, effect_id, call)` | Commit an invocation identity and input before external work |
| `record_observation(turn_id, effect_id, result)` | Commit the returned observation before any subsequent work |
| `publish_turn(turn_id, response)` | Atomically publish the final envelope into conversation history |

These match `plaino.store.TurnStore`. With that store, create the session explicitly
before calling `run`. Each `run` owns submission of its user text: do not also call
`append_user_message` for that same submission. Until publication, the submitted
text lives in the proposal, and failed turns do not add canonical messages.
Earlier independently appended user messages are read as supplied.

For durable chat with registered order lookup, once the client and store modules
are available:

```python
from plaino.responses import ResponsesClient
from plaino.session import ToolObservations, TurnRunner
from plaino.store import TurnStore
from plaino.tools import ToolRegistry

observations = ToolObservations()
tools = ToolRegistry(observe=observations)
tools.register("lookup", "Look up an order", {
    "type": "object", "properties": {"order": {"type": "integer"}},
    "required": ["order"], "additionalProperties": False,
}, lambda order: {"order": order, "status": "shipped"})

# Configure a provider endpoint and credentials deliberately.
client = ResponsesClient("https://provider.example/v1", api_key="YOUR_API_KEY")
with TurnStore("conversation.sqlite") as store:
    store.create_session("support")  # once per new session
    runner = TurnRunner(client, tools, store, tool_observations=observations)
    result = runner.run("support", "Where is order 42?", model="YOUR_MODEL")
    print(result.messages[-1]["content"])
```

## Evidence, publication and recovery

The proposal commits before any model work. Each model request uses the existing
store's generic attempt/observation boundary with this explicit envelope:

```json
{"type":"model_request","call_id":"<turn>:model:0","name":"responses.create","arguments":{"model":"example","input":[]}}
```

Its observation is `{"type":"model_response","response":{...}}`, preserving the
complete original JSON response, including identity, output, observed model and
usage. This record commits before dispatching tools or issuing a continuation.
The attempt envelope is evidence; it is never passed to the tool registry.
Tool attempts contain the original function-call envelope and their observations
contain the registry's returned output. Each boundary receives a detached finite
JSON snapshot. A failed observation write stops further work.

If the registry reports `phase="failed", handler_started=true` (including
`handler_error` and `invalid_result`), the turn stops with
`TurnError.code == "needs_reconciliation"`. No remaining batch calls, model
continuation or completion publication occur. The original effect attempt stays
unobserved: a failed handler result cannot establish whether its effects settled.
The terminal dispatch fact is retained separately through the same generic store
API, as an attempt with `type="dispatch_observation"`,
`name="tools.dispatch.observation"`, a distinct internal call ID and
`arguments={"effect_id": original_effect_id, "observation": terminal_event}`;
its observation is that terminal event. This evidence record performs no external
dispatch. SQLite recovery therefore retains both the failed dispatch fact and an
unknown original effect, with turn status `needs_reconciliation` after reopen.

Before any new run, ordered store events fence admission if any earlier attempt
in the session lacks an observation. This also blocks changed-ID retries using a
fresh runner or registry. After inspecting actual consequences, the caller may
settle the original attempt through `record_observation` with reconciliation
evidence. Only then can a deliberate new run be admitted. Do not record the
dispatcher error as effect settlement. The runner does not reconcile automatically.

Only an actually `completed` response can dispatch tools or publish completion.
Incomplete, queued, running, failed, cancelled or malformed responses remain
evidence and stop the turn. No status polling occurs. `max_tool_rounds` counts
responses containing function calls; zero forbids all tool dispatch, while still
allowing one ordinary model request. There are at most `max_tool_rounds + 1` model
requests. The limit does not cap the number of calls in one response; provider
response size and handler resource limits belong to their injected boundaries.

The publication is a JSON object with `schema: "plaino.session.turn/1"`,
`messages`, `responses`, `output` and `telemetry`. The store's assistant record
contains that serialized envelope. On later turns, the runner expands its
`messages` into ordinary user/assistant text inputs; raw provider receipts do not
become instructions or prompt history. Text and refusal parts form the derived
assistant text view; other provider output is retained in evidence. Multimedia
conversation reconstruction is not supported.

`TurnResult` exposes `turn_id`, all `response_ids`, concatenated original `output`,
published `messages`, full original `responses`, and `telemetry`. Telemetry counts
model responses and admitted dispatches, records the requested model separately
from provider evidence, and reports completion only after publication returns.
Returned nested values and store reads are detached from retained records.

Ordinary boundary failures raise `TurnError`, chained from the boundary exception.
Its `code` categorizes runner rejections; `result` retains local response evidence
and unknown/cancelled telemetry, with no claimed published messages.
`pending_observation` holds an unwritten observation or publication when that
store call failed. For an ambiguous dispatch it instead holds the original
`effect_id`, correlated `result`, terminal `dispatch` fact and
`needs_reconciliation=true`; that result must not be recorded as settlement
without reconciliation. Reconcile against the store before manually recording it: a
lost acknowledgement may mean the write already committed. `BaseException`
interruptions propagate unchanged. An attempted request/handler without an
observation remains unknown; it is not proof of failure or permission to retry.
Recovery reads the store's `recover()` records and performs caller-owned
reconciliation. The runner has no resume/replay operation.

## Limits and verification

`MemoryTurnStore` is the default, with `messages(session_id)` and
`events(session_id)` returning detached reads. It uses the same publication
envelope and separates proposal, attempt, observation and publication, but keeps
everything in process memory. It does not claim crash durability or implement
remote reconciliation. Use the SQLite store for retained recovery evidence.
Serialize runs for a session in the caller; this runner does not claim a session
lease or concurrent conversation ordering.

The optional `threading.Event` cancellation flag is checked before model requests,
after their responses, before every new tool dispatch, and before publication.
Cancellation fences subsequent admission; it cannot stop a blocking request or
handler, undo effects, or prove remote quiescence. An already-recorded attempt
may remain unknown when cancellation is noticed before dispatch. Provider socket
timeouts and handler deadlines belong to those boundaries.

This API uses `create`, not `stream`: telemetry is retained per completed request,
without live deltas or stream aggregation. Tests simulate a provider and do not
claim live-provider conformance. Run from the repository root with `PYTHONPATH=src`:

```powershell
python -m pytest tests/test_session.py -q
```

The suite uses the real tool registry and explicit malformed/custom boundary controls.
Additional tests use the real provider client on loopback HTTP and the real SQLite
store, including reopen and
abrupt child-process termination. They explicitly skip if those prerequisite
modules are absent; such skips are pending integration evidence, not passing
checks. Immutable prerequisite snapshots can be used for diagnostic runs outside
the checkout, but combined merged-tree verification remains required.
