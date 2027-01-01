# Reproduce standalone provider workflows

Run [the executable example](../examples/provider_workflows.py) to retrieve a
historical incident, apply a corrected project rule, search and edit temporary
source, and verify the result in a bounded child. It composes public `plaino.*`
modules; `TurnRunner` owns continuation. No graph, agent society or external
runtime is needed. Importing the example starts nothing.

From the repository root on Windows, use the configured Python environment:

```powershell
$env:PYTHONPATH = "src"
python -B examples/provider_workflows.py
python -B examples/embedded_composition.py
python -B -W error -m pytest tests/test_provider_workflows.py -q -o pythonpath=src
```

With plainO already installed, the example also runs from a writable directory
without `PYTHONPATH`. It creates and deletes its own temporary directory beneath
that directory. Tests additionally build a wheel offline and install it into a
temporary target, then execute all four combinations in an isolated Python
process. They never install into the shared dependency environment. Building
requires the project's configured `hatchling` and `pip`; there is no download or
fallback when those prerequisites are absent. The local process implementation
requires Windows Job Objects; another platform needs an explicitly supplied
process provider and its own conformance evidence.

Expected offline output is four successful workflows, six provider submissions
per workflow (including one streamed summary), one edit receipt, verification exit code zero, and successful direct
chat. The output labels model competence as unmeasured.

An offline HTTP fixture failure propagates to the server's error handler and
closes the connection. Teardown also raises `Offline HTTP fixture failed` with
the recorded exception type, so catching the client transport error cannot hide
a broken fixture. Repair the fixture rather than treating that error as a
successful workflow or retrying the request.

Ledger snapshots close their readback connection before returning, including
when a required table is missing. An isolated regression checks the exact rows,
closed connection, immediate file release and absence of resource warnings;
crash and reconciliation comparisons retain their original snapshots.

## Embed only the runners you need

For stateless chat, use a fresh `TurnRunner(client).run("chat", prompt)` per
prompt. Reuse a runner or `compose_host(client)` for in-memory session history.
`compose_host` only wires caller-owned components. It does not open a database,
create a session, submit a prompt or dispatch a tool. No app, graph or particular
provider is required.

```python
from plaino.composition import compose_host
from plaino.store import TurnStore

with TurnStore(path) as store:
    host = compose_host(client, store=store, streaming=True,
                        tools=registry, tool_observations=observations,
                        governing=governing, evidence=archive)
    previous = host.streams.recover("chat")  # existing session, no submission
```

The direct client needs `create(payload)`. With `streaming=True`, supply a
`TurnStore` and either give that client `stream(payload)` too or pass a separate
`stream_client`. Omitting `stream_client` or passing `None` reuses the direct
client. A missing method fails at construction, not by switching clients at run
time. Omit tools and observations for ordinary chat.
Each context store works alone; `host.memory` requires both. Pass `prepared_context`
and current `authority` explicitly. The [example](../examples/embedded_composition.py)
checks both chat lifetimes and two scripted streams across reopen. `replay=0`
describes these requests, not remote exactly-once delivery.

If the selected stream client's `capabilities` is a `ProviderCapabilities`
declaration with `streaming=False`, `compose_host(..., streaming=True)` raises
`UnsupportedCapability` with `capability == "streaming"` before recording a
turn or sending a request. There is no automatic fallback. Choose a compatible
client with `compose_host(client, stream_client=streaming_client, store=store, streaming=True)` on
the same journal, or choose direct chat with `compose_host(client, store=store)`.
Only `run` submits the prompt. If a previous stream disconnected after sending,
switching clients does not clear its unknown effects. Inspect them with
`python -m plaino.cli --state chat.sqlite --state-status --durable-stream`
and follow [stream recovery](streaming-store.md) before continuing.

### Switch clients within one conversation

For a create-only `ChatCompletionsProvider` and a separate Responses stream,
keep the registry and its `ToolObservations` bridge off the direct path. Given
a new journal, a registry built with `observe=observations` and a host-approved
read handler, submit each prompt explicitly:

```python
def open_host(store):
    return compose_host(text_provider, store=store, streaming=True,
                        stream_client=responses, tools_for="stream",
                        tools=registry, tool_observations=observations)

with TurnStore(path) as store:
    store.create_session("chat")
    host = open_host(store)
    host.turns.run("chat", "Are you ready?", instructions="Greet me.")
    host.streams.run("chat", "Read the colour.", instructions="Use the approved range.",
                     max_tool_rounds=1)

with TurnStore(path) as reopened:
    answer = open_host(reopened).turns.run("chat", "Repeat it.", instructions="Use history only.")
    print(answer.messages[-1]["content"])
```

`tools_for="both"` (default) shares the supplied registry and observer with
all enabled runners. `"direct"` or `"stream"` gives them only to that runner;
`host.tools` and `host.tool_observations` still reference the supplied objects.
With streaming enabled, any supplied bridge must be a `ToolObservations` with
callable `events()`, even for `"direct"`. A plain registry callback is not a
bridge and fails at construction, before a turn or tool attempt is recorded.
Neither selection grants permission. The host controls the allowed read, path,
revision and range. A stream override or `"stream"` selection requires streaming.

Serialize submissions and recovery for the session. Each runner owns its own
continuation; the shared journal carries published conversation text, not old
instructions or tool results, into the next prompt. If a stream drops, the
other client is not a fallback. Even after reopening with new clients, both
runners refuse new work with `needs_reconciliation` until the caller establishes
the outcome and [reconciles the stream](streaming-store.md).

Run `python -B -m pytest -q -s -W error -o pythonpath=src tests/test_provider_workflows.py -k split_host`
to exercise the installed wheel with a scripted native client, loopback HTTP/SSE,
a real pinned file read and SQLite reopen. Expect `direct=2 streamed=2 reads=1 answer=blue`
and, for a separate interrupted stream, `direct=0 status=needs_reconciliation`.
These checks do not contact a live model.

In `tests/test_provider_workflows.py`, `project_search_host` exposes only
`search_text` via its Chat Completions view. A legacy edit gets `unapproved_tool`
before launch or publication. Use `host.turns.reconcile` with refusal evidence
for that prepared turn. After approval, `project_tools` pins the search target,
identity, revision, edits, operation and bounded verifier. Both handlers recheck
authority; serialize corrections with execution since checks and writes aren't atomic.

The project observer reports ambiguous dispatch as failed, retaining the raw
`registry_observation`. Both runners block on reopen. Use the original owner's
`readback_edit` (expected revision) or `read_process` (exit, quiescence and
output); SQLite cannot restore handles. Stop if inconclusive. Recover by runner:

- Ordinary project turn: `store.record_observation(turn_id, effect_id, readback)`
  on the original attempt, then `store.publish_turn(turn_id,
  {"schema": "plaino.session.turn/1", "messages": [], "host_reconciliation": readback})`.
  Without the tag, the next request sends the receipt as assistant text.
- Stream: call `host.streams.reconcile(session_id, turn_id, evidence)` with a
  JSON object containing tool readback, provider outcome and local nonpublication
  facts. This resolves the separate publication attempt too. Never publish the
  [stopped stream](streaming-store.md).

Neither path resubmits work. Only a deliberate new turn continues the chat.

## Follow the ownership boundaries

1. `GoverningStore` records an explicit user adoption of the old timeout rule and
   a second adoption correcting it to staging only. The corrected rule is current;
   the superseded proposal's original text remains available.
2. `EvidenceStore` archives an earlier conversation containing an incident,
   unrelated material and a hostile quoted instruction. After reopening, a rebuilt
   `LexicalIndex` retrieves only the pinned incident paragraph. The request retains
   its original scope, key, revision, assistant role and character offsets.
   `prepare_conversation_context` puts the accepted rule in `instructions`, and the
   historical paragraph in a user evidence envelope. It neither adopts nor sends.
3. The host explicitly imports that one envelope into `TurnStore`. `TurnRunner`
   submits the literal search question, dispatches the registered scoped search,
   and sends its correlated result on continuation. File inspection and search
   use the actual filesystem, not scripted tool results.
4. The host closes and reopens the stores and operational resources. The second
   turn explicitly supplies the current rule again. It edits only `staging.py`,
   then runs a separate verifier that checks exact staging and production bytes
   and the single edit receipt. Model assertions alone cannot satisfy these checks.
5. `GrantStore` atomically consumes explicit one-use user grants for each search,
   edit and verification call. A trusted host policy checks the exact executable,
   argv, working directory, replaced environment, five-second deadline, output
   budgets and current governing rule immediately before each process launch.
   Model arguments cannot broaden this authority. The public local process
   provider supplies actual exit, output EOF and descendant-quiescence facts.
6. A reopened `DurableStreamingTurnRunner` submits one summary request. Its
   `Staging` delta remains a preview; only terminal `Staging verified.` text is
   published. Response identity, raw events and provider-reported usage survive
   another SQLite reopen. Streaming dispatches no tools or continuation.

The example's user event IDs represent explicit fixture consent, not an
authentication mechanism. A production host must authenticate the corresponding
actions. The grants and effect attempts have separate owners; grant consumption
proves admission, not execution or successful publication.

## Substitute providers and presentation

| Choice | Exercised boundary | Limits |
| --- | --- | --- |
| Responses | Real `ResponsesClient` HTTP/JSON and SSE on an ephemeral loopback server, wrapped by `ResponsesProvider` | Scripted service, no live model |
| Fixture protocol v1 | `FixtureProvider` over distinct `submit`/`events` requests and replies | In-process protocol fixture, no commercial provider support |
| Responses tools | Flat definitions, `function_call` proposals and `function_call_output` results | Existing runner/provider contract |
| Chat Completions tools | Public `ToolView` nested definitions, native call normalization and correlated result projection | Presentation only; no Chat Completions transport |

The alternate view operates over the same registry. `PermittedTools` is a small
example host dispatch boundary: it projects a complete canonical proposal through
the chosen view before permission admission and records the projected result.
It returns the registry result to the unchanged Responses continuation owner.
The registry observer distinguishes serialized process results from settled
effects: `state="unknown"` or `state="running"` becomes a failed host dispatch
observation, with the original completed registry event and process result
preserved inside it. `TurnRunner` retains that diagnostic as separate evidence,
leaves the original effect unknown, and stops before continuation or publication.
It does **not** claim a provider natively consumed Chat Completions definitions
or results. Tests inspect both projected exchanges and exact provider requests;
there is no protocol autodetection or silent provider downgrade.

`provider_workflows.py` uses a process rather than the embedded project's
structured patch. Even with host-approved code and source checks, this is
trusted host execution, not a malicious-code sandbox or a filesystem transaction
coupled atomically to SQLite.

## Recover without repeating the consequence

One regression injects a lost launch acknowledgement around a real native edit:
`ProcessWorld.run_process` returns `state="unknown"` and
`error="acceptance_unknown"`, even though the child can change the source. The
host must not pass that returned result through as a settled effect. The test
checks zero continuation and successor submissions before readback, retained
diagnostics and original effect identity after SQLite reopen, and the same fence
after switching provider and presentation. With the process owner still alive,
an explicit `read_process` observes exit and descendant quiescence. Readback alone
does not settle SQLite: the caller records that evidence against the original
effect and publishes the reconciliation before admitting a deliberate new turn.
The edit runs once. This is a lost-acknowledgement injection, not an actual
provider outage or a claim that process handles survive host restart.

The regression suite exits an actual host child immediately after the edit tool
completed its filesystem consequence but before `TurnRunner` received the result.
Reopening SQLite retains the original call and effect identity as unknown. A fresh
process registry cannot recover old process handles. Switching provider shape and
tool presentation cannot remove the fence: a conflicting successor makes no
provider submission and dispatches no tool.

The caller reads exact source bytes, production bytes and the append-only example
edit receipt. It records those facts against the **original** effect ID, then
publishes a host reconciliation outcome with no fabricated assistant message.
Only a deliberately submitted later turn runs. The edit receipt remains one;
the spent grant cannot authorize a new call. The receipt is fixture evidence for
this controlled directory, not a general guarantee of remote exactly-once effects.

A separate test ends an SSE/fixture stream after `Unfinished` without a terminal.
The durable streamed runner retains partial diagnostics, the response ID and
unknown request/publication attempts. Fixture EOF returns `status="partial"`;
the real Responses client rejects a missing terminal and returns a failed
composition with `error="malformed_event"`. Both retain incomplete previews,
no terminal status and no published assistant text after reopening. Ordinary and streamed
successors remain blocked across a provider switch. This example leaves that
request unresolved: EOF is insufficient evidence to invent provider completion
or remote quiescence. See [stream recovery](streaming-store.md) for explicit
reconciliation after actual provider inspection establishes the outcome.

## Keep ordinary chat direct

```python
from plaino.responses import ResponsesClient
from plaino.session import TurnRunner

# Explicit call, using the default model and no tools or durable memory.
result = TurnRunner(ResponsesClient("https://your-supported-provider.example/v1",
                                    api_key=your_configured_key)).run(
    "ordinary", "Say hello.",
)
print(result.messages[-1]["content"])
```

The URL is a configuration placeholder. The offline example checks this path
against a loopback Responses endpoint, preserving the default request shape with
no instructions or tools. Neither archive creation nor context construction is
required. `TurnRunner`'s default transient conversation storage is not durable
memory or automatic retrieval.

## Opt in to a live experiment

No secret or external service is used by normal verification. To measure the
staging workflow against an explicitly supported Responses endpoint, supply
process-local configuration through your normal credential mechanism:

- `PLAINO_LIVE_PROVIDER=1`: explicit opt-in, in addition to `--live`.
- `PLAINO_PROVIDER_URL`: the endpoint's documented Responses base URL.
- `PLAINO_PROVIDER_MODEL`: exact configured model ID.
- `PLAINO_PROVIDER_KEY`: credential resolved into this process, never committed.

First confirm the endpoint supports separate instructions, user/assistant input,
function proposals and correlated continuation, streaming and usage. The example's
capability declaration expresses requirements; it does not discover or certify
service support. From a writable directory run:

```powershell
python -B examples/provider_workflows.py --live
```

This submits real requests and may incur charges. It uses a disposable source
directory, fixed commands and bounded tool rounds: one search round, then at most
two process rounds. The host selects preapproved one-use grants by registered
operation, preserving whichever call IDs the provider actually supplies. Process
arguments must exactly match the approved edit or verification operation; an
unapproved or repeated call fails closed. A
failure is evidence that this task/protocol subset failed, not permission to
retry a possibly accepted request. The temporary state is removed when the
experiment exits, including failure; it promises no durable live continuation.
For operational recovery use an application-owned durable directory and inspect
unknown outcomes before submitting more work.

Successful output includes exact-source and unchanged-production checks, edit
count, actual verification exit code, requested model, provider-observed models
when reported, elapsed wall time, per-turn latency, response identities, tool
counts and provider usage. Missing usage remains null; it is never estimated or
treated as billed cost. Preserve sanitized measurements with date, endpoint
contract/version and package commit. Do not retain keys or private provider
traces. The program emits no URL, credential or full request dump.

No live run is claimed by the offline tests. A successful live run measures one
controlled task, not general model competence. It does not qualify live streaming,
remote cancellation/inspection, billing, arbitrary roles, alternate live providers
or Chat Completions transport. Offline protocol conformance, actual local process
and persistence evidence, and live task competence are separate results.
