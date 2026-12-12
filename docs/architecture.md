# plainO product boundaries

plainO is a standalone atomic conversational harness. The product contract covers
scoped context that keeps original evidence distinct from current instructions,
Responses API model turns with streaming telemetry, explicit tool dispatch,
transactional proposals and attempted effects, published outcomes and recovery,
and direct ordinary chat. These APIs are neutral and self-contained. No agent
society, graph runtime, sibling package, or external mutable checkout is required.

The direct chat path must work without assembling a workflow. Additional
capabilities may be composed when useful, while each atomic API remains usable on
its own. A model turn has one continuation owner. A tool call is dispatched
explicitly and correlated with its result. A proposed effect, an attempted effect,
and a published outcome are separate facts; an ambiguous attempt is reconciled
before a potentially duplicate consequence. Original observations, current
instructions, drafts and derived views retain distinct ownership.

The Python package implements scoped context, explicit governing adoption and
revocation, provenance-preserving request preparation, Responses transport,
bounded streaming telemetry, explicit tool dispatch, SQLite turn/effect records,
recovery planning and direct terminal chat. GoverningStore owns current project
decisions; original proposals and records remain evidence. TurnStore owns
conversation publications and attempted-effect evidence. StreamingTurn owns
bounded event admission; DurableStreamingTurnRunner composes it with durable
proposal, attempt, observation and atomic publication boundaries. Partial streams
remain partial and require caller-established reconciliation before new work.
The CLI admits original failure events against stream budgets and redacts
transport exception evidence before durable retention. It rejects unsupported
tool proposals before publication; a completed model response alone does not
establish a completed ordinary chat turn.

The CLI's optional `--durable-stream --state FILE` path uses that durable runner
with no tools or grants. `--governing-state FILE --project-scope ID` additionally
binds the session to one persisted project. A CLI-owned SQLite binding table
records the resolved governing-file path and project scope; changing or omitting
that binding on reentry is rejected. Each deliberate prompt reloads current
authority and uses `prepare_conversation_context` with the published history.
The complete `prepared_context` and invocation `authority` enter the durable
runner, which validates and retains the project/session/revision binding,
source identities, original ranges and origins before model I/O. The CLI checks
credentials across decoded preparation strings and keys, including binding and
provenance, before durable evidence is written. This admission check preserves
the runner's contract validation. Canonical history remains the only message
journal: prepared input includes the new user message exactly once; publication
adds only this turn. `--instructions` extends
the invocation's authority instructions with a distinct process source, preserving
the persisted revision and decisions without adopting or saving a project rule.
It is absent from later invocations unless explicitly supplied again.

Before a durable submission, recovery inspects retained turns and effects.
Inspection and explicit reconciliation do no provider work, dispatch, publication
or replay. CLI reconciliation requires matching session/turn/unknown-effect IDs,
identified terminal provider readback, an unpublished local outcome and a named
operator decision. These are caller attestations, not authenticated provider
lookups. Execution and reconciliation for a session must be serialized by the
caller; there is no session lease or remote exactly-once guarantee. Original
partial evidence survives reconciliation and never becomes a completed answer.

Ordinary stateless chat and the older optional `--stream` composition remain
available. The CLI does not enable tool execution; file, search, process and
permission APIs are independently composable by applications. The public-API
example in `examples/durable_chat.py` previews by default and requires `--send`
for one bounded request. Deterministic provider tests establish wire, persistence
and recovery behavior; they do not establish real-model instruction following,
remote quiescence or whole-product qualification.
