# Apply current decisions and acquire history

`plaino.memory_context.MemoryContext` composes the public SQLite
[`GoverningStore`](governing-state.md), [`EvidenceStore`](evidence-store.md),
[`retrieval`](retrieval.md) and
[`conversation preparation`](conversation-context.md) APIs. Accepted current
rules enter governing instructions before inference. Historical discussions
remain original evidence, including when they quote a superseded rule.
Searching history never accepts, supersedes or revokes a rule.

The caller explicitly supplies the stores, project/session binding, observed
governing revision, allowed archive scopes, query revision policy and budgets.
Similar names, shared database files and text mentioning another project confer
no binding or access. Ordinary direct chat can continue using `TurnRunner`
without this composition or an archive/index.

## Prepare, acquire, prepare again

After explicitly adopting rules through `GoverningStore`, prepare a new session:

```python
from plaino.context import Record, Source, select
from plaino.conversation_context import ConversationBinding
from plaino.evidence_store import EvidenceStore
from plaino.governing_state import GoverningStore
from plaino.memory_context import MemoryContext
from plaino.retrieval import LexicalIndex, RetrievalLimits, RetrievalQuery

governing = GoverningStore("memory.sqlite")
archive = EvidenceStore("memory.sqlite", allowed_scopes=("chat-1",))
memory = MemoryContext(governing, archive)
observed = governing.load("project")
binding = ConversationBinding("project", "chat-2", observed.revision)
question = Record(Source("chat-2", "question", "edit-1", "user"),
                  "Which Python version applies, and what changed?")
options = dict(
    current_input=select(question, start=0, end=len(question.text)),
    model="example-model", max_items=10, max_bytes=2000,
    max_request_bytes=8000, max_candidates=10,
)
initial = memory.prepare(binding, **options)

limits = RetrievalLimits(100, 100_000, 20, 4, 1000)
query = RetrievalQuery("Python 3.13", ("chat-1",), "all", limits)
index = LexicalIndex()
index.rebuild(memory.records(query), limits=limits)  # Deliberate derived rebuild.
acquired = memory.acquire(query, index)
prepared = memory.prepare(binding, acquisitions=(acquired,), **options)
```

`initial` remains unchanged. `acquired.query` retains the exact query/pins and
limits; `acquired.result` retains original passages, text hashes and retrieval
metrics. `prepared.acquisitions` records the acquisitions considered, including
ones with no hits. `prepared.context.plan.omitted` explains any evidence omitted
by final context budgets. `prepared.context.request.provenance` identifies the
exact original source revision, role, character range and wire location for each
admitted occurrence. Only current rules appear in `instructions`; evidence uses
JSON envelopes in user messages. Historical source roles remain envelope data.

For exact historical readback, use a `pinned` query with the original `Source`.
For current *evidence*, `current` requires caller-supplied head pins; labels are
opaque and are never sorted to infer currentness. Neither policy confers
instruction authority. Source correction uses a new archive revision; an old
index can miss that revision until explicitly rebuilt, while the old original
remains available by its exact pin.

`MemoryContext.records(query)` reads only the query's explicitly allowed scopes.
Record and metadata-inclusive UTF-8 archive byte allowances are aggregate across
all those scopes. Each scope read uses one SQLite snapshot; several scope reads
are not a cross-scope transaction. Archive originals are immutable through the
public API; concurrent appends may be observed on the next read. The validated
retrieval result pins exactly what was observed, without claiming a complete or
globally synchronized archive revision. Archive access policy is caller supplied,
not database authentication. Acquisition receipts are local data values, not
signed permission grants; callers must not fabricate their contents.

## Limits and currentness

Preparation rereads the governing store and compares its revision with the
explicit `ConversationBinding`. A mismatch raises `RevisionConflict(expected,
actual)` before context is returned. Observe the updated rules, deliberately
bind the new revision and prepare again. No stale request is silently refreshed
or submitted. A prepared request retains the authority revision read at that
boundary; a later decision does not mutate it. Reprepare before later inference
and revalidate material conditions before consequential effects. This is not an
atomic transaction between a local decision and a remote model request.

Every preparation requires finite `max_items`, `max_bytes`,
`max_request_bytes` and `max_candidates`. The last bounds both the acquisition
receipt count and total acquired passages examined for context. The planner
consumes at most one excess passage to detect candidate overflow. It requires
governing rules, required effect facts, selected recent
conversation and current user input to fit together. Those cannot be dropped or
truncated to make history fit. Acquired evidence is optional and can be omitted
whole. Optional `max_tokens` requires a caller-supplied tokenizer; it measures
passage text, not provider framing or billed tokens. The wire byte allowance
independently includes JSON framing and evidence envelopes.

Retrieval has separate finite scan, archive, candidate, result, query and selected
text budgets through `RetrievalLimits`. Overflow, unavailable pins, scope denial,
malformed originals and provider/index failures raise. There is no implicit
retry, wider scope, replacement revision, index rebuild or fallback request.
After failure the earlier prepared request and durable accepted rules remain
unchanged. An empty/missing index is a retrieval miss, not revocation of accepted
decisions. Rebuilding derived state does not execute a tool or replay an effect.

## Submit explicitly and recover honestly

The existing streamed-turn boundary accepts the complete prepared payload:

```python
from plaino.streaming_turn import compose_streamed_turn

# client supplies the public stream(payload) protocol, e.g. ResponsesClient.
result = compose_streamed_turn(client, prepared.context.request.payload)
```

This call submits work. Store construction, initial preparation, acquisition and
repreparation do not. The streamed turn closes its provider iterator and retains
raw response events and telemetry in its returned result. The memory API itself
has no runner loop or implicit tool dispatch. The prepared payload is detached
and mutable; editing it invalidates its preparation-time provenance. Reprepare
to obtain trustworthy locations after input changes.

`compose_streamed_turn` is a direct, process-local turn, not durable publication.
Its complete prepared request must not be passed as `TurnRunner.run`'s string
`user_input`: that runner builds its own conversation request. Durable turn and
effect recovery remains owned by `TurnStore` and its runners. Back up the archive
and governing store; acquisition receipts and prepared contexts are derived and
can be recreated after restart. Unknown attempts in the durable store still
require reconciliation; reacquiring context never settles or repeats them.

## Executable example and verification

With plainO installed, run from any working directory using the example's path:

```text
python -B examples/cross_session_memory.py
```

The example uses a temporary SQLite file, accepts `Use Python 3.13`, supersedes
it with `Use Python 3.14`, archives both discussions and reopens into `chat-2`.
It first prepares current rules, then explicitly acquires the historical 3.13
discussion, prepares again and submits to a deterministic protocol fixture.
Its JSON output shows `Use Python 3.14` in `request.instructions`, the original
3.13 discussion as evidence, its source pin and a completed fixture stream.
It imports only installed public modules and needs no credentials or network.

From the checkout root in the configured dependency environment:

```text
python -B -m pytest tests/test_memory_context.py -q -o pythonpath=src
```

Tests check the complete literal request at a real loopback HTTP boundary,
retained response evidence and source/request provenance, exact governing
revisions, corrections, scope isolation, aggregate archive limits, required
governing overflow, optional omissions, retrieval failure and empty/rebuilt
indexes. A child exits without cleanup after a durable attempted effect and a
real file write; reopened stores retain accepted rules and originals, and the
ordinary runner fences new work without replay. Clearing the evidence context
cache and rebuilding retrieval
leaves the file with exactly one write. An isolated interpreter runs the example
against an offline wheel installed into its own temporary environment, outside
the source checkout.
These fixtures establish protocol, persistence and composition behavior. They
do not establish real-model competence, semantic recall, model obedience to
quoted instructions or remote effect outcomes, and do not replace configured
verification of the merged installed product.
