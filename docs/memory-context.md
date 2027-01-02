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

## Quote a speaker from a saved CLI turn

One assistant-labelled `message:1` in a CLI export can contain both the user's
prompt and the answer. If you saved the turn in `chat.sqlite` under session
`old`, export it from that same database:

```sh
python -B -m plaino.cli --state chat.sqlite --session-id old --export-transcript old-session.jsonl
```

Import the unchanged outer record and select just the first logical message
(the prompt in an ordinary CLI turn):

```python
from plaino.evidence_store import EvidenceStore
from plaino.memory_context import select_published_messages
from plaino.transcript import Limits
from plaino.transcript_memory import import_messages

raw_archive = EvidenceStore("raw.sqlite", allowed_scopes=("old",))
imported = import_messages(
    raw_archive, "old-session.jsonl", expected_session_id="old",
    selected_identities=("message:1",), limits=Limits(1000, 1_000_000, 100_000),
    max_selected_count=1, max_selected_body_bytes=100_000,
)
receipt = raw_archive.get(imported.sources[0])
quote, = select_published_messages(
    receipt, indexes=(0,), max_messages=1, max_receipt_bytes=100_000,
    max_selected_bytes=100_000,
)
```

The selector accepts only an assistant `message:<positive decimal>` whose
lowercase SHA-256 revision matches the entire receipt text. It uses the public
session history parser to admit the complete `plaino.session.turn/1` publication.
Pass a tuple of unique zero-based integer indexes in the desired order. All
limits are nonnegative integers, not booleans. `max_messages` bounds the number
selected. The receipt byte limit applies before parsing; the selected byte limit
counts decoded bodies together, both in UTF-8. An empty tuple still validates
the parent. Ordinary assistant text, malformed or unrelated receipts, duplicate
members, invalid indexes and over-budget selections fail as a whole.

Each projected record retains the receipt's scope and the selected message's
decoded role and content. Its key is
`published/1:<parent-key>:<parent-revision>:<index>` and its revision is the
lowercase SHA-256 of the exact selected UTF-8 body. This pin links the quote to
its parent publication and position; it does not authenticate who supplied or
spoke the quoted text. The original assistant receipt stays unchanged in the
raw archive. Selection writes nothing, adopts no authority and sends no work.

To retain only that quote in a second archive, make a separate write. Build a
CLI pin using half-open character offsets in the **decoded message**, not the
receipt JSON:

```python
from dataclasses import asdict
import json

quotes = EvidenceStore("quotes.sqlite", allowed_scopes=("old",))
quotes.archive((quote,))
pin = json.dumps({**asdict(quote.source), "start": 0, "end": len(quote.text)})
```

For a later governed `--durable-stream` prompt, explicitly pass
`--evidence-archive quotes.sqlite --evidence-scope old` and `--archive-evidence`
with `pin` as one argument. The quote is optional evidence, not a current rule.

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

For exact historical readback without loading unrelated history, use
`MemoryContext.acquire_pinned(query, provider)` with a `pinned` query and the
original `Source`. It also accepts `current` queries with explicit head pins:

```python
# index is an existing provider; acquisition does not rebuild it.
historical = Source("chat-1", "discussion", "r1", "user")
selected_limits = RetrievalLimits(1, 1000, 20, 1, 500)
pinned_query = RetrievalQuery("Python 3.13", ("chat-1",), "pinned",
                              selected_limits, (historical,))
acquired = memory.acquire_pinned(pinned_query, index)
prepared = memory.prepare(binding, acquisitions=(acquired,), **options)

# Explicitly recheck a detached receipt against this host's selected archive.
verified = memory.prepare(binding, acquisitions=(acquired,),
                          verify_acquisitions=True, **options)
```

The default `verify_acquisitions=False` trusts detached acquisition values and
adds no archive reads. The flag requires an exact `bool`. With `True`, preparation
freezes literal source fields, offsets, text, digests and query policy, then
checks every considered candidate within `max_candidates`, including optional
evidence later omitted by the context budget. Query scopes, complete revision
pins, current-head policy and role filters must agree before any source read.
String-subclass equality cannot widen that admission or change a verified quote.

For each acquisition, verification calls `EvidenceStore.get` once per distinct
candidate source, never searches, scans unrelated originals or rebuilds an
index. Distinct originals count against that query's `max_records`; their four
source fields and complete UTF-8 text count against aggregate `max_archive_bytes`.
Hit counts must fit `max_results` and the query's `max_candidates`. `select_records`
checks whole-original SHA-256 digests, exact roles and character ranges, charging
all selected occurrences against `max_context_bytes`. Literal passage equality
is required; planning uses the checked snapshot, not a second receipt read.
Missing, stale, different-role, contradictory or over-budget evidence fails
the entire preparation without replacement, partial request or submission.
The governing revision check and all required rules, effects and messages remain.

Each exact source read is a separate store operation. There is no cross-store
lock or snapshot spanning evidence and governing state, and no authentication
guarantee. Verification proves agreement with originals returned by the selected
archive at read time, not who created a receipt or whether a source is authoritative.

Selective acquisition rejects `all` policy before archive or provider access.
It checks every allowed scope against the archive allowlist, then admits the
unique requested pin count against `max_records` before reading any original.
`RetrievalQuery` rejects duplicate revision identities. Originals are loaded
through public `EvidenceStore.get` calls in query pin order; no `records` call,
unrelated original read, revision substitution or implicit index rebuild occurs.
The byte allowance counts the aggregate strict UTF-8 bytes of all five fields
(scope, key, revision, role and complete original text) for selected originals,
including repeated metadata. Unrelated history does not consume this allowance.
An exact fit succeeds. An empty pin tuple reads no original and admits no
evidence, even if a provider offers other claims.

Existing `retrieve` validates selected originals and their aggregate byte budget
before provider search, then validates candidate digests, character ranges and
output budgets. Claims outside the pins are filtered; result ordering and metrics
follow retrieval ranking, independently of original read order. An existing
index can miss a selected original; acquisition does not synthesize a hit.
Missing pins, role conflicts and selected-original count/byte overflow raise
without an acquisition receipt or provider search. Scope denial also precedes
original reads. These failures change neither governing state nor a prior
preparation. A later deliberate valid call can succeed without widening scope
or advancing to a newer revision.

Each `get` reads one immutable original. Individual calls may observe different
concurrent appends; selective acquisition does **not** provide a multi-pin
database snapshot. `get` may materialize one whole selected original before
aggregate byte rejection. This reduces unrelated materialization, but is not
a bounded-scratch storage API or a limit on SQLite cache, I/O or execution time.
Use the archive's bounded `select` API when bounded passage storage is needed.

For current *evidence*, `current` requires caller-supplied head pins; labels are
opaque and are never sorted to infer currentness. Neither policy confers
instruction authority. Source correction uses a new archive revision; an old
index can miss that revision until explicitly rebuilt, while the old original
remains available by its exact pin.

The existing `MemoryContext.records(query)` and `MemoryContext.acquire(query,
provider)` retain their all-scope accounting, including for pinned queries.
`records` reads only the query's explicitly allowed scopes.
Record and metadata-inclusive UTF-8 archive byte allowances are aggregate across
all those scopes. Each scope read uses one SQLite snapshot; several scope reads
are not a cross-scope transaction. Archive originals are immutable through the
public API; concurrent appends may be observed on the next read. The validated
retrieval result pins exactly what was observed, without claiming a complete or
globally synchronized archive revision. Archive access policy is caller supplied,
not database authentication. Acquisition receipts are local data values, not
signed permission grants; callers must not fabricate their contents.

## Carry only reviewed search hits

`MemoryContext.prepare(..., hit_choices=None)` preserves automatic consideration
of every supplied acquisition. To send only reviewed occurrences, supply an
explicit tuple of unique `(acquisition_index, hit_index)` pairs in caller order.
These zero-based indexes refer only to the exact immutable `acquisitions` tuple
and its result hit tuples, **not** portable source pins. `()` selects no hits
while retaining the receipts for inspection. Booleans, negative or missing
indexes, malformed pairs and duplicates fail before preparation returns.
Receipt count and choice count cannot exceed the finite `max_candidates` bound.

For example, an exact pinned `Python` search of the archived original
`Python draft only.\n\nUse Python 3.13` returns two hits: `[0,18)` and `[20,35)`.
After reviewing those results, select the second occurrence:

```python
original = Record(Source("chat-1", "release.txt", "r1", "document"),
                  "Python draft only.\n\nUse Python 3.13")
archive.archive((original,))
limits = RetrievalLimits(1, 4000, 4, 2, 1000)
index.rebuild((original,), limits=limits)
query = RetrievalQuery("Python", ("chat-1",), "pinned", limits, (original.source,))
acquired = memory.acquire_pinned(query, index)
receipts = (acquired,)
reviewed = memory.prepare(
    binding, acquisitions=receipts, hit_choices=((0, 1),),
    verify_acquisitions=True, **options,
)
assert reviewed.acquisitions is receipts
quote, = (item.passage for item in reviewed.context.plan.items if item.kind == "evidence")
assert (quote.text, quote.start, quote.end) == ("Use Python 3.13", 20, 35)
```

This example requires that two-hit acquisition, one current project rule and
budgets sufficient for the rule, chosen quote, required history and question.
The default can admit the first hit and report `item_limit` for the second.
Explicit selection instead admits every chosen whole hit or raises `ValueError`
with the budget omission reasons; it never substitutes a different hit or
silently drops a chosen quote. Required current rules, effect facts, history and
input remain required. Text, source role, scope, key, revision and offsets are
unchanged, as are acquisition results and metrics. No requery or index rebuild
occurs. With `verify_acquisitions=True`, **all** hits in all supplied receipts
are still verified, even unchosen hits and with `hit_choices=()`. Selection does
not loosen the verification scan or archive budgets and uses its verified
snapshot without a second read. The default still reports optional omissions.

Preparation sends nothing and selection grants no permission. After separate
authorization, a host can pass `reviewed.context` as `prepared_context` with the
matching current `authority` to `DurableStreamingTurnRunner.run` on the same
journal as its CLI history. See [durable streaming](streaming-store.md) for submission
and recovery. The installed scenario in `tests/test_memory_hit_selection.py`
seeds governed CLI `--durable-stream` history under 3.13, corrects to 3.14, sends
only the reviewed old 3.13 quote, then reopens with `--state-status
--durable-stream`. It checks two publications and no replay against captured
loopback requests and the retained `.state/chosen-memory.sqlite`. Its replies
are scripted protocol evidence, not live-model instruction-following proof.

## Stop historical acquisition

`records`, `acquire` and `acquire_pinned` accept an optional keyword-only
`cancellation=None`. Supply a caller-owned `CancellationToken` to cooperatively
stop acquisition; other values raise `TypeError` before archive access, query
iteration or provider work. Construction and `prepare` do not observe or request
cancellation, and the token never becomes governing authority or stored context.

```python
from plaino.cancellation import CancellationRequested, CancellationToken

stop = CancellationToken(turn_id="memory-stop")
stop.request("Stop history acquisition")  # For example, a host's Stop action.
try:
    memory.acquire_pinned(pinned_query, index, cancellation=stop)
except CancellationRequested as error:
    assert (error.reason, error.turn_id) == ("Stop history acquisition", "memory-stop")

# A later deliberate acquisition has its own scope; no implicit retry occurs.
acquired = memory.acquire_pinned(pinned_query, index, cancellation=CancellationToken())
```

All three operations check at entry. `records` also checks before and after
each scope's public archive read, between records during local aggregate byte
accounting, and before returning the tuple. `acquire_pinned` checks before and
after each exact `get`, and when its lazy original iterator is exhausted before
provider search. Both acquisition methods check before and after `retrieve` and
pass it the same token. [Retrieval](retrieval.md) checks during original
validation and hashing, around candidate pulls, and while ranking and admitting
passages. If a reader requests cancellation while yielding a candidate, retrieval
closes the acquired iterator synchronously when it supports `close`, without
pulling another candidate. An observed request raises `CancellationRequested`
with the token's original reason and turn identity. If cleanup also fails, its
error is the explicit cause. No completed prefix or acquisition receipt is
returned. Exact pins, original bodies, current rules and
previous preparations are preserved. Omitting the token preserves existing
results, accounting and ordering.

SQLite reads and arbitrary blocking provider calls remain synchronous. Injected
providers still implement `search(query)`; a blocked search, iterator pull or
close must return control before acquisition can exit. Local archive accounting
checks occur between records, not within one field's encoding. A concurrent
request just after a checkpoint can race the next operation. Cancellation does
not undo provider effects, retry, replay or establish remote stop. These methods
do not mark the token stopped, unknown or closed, clear existing observations,
or reconcile unresolved durable effects.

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
the source checkout, including selective acquisition from a reopened archive
whose unrelated originals exceed its allowance. Selective regressions observe
public archive calls backed by real SQLite, verify literal old instructions as
evidence under corrected governing instructions, and cover empty pins, denied
scopes, pre-read count admission, metadata-inclusive UTF-8 byte overflow,
missing/role-conflicting pins, stale provider claims and subsequent valid calls.
A commit between two exact reads demonstrates the absence of a multi-pin
snapshot while preserving the first immutable original.
Cancellation regressions use reopened SQLite stores and delegated public reads
to stop after one scope or exact pin, reject pre-cancelled calls before reads,
stop during original validation or the first candidate pull, and reject a
synchronous provider's otherwise valid result after cancellation.
They retain originals, current authority, earlier preparation and unknown-effect
evidence. The isolated installed-wheel probe rejects a pre-cancelled acquisition,
closes a cancelled candidate reader and succeeds with a fresh explicit token.
These fixtures establish protocol, persistence and composition behavior. They
do not establish real-model competence, semantic recall, model obedience to
quoted instructions or remote effect outcomes, and do not replace configured
verification of the merged installed product.
