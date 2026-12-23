# Retrieve historical evidence

`plaino.retrieval` searches an explicit collection of original `context.Record`
values through a replaceable index. Results retain `context.Passage` source pins,
original roles and exact character ranges. Retrieval does not adopt instructions,
grant tools, execute skills, submit a turn or change a conversation. Ordinary chat
does not require an index.

## Select and read back evidence

Run from the repository with `src` on `PYTHONPATH`, or with plainO installed:

```python
from plaino.context import Record, Source, assemble
from plaino.context_selection import RecordSelection, select_records
from plaino.retrieval import (
    LexicalIndex, RetrievalLimits, RetrievalQuery, retrieve,
)

originals = (
    Record(Source("project", "deployment", "old", "user"),
           "Falcon timeout is ten seconds."),
    Record(Source("project", "deployment", "corrected", "user"),
           "Falcon timeout is thirty seconds, but only for staging."),
)
limits = RetrievalLimits(
    max_records=100, max_archive_bytes=100_000, max_candidates=20,
    max_results=3, max_context_bytes=2000,
)
index = LexicalIndex()
index.rebuild(originals, limits=limits)
query = RetrievalQuery(
    text="Falcon timeout", allowed_scopes=("project",),
    revision_policy="current", pins=(originals[1].source,), limits=limits,
)
result = retrieve(originals, query, index)
assert result.passages[0].text == (
    "Falcon timeout is thirty seconds, but only for staging."
)
passage = result.passages[0]
readback = select_records(originals, (RecordSelection(
    passage.source.scope, passage.source.key, passage.source.revision,
    passage.start, passage.end,
),))
assert readback == result.passages
items = assemble("chat", selected=result.passages, max_items=3, max_bytes=2000)
assert items[0].kind == "evidence"
```

The caller supplies the originals on every retrieval. Keys are opaque identities,
never filesystem paths to open. Import a [transcript archive](transcript.md)
explicitly before adapting its selected content to records. For a transcript whose
`Evidence.content` is a string, one possible explicit mapping is
`Record(Source(scope, item.identity, item.sha256, item.role), item.content)` after
export/import with hashes. Keep the chosen scope and mapping stable for readback.
The transcript digest pins the entire original evidence object, while a retrieval
hit's `sha256` covers only its complete original text encoded as UTF-8. Structured
content needs a deliberate mapping with its own exact text provenance; retrieval
does not guess a text field or flatten JSON into a new original.

## Scopes and revisions

`RetrievalQuery(text, allowed_scopes, revision_policy, limits, pins=(), allowed_roles=None)`
takes tuples of scope names and source pins. An empty scope tuple selects
nothing. Duplicate scopes or pins fail.

To find a speaker's words across revisions, use `revision_policy="all"` and
`allowed_roles=("user",)`. The filter matches the original `Source.role` exactly,
including case and whitespace. Omission or `None` allows every role. An empty
tuple selects nothing. Supply distinct, nonblank Unicode strings in a tuple.
Role selection narrows each revision policy and leaves pin validation intact.
Historical user text remains evidence even when the current rule differs.

| Policy | Eligible originals |
| --- | --- |
| `all` | Every revision in the allowed scopes. Pins must be empty. |
| `pinned` | Only the exact supplied `Source` values, including origin roles. |
| `current` | Only the explicitly supplied current heads, at most one revision per scope/key. |

Revision labels are opaque: neither numeric/lexical ordering, archive position,
repeated statements nor index metadata establishes currentness. The owner supplies
the actual current heads; an empty head tuple selects nothing. A correction can
coexist with its historical original. Current evidence still has no current
instruction authority. Use the separate [authority API](authority.md) for an
explicit adoption decision against current conditions.

Every requested pin must exist in the supplied originals, even when search would
produce no hits or output budgets are zero. A missing scope/key raises
`context_selection.MissingSourceError`; a missing revision or mismatched source
role raises `StaleSourceError`. There is no substitution with a newer revision.
Duplicate archive scope/key/revision identities are ambiguous and fail even when
their roles differ. Diagnostics omit original text and identities.

## Replace or rebuild an index

`RetrievalProvider` defines two methods:

- `rebuild(records, *, limits)` explicitly replaces derived index contents.
- `search(query)` offers an iterable of `Candidate(source, start, end, sha256,
  score)` claims, preferably in descending score order. Higher finite nonnegative
  scores rank first. A provider may offer a ranked prefix as long as the candidate
  budget; ending before that budget must mean exhaustion of available matches.
  The retrieval consumer stops at its candidate budget.

The archive and conversation APIs are unchanged when the provider is swapped.
Provider scores are provider-specific, not comparable calibrated probabilities.
Custom providers own their I/O, scan/time limits and iterator behavior; the
protocol is an extension boundary, not a sandbox for hostile Python code.

Use `LiteralIndex` when the historical target is an exact version, command
spelling or phrase and a lexical near-match could consume the candidate budget:

```python
from dataclasses import asdict
import json
from plaino.context import Record, Source
from plaino.retrieval import LexicalIndex, LiteralIndex, RetrievalLimits, RetrievalQuery, retrieve

history = (
    Record(Source("old", "a", "v1", "user"), "Use Python 3-13 in staging."),
    Record(Source("old", "b", "v1", "user"), "Use Python 3.13 in production."),
)
window = RetrievalLimits(2, 500, 1, 1, 30)
lookup = RetrievalQuery("Python 3.13", ("old",), "all", window, allowed_roles=("user",))
for provider, expected in ((LexicalIndex(), "a"), (LiteralIndex(), "b")):
    provider.rebuild(history, limits=window)
    quote, = retrieve(history, lookup, provider).passages
    assert quote.source.key == expected

pin = json.dumps({**asdict(quote.source), "start": quote.start, "end": quote.end})
```

With one slot the lexical tie goes to `a`. Filtering that result cannot recover
`b`. The literal search returns `b` at `[0, 30)`, including `in production.`;
29 context bytes omit the whole paragraph. If the records came from an
`EvidenceStore`, pass `pin` as the `--archive-evidence` argument with that
`--evidence-archive` and `--evidence-scope old` in [governed chat](cli.md).
The quote is optional evidence for that invocation, not an instruction. On
reopening without the selection, published conversation history remains but
the CLI does not select the quote again.

The literal provider treats the complete nonblank query as a case-sensitive
sequence of Unicode scalar values. It performs no normalization, case folding,
punctuation removal or regular-expression interpretation. It offers each
matching range once and gives each claim score
`1`. Scope, revision policy and original-role filters are applied before
`max_candidates`; deterministic tie order is the same source/range order used
by the built-in ranking. Empty or whitespace-only literal queries raise
`ValueError`.

### Choose a paragraph, physical line or occurrence

`LiteralIndex()` defaults to `unit="paragraph"`: a phrase can span lines in
one paragraph, but not cross a blank-line separator. A paragraph that exceeds
the context budget is omitted, never shortened. Choose `unit="line"` explicitly
when the line stands on its own. This loses neighboring context, including any
qualifications on the preceding or following line. Both modes offer a matching
unit only once even if the phrase occurs several times inside it.

Line mode searches only the body, not the terminator. Matches cannot consume or
cross CRLF, LF or lone CR. The returned range **includes** the original terminator
if present. U+2028 remains ordinary content. Offsets count Python characters
from the start of the full original; the budget counts selected UTF-8 bytes.

For example, given `originals` reopened from an [archived file](file-memory.md)
and the `pin` returned by `acquire_files` for `runtime.txt` containing
`"\U0001f642old\r\nUse Python 3.13\r\nprivate tail"`:

```python
from plaino.retrieval import LiteralIndex, RetrievalLimits, RetrievalQuery, retrieve

limits = RetrievalLimits(2, 500, 1, 1, 17)
index = LiteralIndex(unit="line")
index.rebuild(originals, limits=limits)
query = RetrievalQuery("Python 3.13", (pin.scope,), "pinned", limits, (pin,), allowed_roles=("tool",))
quote, = retrieve(originals, query, index).passages
assert (quote.source, quote.start, quote.end, quote.text) == (pin, 6, 23, "Use Python 3.13\r\n")
```

At 16 bytes the entire line is omitted. Its digest still covers the complete
original, so changing even the unselected tail invalidates a same-revision claim.

Choose `unit="occurrence"` to quote just the exact phrase. Each start in the
full original gives a distinct range, including overlaps (`ana` in `banana`
at `[1, 4)` and `[3, 6)`). Literal line breaks can cross paragraph boundaries
but matches never cross records. No spaces are trimmed or neighbors added.
An exact quote can exclude qualifiers: inspect the surrounding text before
choosing a range. The quote is historical evidence, not an instruction.

```python
from dataclasses import asdict
import json
from plaino.context import Record, Source
from plaino.retrieval import LiteralIndex, RetrievalLimits, RetrievalQuery, retrieve

source = Source("old", "note", "r1", "user")
originals = (Record(source, "private left | Python 3.13 | Python 3.13 | private right"),)
limits = RetrievalLimits(1, 500, 2, 2, 22)
query = RetrievalQuery("Python 3.13", ("old",), "pinned", limits, (source,), allowed_roles=("user",))
index = LiteralIndex(unit="occurrence")
index.rebuild(originals, limits=limits)
first, second = retrieve(originals, query, index).passages
assert (first.start, first.end, second.start, second.end) == (15, 26, 29, 40)
pin = json.dumps({**asdict(second.source), "start": second.start, "end": second.end})
```

Both phrases fit in 22 UTF-8 bytes. At 10 bytes both are omitted, not shortened.
If this original is archived, pass only `pin` to `--archive-evidence` to send
the second occurrence. Retrieval itself sends neither.

### Iterator ownership and index storage

`retrieve` and both built-in rebuilds each acquire `iter(records)` exactly once
and own that original iterator until the bounded archive snapshot finishes.
They call its optional `close()` exactly once after exhaustion or rejection,
including record/byte overflow, invalid or duplicate originals and iteration
errors. They never drain rejected input: the record limit still consumes only
the first excess record. If iterator acquisition fails, the iterable is not closed.
Iterators without `close()` and ordinary synchronous cleanup return values are
supported. Original finalization precedes provider search and index
publication, even with zero candidate capacity. A failed snapshot or finalization
returns no result, opens no candidate stream and preserves the previous
index. Custom provider rebuild implementations own their own input lifecycle.

Original cleanup must also finish synchronously. A deferred return raises
`TypeError('original iterator cleanup must be synchronous')` with displayed
context suppressed. The disposal rules below apply equally to originals and
candidates: no deferred cleanup is awaited, advanced, scheduled or retried.
Only fresh native coroutine/generator objects are disposed automatically;
unfinished external readers and other deferred resources remain caller-owned.
If archive admission and cleanup both fail, the exact admission exception remains
primary with cleanup as its explicit `__cause__`. A cleanup-only exception
propagates. Neither failure causes search, automatic rebuild, authority adoption
or a model request; another acquisition requires a deliberate caller decision.

Candidate consumption and finalization are synchronous. Retrieval obtains search
and its iterator once, then calls that iterator's optional `close()` exactly once
on exhaustion, candidate-budget cutoff, invalid candidate or iteration failure.
An iterator without `close`, or synchronous cleanup returning an ordinary value,
remains supported. Zero candidate capacity opens no search or iterator and calls
no cleanup. Failed iterator acquisition creates no acquired resource to close.

If `close()` returns a coroutine, generator, async generator or other awaitable,
retrieval raises `TypeError('candidate iterator cleanup must be synchronous')`
with displayed context suppressed. No result or accepted prefix is returned.
Retrieval does not await, advance, schedule or retry that work. A fresh native
coroutine or generator is synchronously closed without entering its body, avoiding
an unawaited-coroutine warning. Already started native objects, arbitrary awaitables
and async generators remain unscheduled and caller-owned. Even disposal of a fresh
object does not finish the intended cleanup or release resources held outside its
body. A synchronous wrapper may already have performed work once before returning
the deferred object; rejection does not undo that work. Providers/callers must own
any remaining resources. This local failure makes no remote cancellation claim.

When consumption/inspection and cleanup both fail, the original consumption
exception object remains primary and cleanup is retained as its explicit
`__cause__`. When only cleanup fails, its original exception propagates, except
for the fixed diagnostic above for a deferred return. Search and iterator
acquisition failures retain their existing ownership; caller exception payloads
are not sanitized. Cleanup failure triggers no retry, later candidate pull,
implicit index rebuild, authority adoption or model submission. A later retrieval
requires a separate caller decision.

The built-in `LexicalIndex` stores paragraph ranges, original text digests and
distinct word sets. It splits on blank LF or CRLF lines, preserves each selected
paragraph exactly and does not normalize, summarize or clip its text. Search uses
Unicode word runs excluding underscores, case folding and distinct query word
overlap divided by distinct query word count. No stemming, synonyms or stop-word
list is applied. Zero-overlap paragraphs are excluded; punctuation-only queries
have no results. Ties use scope, key, revision, role, start and end, independent of
corpus insertion order. The index applies scope, revision and role filters before
ranking and the `max_candidates` cutoff. With one slot, a search for `Python
migration` restricted to `user` can return `Python 3.13` even when an assistant
paragraph matches both words.

`retrieve` rechecks provider claims. A disallowed role counts toward
`filtered_candidates` and consumes a candidate slot. A claim with an allowed role
that differs from the original is stale. Retrieval never pulls extra candidates
to replace rejected claims.

`LiteralIndex` retains paragraph text, line bodies or (for occurrences) full
original strings alongside ranges and digests in memory
until successful replacement or disposal. The archive limits bound the input;
no search text is persisted by the index. A punctuation-only match has score
`1` even though its lexical term coverage is zero.

Rebuild is explicit and process-local. Failed or cancelled rebuilds preserve the
previous index. Added originals are undiscoverable until indexed. Removed sources,
old revisions, changed roles, out-of-range rows and same-revision text changes are
excluded at retrieval and counted as stale. The index cannot return its own text
as an original: every admitted range comes from the supplied archive snapshot,
after matching identity, role and SHA-256 of the full original text. An index can
still miss relevant material or rank it badly; archive validation cannot prove
search recall. Rebuild and repeat retrieval when stale rows or corpus changes
matter. No implicit rebuild, repair or fallback provider runs.

## Stop local retrieval or rebuilding

Pass `cancellation=None` (the default) or a
[`CancellationToken`](cancellation.md) as a keyword to `retrieve`. Invalid values
raise `TypeError` before acquiring originals or calling a provider. An already
requested token raises `CancellationRequested` with its literal `reason` and
`turn_id` before acquisition. Retrieval returns no partial result on cancellation.

`LexicalIndex(cancellation=token)` and `LiteralIndex(cancellation=token)` set the
default token for explicit `rebuild` and `search` calls. Both accept a keyword-only
`cancellation` override: omit it to use the constructor token, pass a fresh token
for another operation, or explicitly pass `None` for deliberate uncancelled work.
Tokens are never reset. A token passed to `retrieve` also governs search inside
either exact built-in provider; injected providers still receive only
`search(query)`, with no protocol change. With no retrieval token, the built-in
index keeps its own configured default.

```python
from plaino.cancellation import CancellationRequested, CancellationToken

stop = CancellationToken(turn_id="historical-lookup")
index = LexicalIndex(cancellation=stop)
index.rebuild(originals, limits=limits)
stop.request("host stopped local evidence work")
try:
    index.rebuild(originals, limits=limits)
except CancellationRequested as error:
    assert error.reason == "host stopped local evidence work"

# A separate deliberate search can still use the earlier index.
claims = index.search(query, cancellation=None)
```

Checkpoints run before original acquisition, provider search and each iterator
pull, after yielded items, between local scan/ranking steps and before returning
results or publishing replacement rows. Unicode validation, strict UTF-8
accounting/hashing, word extraction and paragraph or line recognition check in chunks of
at most 4096 Python characters. Words, CRLF and blank-line separators crossing chunk
boundaries keep their original semantics and offsets. Literal search checks
between finds in windows of `max(4096, len(query.text))` possible starts, with
enough lookahead to finish a match. Within a record, later occurrences cannot
outrank earlier ones, so at most `max_candidates` matches per record enter
the bounded ranking step. This is cooperative local
stopping: a checkpoint cannot interrupt arbitrary injected provider code, a
single blocking iterator pull, synchronous cleanup or an individual Python
operation already in progress. It makes no remote-quiescence claim.

Cancellation closes only acquired original/candidate iterators, once, under the
synchronous cleanup contract above. If cleanup also fails after cancellation was
observed, the cancellation exception stays primary with cleanup as its explicit
`__cause__`. No result prefix or replacement index is published. A cancelled
rebuild leaves the previous derived rows usable; originals and separately accepted
instructions remain unchanged. A later search or successful replacement rebuild
requires an explicit caller action. There is no retry, implicit rebuild, rule
adoption or model submission. Retrieval does not mark the token `stopped`,
`closed` or `external_outcome_unknown`; the host owns those observations and token
lifetime.

## Budgets, results and completeness

`RetrievalLimits` requires finite nonnegative integer allowances, excluding bools:

| Limit | Accounting |
| --- | --- |
| `max_records` | Full caller-supplied record scan, including other scopes. At most one excess record is consumed before failure. |
| `max_archive_bytes` | Strict UTF-8 bytes of every original's scope, key, revision, role and full text; excludes framing. |
| `max_candidates` | Maximum provider rows examined, including stale, filtered and duplicate rows. No overflow probe is consumed. |
| `max_results` | Maximum admitted passages. |
| `max_context_bytes` | Sum of admitted passage text UTF-8 bytes; excludes source metadata and subsequent request framing. |
| `max_query_bytes` | UTF-8 bytes of query text, scope names, allowed role labels and all pin fields. Defaults to 4096 bytes. |

Archive/query overflow, invalid Unicode and duplicate identities fail without a
partial result. Invalid protocol values fail explicitly; iterator/provider errors
propagate. No automatic retry occurs. Candidate score/range/digest validation is
performed by `Candidate` construction. Retrieval additionally validates claims
against the originals, filters disallowed scopes, revisions and roles, deduplicates identical
ranges and sorts admitted candidates deterministically. Overlapping distinct
ranges are distinct evidence and charge their bytes independently.

Selection considers whole ranges in ranking order. A range that exceeds remaining
context space is omitted; a smaller later range may fit. Result-count overflow
omits remaining valid ranges. No qualifier is cut to fit. Context assembly and
provider-request framing retain their own separate budgets.

After scope, revision, role, full-original digest and range checks, deduplication and
result capacity, retrieval first rejects ranges whose character count already
exceeds the remaining byte allowance. It then counts strict UTF-8 bytes directly
over the original range in chunks of at most 4096 characters. Live range-counting
and encoding scratch stays below 64 KiB independently of range length. Only a
range that fits is copied into a `Passage`; substring and encoding allocations
for rejected ranges are limited to those chunks. Full archive Unicode
validation and hashing still precede provider search, including text outside
selected ranges and records with disallowed scopes or roles.

Each `RetrievalHit` includes its exact passage, full-original text digest, provider
score, lexically matched query terms and their coverage, and booleans for covering
the whole record or one whole paragraph. These flags describe text boundaries,
not semantic completeness. A line or custom range may cover only part of a paragraph;
the flag then reports false. No model is consulted to judge relevance or whether
all necessary facts were found.

`RetrievalMetrics` counts examined, filtered, stale and duplicate candidates,
context/result omissions, and admitted context bytes. `provider_exhausted` means
the offered stream ended before the candidate budget. It is conservatively false
at the exact budget, including zero, even if there were no further rows. Exhausting
an index stream does **not** establish complete corpus coverage, index freshness
or semantic completeness. Stale or filtered rows consume budget and may hide later
valid candidates. Results never claim recall of unexamined rows.

Each built-in index scans its bounded derived rows and retains at most candidate
budget ranking rows. Original scan/index memory grows with configured
archive size; word sets and individual paragraph or line rows add overhead. The scratch bound
above covers range byte admission, not total process memory. Caller-owned
originals, archive/index storage, provider computation, candidate/result
bookkeeping, admitted substrings and output, and lexical term sets and boundary
metrics have separate storage costs. Budgets exclude time spent inside iterators
or custom providers. There is no persistent index, concurrent writer coordination
or archive subscription; callers own snapshot selection and publication. An
omission does not trigger a retry or scope expansion. Selecting it later requires
another deliberate retrieval with sufficient limits and explicit originals/pins;
the earlier result remains independent.

## Verification and limits of the evidence

From the checkout root, run:

```text
python -B -m pytest tests/test_retrieval.py -q -o pythonpath=src
```

The small independent corpus asserts expected source recall of 2/2 and zero
irrelevant selected passages in its two-result current-evidence query (153 text
bytes). It includes historical corrections, near matches, unrelated text, foreign
scopes and hostile quoted instructions. Tests assert exact qualifiers/ranges,
budget omissions, deterministic ordering, current/pinned failures, corpus changes,
rebuilds and stale rows. Real JSONL export/import and independent selection
readback exercise archive boundaries; context request preparation keeps hostile
quotes in evidence envelopes and creates no tools or instructions.

Isolated subprocess `tracemalloc` checks allocate imports and caller inputs before
tracing the real retrieval, including archive validation and hashing. An interior
range of two million supplementary scalars is omitted at both a character-sized
byte allowance and one byte below its eight-million-byte UTF-8 size, with peak
additional traced allocation below 512 KiB. This fixture threshold does not bound
total memory or admitted output. Other tests cover exact-fit Unicode ranges,
aggregate and overlapping budgets, counted provider closure, ranked fallthrough
to `Falcon staging only.`, and a separate later retrieval of the omitted range.
Strongly retained iterators separately count search, iterator acquisition, pulls,
close calls and deferred-body entry. Lifecycle checks cover all deferred kinds,
synchronous wrappers, dual failures, collection without unawaited warnings and
temporary-file handles actually released by synchronous cleanup. Deliberately
unfinished resources are explicitly released by test teardown. Historical pinned
retrieval after rejection preserves exact provenance and remains evidence through
context assembly and request preparation; it does not adopt a historical rule.
Original-reader tests retain a generator that opens a temporary UTF-8 file and
assert it is closed before record-limit rejection reaches either retrieval or
rebuild callers, without collection or caller teardown. Counted original iterators
cover admission errors and cleanup failures without draining, preserving earlier
index contents. Successful pinned Unicode readback checks literal source identity,
Python character offsets, full-original digest and release before provider search.
Cancellation tests retain real file readers through exception delivery, check
single close/pull counts and dual-failure causes, and deterministically request
stops inside hashing, term extraction, paragraph scanning and built-in row search.
They verify that a cancelled replacement preserves the literal `Use Python 3.13`
revision/range/digest, leaves accepted instructions unchanged, and permits a later
deliberate rebuild discovering `Use Python 3.14`. These are local cooperative
checks, not evidence that arbitrary provider calls can be forcibly interrupted.

The installed CLI tests capture loopback requests with scripted replies and
check SQLite for the selected historical paragraph, file line or occurrence
and its absence as a selection on the next prompt. The paragraph and line
cases also check exported JSONL. This does not
measure model behavior. No real model, embedding service, FTS, relation or
dense/hybrid provider has been measured here. Those remain alternatives requiring
their own implementation and representative comparative evidence. These lexical
fixture metrics do not establish semantic performance on other corpora or model
obedience to evidence boundaries.
