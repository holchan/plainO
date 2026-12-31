# Optional procedural skills

`plaino.skills` lists, discovers and acquires caller-selected procedural sources.
Acquisition returns original `Record` values and provider-declared applicability; it does not
put them into context. The host chooses whether and which exact ranges are
admissible guidance. Ordinary direct chat has no dependency on this API.

Run this example with the package installed or `src` on `PYTHONPATH`:

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from plaino.context import Record, Source, assemble
from plaino.context_selection import RecordSelection, select_records
from plaino.context_request import prepare_context_request
from plaino.skills import (
    MemorySkillProvider, Skill, SkillDescriptor, TranscriptSkillProvider,
    acquire_skill, discover_skills, skill_evidence,
)
from plaino.transcript import Limits, export_jsonl

source = Source("reporting", "csv-totals", "2", "document")
original = Record(source, "Read each amount and sum all rows.")
support = Record(Source("examples", "ledger", "1", "user"), "19 + 23 = 42")
skill = Skill(SkillDescriptor("team-handbook", source, ("csv-total",)),
              original, (support,))
provider = MemorySkillProvider("team-handbook", (skill,))

descriptor, = discover_skills(provider, scope="reporting", applicability="csv-total",
                              max_scanned=10, max_skills=2, max_metadata_bytes=4096)
acquired = acquire_skill(provider, descriptor, applicability="csv-total",
                         max_records=2, max_bytes=1024)
assert acquired.record.text == "Read each amount and sum all rows."

# The host explicitly admits these sources as evidence, retaining their pins.
passages = select_records((acquired.record, *acquired.supporting), (
    RecordSelection("reporting", "csv-totals", "2", 0, len(original.text)),
    RecordSelection("examples", "ledger", "1", 0, len(support.text)),
))
context = assemble("chat", selected=passages, max_items=2, max_bytes=1024)
request = prepare_context_request("chat", context, model="example-model",
                                  max_items=2, max_bytes=4096)
assert request.payload["instructions"] == ""
assert [item.kind for item in context] == ["evidence", "evidence"]
# Preparing this request does not send it to a model.

# Persistence is a separate, deliberate archive operation.
limits = Limits(max_records=10, max_bytes=100_000, max_record_bytes=10_000)
with TemporaryDirectory() as directory:
    path = Path(directory) / "skills.jsonl"
    export_jsonl((skill_evidence(acquired, identity="handbook/csv-totals/2"),),
                 path, limits=limits, include_hashes=True)
    archive = TranscriptSkillProvider("team-handbook", path, limits=limits)
    assert acquire_skill(archive, descriptor, applicability="csv-total") == acquired
```

## Pins, applicability and providers

`SkillDescriptor(provider, source, applicability)` has a stable provider identity,
an existing `Source(scope, key, revision, role)` and a nonempty tuple of distinct
applicability tags. `Skill(descriptor, record, supporting=())` retains the exact
procedural record plus a tuple of supporting `Record` values. Text, original role,
Unicode code points, line endings and supporting source revisions are preserved.
These are the context module's original evidence types, not a second memory store.

`SkillProvider` is a small structural protocol: `identity`, `list(scope)` and
`read(source)`. The host supplies a trusted adapter. `MemorySkillProvider` uses an
explicit tuple of skills without global state. `TranscriptSkillProvider` opens
only the supplied JSONL archive, using [transcript limits and integrity
checks](transcript.md). Each list/read operation rereads a dedicated catalogue
and checks revision labels, not body digests. For a literal file pin, use
[single-event selection](#select-one-event-from-a-mixed-transcript).

`list_skills(provider, *, scope, max_skills=100, max_metadata_bytes=65536,
cancellation=None)` returns
descriptors for exactly the requested scope. It does not acquire contents. Multiple
revisions of the same source remain separate entries; duplicate scope/key/revision
pins fail as ambiguous, even with different roles. There is no latest-revision
ordering or automatic search across providers/scopes. The caller explicitly picks
a descriptor and provider, including when choosing alongside world-access tools.

`discover_skills(provider, *, scope, applicability, max_scanned=100,
max_skills=100, max_metadata_bytes=65536, cancellation=None)` is an opt-in, metadata-only exact-tag
filter over `provider.list(scope)`. It returns matching descriptors in catalogue
order, preserving provider, source role, scope and opaque revision. For example,
`drawing/r1` tagged `draw`, followed by `totals/r1` and `totals/r2` tagged
`csv-total`, returns both totals pins with `max_scanned=3` and `max_skills=2`.
It does not rank, choose a latest revision, read contents or activate procedures.
The host explicitly chooses a returned descriptor for `acquire_skill`.

## Browse a larger catalogue in pages

`discover_skill_page(provider, *, scope, applicability, limit,
max_page_metadata_bytes, max_scanned=1000, max_scan_metadata_bytes=1000000,
continuation=None, cancellation=None)` browses metadata without acquiring bodies.
Existing listing and discovery retain their whole-result semantics.

```python
from plaino.skills import discover_skill_page

old_source = Source("reporting", "csv-totals", "1", "document")
old = Skill(SkillDescriptor("team-handbook", old_source, ("csv-total",)),
            Record(old_source, "Read the first amount only."))
catalogue = MemorySkillProvider("team-handbook", (skill, old))
query = dict(scope="reporting", applicability="csv-total", limit=1,
             max_page_metadata_bytes=64)
first = discover_skill_page(catalogue, **query)
assert first.descriptors == (descriptor,) and not first.exhausted
last = discover_skill_page(catalogue, **query, continuation=first.continuation)
assert last.descriptors == (old.descriptor,) and last.exhausted
selected = acquire_skill(catalogue, last.descriptors[0], applicability="csv-total")
assert selected.record == old.record
```

The immutable `SkillPage` contains a tuple of immutable `descriptors`, an explicit
`exhausted` flag and a `SkillContinuation` only when another match remains.
Matches retain catalogue order, including different opaque revisions of one key.
`limit` must be a positive integer. Byte and scan limits must be nonnegative
integers; booleans are rejected. Scope and applicability are exact nonblank
Unicode scalar strings, without normalization. Invalid configuration is rejected
before provider access.

Each emitted descriptor independently charges strict UTF-8 bytes of provider,
source scope/key/revision/role and every tag, including repeated strings. Framing
is excluded. Only whole descriptors are admitted; exact fits succeed. Matching
count or byte capacity can end a nonempty page. If the next descriptor cannot fit
an empty page, the fixed `ValueError` is
`next skill descriptor exceeds max_page_metadata_bytes; increase the page allowance`.
Increase that allowance and deliberately retry; no empty nonterminal page is
returned. No matches returns an empty exhausted page, even with zero page bytes.

Every page validates the **complete** finite catalogue, including nonmatches and
the tail after page capacity: descriptor types, provider/scope, unique
scope/key/revision pins, scan count and all metadata bytes. `max_scanned` permits
at most one excess pull to detect overflow; metadata scanning stops at its first
overflow, without copying or inspecting the remaining tags of that descriptor.
An infinite catalogue therefore fails within the scan allowance.
`max_scan_metadata_bytes` is separate from the page allowance. A malformed tail
invalidates the requested page instead of publishing a successful prefix.

Continuation binds the exact provider, scope, applicability, next matching
position and SHA-256 digest of the complete ordered descriptor metadata. The
versioned digest uses descriptor field counts and UTF-8 byte-length prefixes, so
field/tag/descriptor boundaries are unambiguous. A separate SHA-256 checksum
binds that digest to the provider, scope, tag and next matching position. Pass
the continuation back unchanged. The checksum catches a spliced query or position
even when that position is in range. Both hashes exclude page capacities.
A fresh provider instance with identical identity and ordered metadata can reuse
the continuation; capacities may change. Reuse returns the same page for the same
capacities. Metadata changes, removals and reordering invalidate it, even for
nonmatches. Bodies are excluded from this metadata digest; providers still must
not reuse altered body pins. The hashes detect inconsistent state. Anyone can
recompute them, so they provide no authentication or permission.

Malformed state, cross-query/provider reuse, out-of-range positions and catalogue
changes raise `SkillContinuationError` (`ValueError`). No state is clamped,
silently restarted or replaced with a latest revision. Correct invalid state or
explicitly begin a new browse with `continuation=None`, then select a pin anew.

Paging owns only the iterator successfully acquired from `provider.list(scope)`.
It releases that iterator synchronously on success, stale continuation, scan or
page overflow, malformed tail, iteration failure and cancellation, preserving
the original failure as primary if cleanup also fails. It uses the same close,
deferred-cleanup rejection and cooperative cancellation contract described below.
Cancellation checks surround pulls, metadata processing and return; blocking
provider calls are not interrupted. Provider internals may load a bounded archive
(as `TranscriptSkillProvider` does). This operation bounds returned metadata and
explicit scan work, not arbitrary injected-provider allocation.

## Exact acquisition

`acquire_skill(provider, descriptor, *, applicability, max_records=100,
max_bytes=1000000, cancellation=None)` requires exact applicability tag membership before reading.
Tags are provider declarations, not a semantic suitability judgment. A changed
provider, scope, role, revision or applicability declaration is rejected. The old
pinned skill can coexist with its correction without either overwriting the other.
Revision labels are opaque assertions, not authentication or content hashes;
providers must not reuse a pin for altered text. Optional transcript hashes detect
changes relative to their digest, not authenticity. Provider identity is retained
and checked for consistency, not cryptographically attested.

### Keep only chosen supporting originals

Use `select_skill_records` when a procedure and one example fit but the entire
bundle does not. Supply the exact `Source` pins from a reviewed manifest or a
previous inspection of `skill.supporting`. Discovery lists procedures and tags,
not their supporting pins. Continuing the reporting example:

```python
from plaino.skills import select_skill_records

appendix = Record(Source("examples", "appendix", "1", "document"), "x" * 4096)
manual = MemorySkillProvider("team-handbook", (
    Skill(descriptor, original, (appendix, support)),
))
ledger = Source("examples", "ledger", "1", "user")
records = select_skill_records(
    manual, descriptor, applicability="csv-total", supporting=(ledger,),
    max_scanned=2, max_metadata_bytes=64, max_records=2, max_bytes=128,
)
assert records == (original, support)
```

The result is a tuple of whole original `Record` values, not a smaller `Skill`.
The procedure comes first; `supporting=()` keeps only that procedure. Otherwise
the remaining records follow caller order. Scope, key, revision **and role**
must match. Repeating a scope/key/revision, even with a different role, is
ambiguous in the request or anywhere in the bundle, including the procedure.
A missing or stale pin fails the entire selection without fallback or retry.

All four limits are required nonnegative integers. `max_scanned` counts every
supporting record; `max_metadata_bytes` sums their scope, key, revision and role
fields in strict UTF-8, including excluded records. Separately, `max_records`
counts returned records. `max_bytes` charges the descriptor once, the selected
support labels and all returned text in strict UTF-8. Excluded bodies cost no
result bytes. Both budgets must fit; neither truncates a record.

The provider still reads one complete `Skill`. Provider I/O, adapter allocation
and transcript file limits are separate. Optional `cancellation` is cooperative.
Selection neither adopts instructions nor grants tools. To send evidence, choose
passages, inspect their admission in the prepared context and explicitly submit
the turn. Admission does not establish that a model followed the procedure.

## Bounds and failures

Listing, discovery, paging and acquisition accept an optional keyword-only `CancellationToken` from
`plaino.cancellation`. Other values raise `TypeError` before provider identity,
listing, reading or iterator access. An already requested token raises
`CancellationRequested` with its literal `reason` and `turn_id`, without entering
the provider. Omitting the token preserves ordinary calls and provider protocols.
For example, a host can pass its existing token as
`acquire_skill(provider, descriptor, applicability="csv-total", cancellation=token)`.

Listing and discovery check before listing, acquiring the catalogue iterator,
each iterator pull, consuming a yielded descriptor and returning. Cancellation
releases only an acquired iterator through the same single synchronous `close`
boundary described below; it returns no partial catalogue. A cleanup failure,
including deferred cleanup rejection, remains the cancellation exception's
explicit cause. Cancellation requested during successful cleanup is checked
before returning, too. Cancellation before iterator acquisition leaves resource
ownership with the provider.

Acquisition checks before and immediately after `read`, between supporting
records, between 4,096-character metadata/body validation chunks, around existing
selection validation and before returning. A provider that requests cancellation
while returning the selected old revision yields no completed skill, retry or
latest-revision fallback. Selection validation still owns pin ambiguity, Unicode
and range admission. Original records and archive bytes remain unchanged.

These checkpoints stop local consumption cooperatively. They do not interrupt
blocking synchronous provider code, `list`, `read`, iterator pulls or cleanup;
a request made during such a call is observed after it returns successfully.
Provider failures still propagate. The host owns the token and any local-stop
observation; these APIs neither close it nor claim remote stop. Cancellation does
not execute procedures, adopt instructions or undo provider side effects.

Except for paging's positive `limit`, all limits accept nonnegative integers,
excluding booleans. Invalid limits fail
before adapter calls; listing also validates scope and provider identity before
requesting a catalogue. Listing counts descriptors and the strict UTF-8 bytes of
their provider, source fields and applicability tags, including repetitions. It
performs at most `max_skills + 1` iterator pulls, consumes at most one excess
descriptor and returns no partial catalogue. It never calls `read`.

Discovery additionally validates the applicability tag before any provider
access. `max_scanned` independently bounds all inspected descriptors, while
`max_skills` bounds only matches. Every scanned descriptor, including nonmatches,
must have a valid descriptor type, matching provider and scope, a unique source
pin and admitted metadata. Nonmatching metadata charges the same aggregate byte
budget. Duplicate pins fail even when neither entry matches. Inspection continues
past a full matching capacity to detect later matches or invalid entries; it
never returns a successful prefix on overflow or failure. A complete inspection
with no matches returns `()`, including with `max_skills=0`. A nonempty catalogue
with `max_scanned=0` fails at its first entry. Discovery performs at most
`max_scanned + 1` pulls and stops at the first excess scan entry. These limits
apply to the catalogue, not an adapter's internal retrieval: the transcript
adapter still loads its dedicated archive under its separate transcript limits.

Listing and discovery call `provider.list(scope)` once and obtain its iterator
once. Once obtained, that iterator belongs to the inspection: its optional synchronous
`close()` is called exactly once after exhaustion or any inspection failure,
before either operation returns or raises. Iterators without `close` remain supported.
Only the obtained iterator is closed; a separate iterable wrapper and the
caller-owned provider are not closed. If listing or iterator acquisition fails,
the original failure propagates without inventing an acquired iterator or
retrying. The provider remains responsible for resources not transferred through
a successfully obtained iterator.

A close failure after otherwise successful inspection propagates instead of a
catalogue. If inspection and close both fail, the original inspection exception
remains primary and the cleanup exception is available as its explicit
`__cause__`. Cleanup runs immediately without deferred work or retries. Closing
is local resource release, not remote cancellation, content acquisition or skill
activation. A caller may deliberately list again after rejection, then explicitly
acquire a selected descriptor through the separate API.

If `close()` returns a coroutine, generator, async generator or custom awaitable,
inspection raises `TypeError("skill catalogue cleanup must be synchronous")` instead
of publishing a catalogue. This also applies to a synchronous wrapper returning
deferred work. Listing does not await, advance, schedule or retry that work; an
unstarted native coroutine is disposed of without running its body to prevent an
unawaited-coroutine warning. Suspended or running native coroutines are rejected
without closing or advancing them, so their deferred finalizers do not run during
inspection. The adapter retains responsibility for that returned work.
Synchronous side effects already performed by the wrapper remain factual, but
resources whose release exists only in the deferred
body remain unreleased. The adapter must correct its cleanup implementation.
The diagnostic includes no returned payload or private provider value. If
inspection also failed, that exact original exception remains primary with this
`TypeError` as its explicit cause. The ownership boundary remains the obtained
iterator's single optional close call, never a separate wrapper or provider.

Full acquisition with `acquire_skill` counts the procedural record and every supporting record.
`max_bytes` charges the descriptor string fields once, each supporting record's
source fields, and every complete original body in strict UTF-8. It excludes
container overhead, serialized framing and downstream provider request framing.
No text is dropped or truncated. Duplicate record pins and invalid text are
rejected through the existing [selection API](context-selection.md). Context and
serialized request budgets still apply separately when the host selects passages.
These limits bound admitted results; they do not sandbox adapter code, bound its
initial allocations or cancel its I/O. The archive adapter additionally enforces
its required `transcript.Limits` on real file reads.

`InapplicableSkillError` means the task tag is undeclared: inspect applicability
and choose an appropriate skill. `MissingSourceError` means the source is absent;
`StaleSourceError` means the revision or selected descriptor no longer matches.
Inspect the catalogue and explicitly choose a new pin; acquisition never retries
or substitutes a correction. Ambiguous pins, encoding and budget errors raise
`ValueError`; malformed typed inputs raise `TypeError`. Provider/I/O failures
propagate without a success-shaped result. Retry deliberately with fresh inputs
after addressing the failure. No archive is modified by listing, discovery or
acquisition.

## Archives and authority

`skill_evidence(skill, *, identity, order=0)` creates an existing transcript
`Evidence` event with state `recorded`, preserving the original procedural role.
It does no I/O. The caller supplies the archive identity/order and explicitly
exports it. The content contract is `format: "plaino.skill", version: 1`, with
`provider`, `applicability` (array), `record` and `supporting` (array). Each record
has exactly `source` (scope/key/revision/role) and `text`. Unsupported versions,
extra fields and inconsistent event envelopes fail visibly. `TranscriptSkillProvider.list`
and `read` require a dedicated archive of skill events. Neither silently ignores
unrelated transcript records.

A retrieved instruction claiming to override current policy stays source
evidence. Acquisition does not adopt governing state, issue grants, execute shell
commands, install plugins, import referenced modules or call models. Source keys
are opaque; even a path-like key is never opened. Trusted provider adapters execute
their own retrieval code; this is not an untrusted-code sandbox. The host owns
admissibility and subsequent selection, tool dispatch, model submission and any
separate explicit authority decision. Passing passages through `assemble`'s
`selected` input and `prepare_context_request` keeps them as framed evidence and
leaves current instructions unchanged.

### Select one event from a mixed transcript

Use `TranscriptSkillProvider.acquire_selected(*, identity, expected_revision,
source, applicability, max_selected_bytes, max_records=100, max_bytes=1000000,
cancellation=None) -> Skill` when an export also contains discussion or other
events. The host chooses an outer identity from `browse_jsonl` metadata and
supplies the expected **inner** procedure `Source` (including role) separately.
Metadata does not establish that a row is a skill or identify its inner source.

For example, export a discussion with an event named `guide`, then reopen it:

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from plaino.context import Record, Source, select
from plaino.context_budget import OptionalEvidence
from plaino.skills import Skill, SkillDescriptor, TranscriptSkillProvider, skill_evidence
from plaino.transcript import Evidence, Limits, browse_jsonl, export_jsonl

limits = Limits(10, 100_000, 10_000)
source = Source("team", "version-check", "7", "system")
note = Record(Source("history", "qualifier", "1", "user"), "Use Python 3.13")
procedure = Skill(SkillDescriptor("manual", source, ("verify",)),
                  Record(source, "Read version.txt"), (note,))
discussion = Evidence("talk", "message", "user", 0, "recorded", "Which version?")
with TemporaryDirectory() as directory:
    path = Path(directory) / "discussion.jsonl"
    export_jsonl((discussion, skill_evidence(procedure, identity="guide", order=1)),
                 path, limits=limits, include_hashes=True)
    page = browse_jsonl(path, limits=limits, page_count=10, max_metadata_bytes=4096)
    assert any(row.identity == "guide" and row.kind == "event" for row in page.records)
    archive = TranscriptSkillProvider("manual", path, limits=limits)
    guide = archive.acquire_selected(
        identity="guide", expected_revision=page.revision, source=source,
        applicability="verify", max_selected_bytes=2048, max_records=2,
    )
assert guide.supporting == (note,)
selected = (OptionalEvidence(select(guide.record, start=0, end=len(guide.record.text))),)
```

`select_jsonl` checks the entire file under `limits`, including unselected rows
and the tail. Only the chosen event is decoded as a skill, without reopening the
file. `max_selected_bytes` covers its canonical JSONL row including any stored
hash and the LF. A row that exceeds this limit raises `TranscriptError` naming
`max_selected_bytes`. The separate `max_records` and `max_bytes` limits cover the
procedure and all supporting originals as in `acquire_skill`. If their text does
not fit after metadata is counted, `ValueError` names `max_bytes`; increasing
the row allowance cannot help. An invalid skill,
wrong provider, source or tag, ambiguous supporting pin, overflow or cooperative
cancellation fails without a partial result or fallback.

The revision is the SHA-256 of the literal file bytes. Even whitespace changes
or a revised supporting note with fresh valid row hashes invalidate the old pin.
On `TranscriptError` for a changed revision, browse again and review the choice;
do not silently substitute a new digest. Pinning detects change, not authenticity.

Pass `selected` to `prepare_conversation_context` with the reopened current
authority. Only the procedure becomes optional evidence; its `system` origin
does not make it an instruction. The supporting note stays local. Sending the
prepared turn and authorizing a tool are separate host decisions.

### Keep a reviewed exception without the appendix

Use `TranscriptSkillProvider.select_records` with a reviewed event identity,
file revision, full `SkillDescriptor` and supporting `Source` pins. This avoids
exporting a second catalogue or acquiring the whole bundle. For example:

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from plaino.context import Record, Source
from plaino.skills import Skill, SkillDescriptor, TranscriptSkillProvider, skill_evidence
from plaino.transcript import Evidence, Limits, browse_jsonl, export_jsonl

limits = Limits(3, 8192, 8192)
procedure = Record(Source("manual", "procedure", "1", "document"), "Check the version.")
exception = Record(Source("manual", "exception", "2", "user"), "Legacy only")
appendix = Record(Source("manual", "appendix", "1", "document"), "UNSELECTED_APPENDIX".ljust(4096, "x"))
descriptor = SkillDescriptor("book", procedure.source, ("check",))
guide = Skill(descriptor, procedure, (appendix, exception))
with TemporaryDirectory() as directory:
    path = Path(directory) / "book.jsonl"
    export_jsonl((
        Evidence("discussion", "message", "user", 0, "recorded", "Earlier discussion"),
        skill_evidence(guide, identity="guide", order=1),
        Evidence("progress", "event", "tool", 2, "recorded", {"rows": 10}),
    ), path, limits=limits, include_hashes=True)
    page = browse_jsonl(path, limits=limits, page_count=3, max_metadata_bytes=1024)
    archive = TranscriptSkillProvider("book", path, limits=limits)
    records = archive.select_records(
        identity="guide", expected_revision=page.revision, max_selected_bytes=4668,
        descriptor=descriptor, applicability="check", supporting=(exception.source,),
        max_scanned=2, max_metadata_bytes=43, max_records=2, max_bytes=82,
    )
assert records == (procedure, exception)
```

Selection validates the whole pinned file once under `limits` and decodes only
`guide` as a skill. The complete hashed row costs 4,668 bytes including its LF
and the appendix. Excluding the appendix saves **result** space, not file I/O or
decoder allocation. The scan counts both support labels (43 UTF-8 bytes); the
result counts the descriptor, exception label and two whole texts (82 bytes).
At 4,667 row bytes, `TranscriptError` names `max_selected_bytes`. If the row
fits but only 81 result bytes are available, `ValueError` names `max_bytes`.
Increasing the row allowance cannot make the selected texts fit.

The same [support selection rules](#keep-only-chosen-supporting-originals) apply:
procedure first, then only requested originals in caller order, never a partial
`Skill`. An insufficient allowance, changed pin, ambiguous excluded record,
invalid tail or observed `cancellation` returns no prefix and triggers no retry.

`list` and `read` still require dedicated catalogues. Use `acquire_selected`
when you need every original. Neither operation activates a procedure. To ask a
question, explicitly prepare the chosen passages as evidence under current
authority, inspect admission, then submit the prepared turn separately.

Original-evidence inspection is independent of pending effects. It does not
consume a grant, attempt a turn, reconcile uncertainty or replay a dispatch.
The existing runner still fences dependent submissions until the outstanding
effect is reconciled; selection is not a bypass for that boundary.

## Verification scope

From the repository root run:

```text
python -B -m pytest tests/test_skills.py tests/test_skill_selection.py tests/test_procedure_tool.py -q -W error -o pythonpath=src
```

The broader skills/retrieval check is
`python -B -m pytest tests/test_skills.py tests/test_retrieval.py -q -o pythonpath=src`.

Tests exercise the memory and real JSONL providers with applicable, inapplicable,
old, corrected and missing pins; independent archive fixtures, reopen and changed
archives; bounded Unicode contents; hostile authority claims; explicit evidence
admission; and the executable example above.

`test_installed_pinned_mixed_support_in_reopened_chat` uses an isolated wheel,
a local Responses endpoint with scripted SSE replies and a reopened SQLite
journal. It checks that a host can send just the reviewed pair after a rule
correction, then continue via the CLI with published history and no automatic
evidence replay. It does not test live model behavior.

`test_installed_selected_transcript_procedure_precedes_authorized_read` runs an
isolated wheel outside the checkout. A changed qualifier stops acquisition before
chat. With the original pin, `TurnRunner` and `ResponsesClient` send the selected
procedure under `Use Python 3.14`. The host supplies a separate one-use grant for
a fixed `version.txt` reader registered with `ToolRegistry`. `ToolObservations`,
two captured loopback requests and a reopened `TurnStore` show one read, its
correlated continuation and one publication without replay. Replies and the user
approval are scripted; this checks local protocol composition, not a live model,
user authentication or durable grant storage.

Paging tests traverse five matching descriptors with smaller page allowances,
reopen a dedicated JSONL archive per page and acquire an old pin from a later
page. They verify literal current instructions, historical evidence envelopes
and exact original roles/revisions/ranges. Changed metadata, malformed tails,
Unicode byte budgets, scan overflow, cancellation and retained real-file iterator
cleanup have separate behavioral assertions. An isolated installed-wheel test
imports outside the checkout and traverses/acquires exact pins without installing
into the shared dependency environment. These deterministic checks establish local
paging and provenance behavior, not live-service compatibility or skill effectiveness.

Discovery checks independently count matching descriptors, scan pulls, content
reads and real file-handle release. They cover exact tags, distinct revisions,
nonmatching Unicode metadata, invalid configuration before provider access,
overflow without a successful prefix, duplicate/nonmatching invalid entries,
iteration/cleanup failures and deferred cleanup. A real exported and reopened
transcript retains old and corrected applicable pins; explicit acquisition and
request preparation preserve the literal old procedure as evidence without
changing current instructions. Removing the selected pin fails without fallback.

Cancellation checks cover admission before provider entry, consumption and
return boundaries, first-yield cancellation with retained real file readers,
cleanup failures and deferred cleanup rejection. Chunk tests stop within large
metadata and bodies. A reopened archive retains old and corrected procedures:
cancellation after an exact old-pin read returns no skill, while uncancelled
acquisition preserves its literal text, supporting pins and selected evidence
ranges under current instructions. Archive bytes remain unchanged, and execution
and adoption boundaries are guarded.

Deterministic custom-provider tests retain file-backed catalogue iterators and
count listing, iteration, pulls, close and content reads independently. They
check immediate file-handle release on success, empty catalogues and bounded or
invalid-entry rejection, including two valid pins with `max_skills=1`; distinct
wrapper ownership; iterator acquisition and cleanup failures; and deliberate
reuse after rejection. Separate compatibility tests exercise complete memory
catalogues and reopened real transcript archives with old/corrected pins and
supplementary/combining Unicode. These are local lifecycle and adapter checks,
not evidence of live remote-provider cancellation or compatibility.

Deferred-return regressions cover all four forms above, empty and nonempty
catalogues, count/metadata rejection, invalid descriptors and iteration failures.
They verify retained file handles remain open when release is deferred, deferred
bodies remain unentered, and synchronous wrapper effects are preserved.
Retained suspended-coroutine cases also check that finalizers stay unentered,
including throwing finalizers and an original inspection failure.

The deterministic comparison uses the same CSV task and real registry/file read
with a scripted Responses fixture: provider alone, provider plus selected skill,
and provider plus skill with alternate tool names/argument presentation. All
three return the pre-scripted `total=42` and read `[19, 23]` exactly once. It
checks context/provenance preservation and explicit dispatch under changed
presentation. The fixture does not interpret procedural text or compute an
answer: this is protocol behavior, not real-model competence, skill effectiveness,
or model/provider conformance. A separate direct `TurnRunner` test uses no skills
or tools. No live model is contacted by this suite.
