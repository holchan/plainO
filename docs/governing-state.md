# Durable governing instructions

`plaino.governing_state.GoverningStore` optionally stores proposals and explicit
user decisions in a caller-selected local SQLite file. It uses the existing
[`plaino.authority`](authority.md) API to validate adoption and revocation. Plain
chat and pure context assembly do not require this store. Importing the module
does not open a database, start a runtime, dispatch tools or call a model.

## Example

This example uses a temporary database. For persistence across process restarts,
pass an explicit application-owned file path in an existing directory instead.
The caller invokes `adopt` only after authenticating an explicit user action.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from plaino.authority import propose
from plaino.context import Record, Source, assemble, select
from plaino.governing_state import GoverningStore

def whole(record):
    return select(record, start=0, end=len(record.text))

suggestion = Record(Source("catalogue", "suggestion", "1", "assistant"),
                    "Keep drafts private.")
approval = Record(Source("catalogue", "approval", "1", "user"),
                  "Adopt this storage instruction.")
removal = Record(Source("catalogue", "removal", "1", "user"),
                 "Remove the storage instruction.")

with TemporaryDirectory() as directory:
    path = Path(directory) / "instructions.sqlite"
    store = GoverningStore(path)
    snapshot = store.load("catalogue")
    proposal = propose(snapshot, "storage", whole(suggestion))
    store.record_proposal("suggestion-1", proposal, original_record=suggestion)
    assert store.load("catalogue").instructions == ()

    accepted = store.adopt("catalogue", "suggestion-1",
                           expected_revision=snapshot.revision,
                           decision=whole(approval), current_record=suggestion)
    assert accepted.revision == 1
    assert accepted.instructions[0].source.role == "assistant"

    reopened = GoverningStore(path, read_only=True)
    projects = reopened.scopes(max_scopes=10, max_metadata_bytes=1024)
    assert projects == ("catalogue",)
    # Choose a project, then browse metadata before acquiring one original.
    chosen = "catalogue"
    catalogue = reopened.proposal_summaries(chosen, max_proposals=10,
                                           max_metadata_bytes=1024)
    page = reopened.proposal_page(chosen, limit=2, max_metadata_bytes=1024)
    assert page.entries == catalogue
    assert page.exhausted
    assert [(item.proposal_id, item.instruction_key, item.authority_revision)
            for item in catalogue] == [("suggestion-1", "storage", 0)]
    selected_id = catalogue[0].proposal_id
    original = reopened.proposal(chosen, selected_id).original_record
    current = reopened.load(chosen)
    assert current == accepted
    assert original == suggestion
    context = assemble(chosen, instructions=current.instructions,
                       selected=[whole(suggestion)], max_items=2, max_bytes=100)
    assert [item.kind for item in context] == ["instruction", "evidence"]

    removed = store.revoke("catalogue", "storage", expected_revision=1,
                           decision=whole(removal))
    assert removed.instructions == ()
    assert len(removed.history) == 2
    assert reopened.proposal("catalogue", "suggestion-1").original_record == suggestion

    # Inspect the revision recorded by an earlier conversation; do not restore it.
    historical = reopened.load_revision("catalogue", 1)
    assert historical == accepted
    origin = reopened.instruction_origin("catalogue", revision=1, key="storage")
    assert origin.adoption_revision == 1 and origin.decision == whole(approval)
    assert origin.evidence.proposal_id == "suggestion-1"
    assert origin.evidence.proposal.revision == 0
    assert origin.evidence.original_record == suggestion
    assert reopened.instruction_origin("catalogue", revision=2, key="storage") is None
    assert reopened.load("catalogue") == removed
    # Before preparing a later request, reload its current governing authority.
    current = reopened.load("catalogue")
    assert current.instructions == ()
```

## Trace a saved prompt to its adoption

For a governed durable CLI turn, use the project's rules file and the binding
in that turn's saved `request_json`, not the latest session revision. Given
the decoded request as `saved_request`, inspect an accepted instruction key
such as `python` (not the source document key or the draft ID):

```python
from plaino.governing_state import GoverningStore

rules = GoverningStore("rules.sqlite", read_only=True)
binding = saved_request["context"]["binding"]
scope = binding["project_scope"]
revision = binding["authority_revision"]
origin = rules.instruction_origin(scope, revision=revision, key="python")
if origin is not None:
    evidence = origin.evidence
    print(origin.adoption_revision, evidence.proposal_id, origin.decision)
    print(evidence.proposal.passage, evidence.original_record)
```

If you don't know the key, inspect the `key` values in
`rules.load_revision(scope, revision).current`. The draft's `proposal.revision`
is the authority it was proposed against. Adoption advances that revision by
one. Later changes to other keys can advance the saved revision further.
For example, if `draft-A` and `draft-B` were identical at revision 0 but the
user adopted `draft-B` at 1, the lookup at 1 still identifies `draft-B` after
a correction at 2. CLI `--instructions` apply only to that process; they are
not project adoptions. Reload `rules.load(scope)` for the next prompt so a
correction or revocation takes effect. Inspection never restores old rules.

## API

- `GoverningStore(db_path, *, read_only=False)` initializes schema version 1 at
  that explicit file by default. `read_only` accepts only `bool`, checked before
  accessing the path.
  The owned `plaino_governing_meta` table must contain either no rows (which is
  initialized to one row) or exactly one row with SQLite integer storage for
  both `singleton` and `schema_version`, holding `(1, 1)`. A nonempty table with
  a missing, duplicate, NULL, TEXT, BLOB or REAL cell, a future version, or any
  extra row is rejected with the fixed actionable `ValueError` message
  `unsupported governing schema metadata; expected one integer row
  (singleton=1, schema_version=1); use a supported database or restore a
  known-good backup`. The complete metadata state is inspected before payload
  tables are created, and rejection leaves the metadata, schema and unrelated
  owner tables untouched. Preserve the rejected file for diagnosis and restore
  a known-good backup to a separate path, or use software supporting the stored
  version. Do not edit or delete metadata to force a reopen; the store performs
  no migration or coercion. Relative paths are resolved at construction. Blank
  paths and `:memory:` are rejected; parent directories are not created. Each operation
  opens and closes its own connection, so the store has no `close()` requirement.
  Independent store instances, threads and processes coordinate through SQLite
  locking.
- `GoverningStore(db_path, read_only=True)` opens an existing file using SQLite
  `mode=ro`. It checks complete typed version-1 metadata and the required owned
  tables and column types in a read transaction. Proposals require the version-1
  primary key `(scope, proposal_id)` with binary collation for exact identities,
  and an implicit `rowid` for recording order. Wider or case-insensitive keys,
  `WITHOUT ROWID` tables and declared `rowid` columns are rejected. It never
  initializes, migrates or repairs storage. Missing files
  raise `sqlite3.OperationalError`; missing or incompatible schema raises a
  `sqlite3.DatabaseError`; incomplete or unsupported metadata uses the fixed
  metadata `ValueError` above. Invalid files remain unchanged. Exact filenames
  containing URI delimiters or percent escapes are escaped, and relative paths
  stay pinned across working-directory changes. Every later read also uses
  `mode=ro`, so a missing file cannot be recreated. The database must remain at
  that path; this is not an open file-identity or authenticity guarantee.
  `load`, `proposal` and `proposals` retain their normal validation and snapshot
  semantics. Scope filters, proposal lookups and history joins use explicit
  binary comparisons, even when column defaults differ from the binary primary
  key. Case-distinct scopes and proposal IDs retain their exact originals.
  They can inspect committed WAL evidence while another connection
  holds `BEGIN IMMEDIATE`. Separate method calls need not observe the same
  revision if another writer commits between them. SQLite WAL access may still
  require its normal readable sidecars and directory permissions.
  `record_proposal`, `adopt` and `revoke` raise
  `PermissionError("GoverningStore is read-only")` before payload validation,
  opening a connection or acquiring writer admission.
- `load(scope) -> Authority` returns a consistent immutable snapshot. An unseen
  scope has revision zero and empty history. Instructions are derived from
  accepted history, never from all stored proposals.
- `load_revision(scope, revision) -> Authority` deliberately inspects the exact
  accepted history prefix at a revision recorded by an earlier conversation.
  The required revision must be a nonnegative integer excluding `bool`, checked
  before database access. Revision zero returns empty history and instructions;
  an unseen scope admits only zero. An unavailable revision raises
  `KeyError((scope, revision))`, without substituting the latest revision.
  Read-only stores support the same operation. History and its referenced
  proposal evidence are read and validated in one snapshot, preserving original
  source roles/revisions, decision passages and selection offsets. A concurrent
  append cannot change that snapshot, including whether the requested revision
  exists. Only the selected prefix is reconstructed: malformed later changes
  and unrelated unaccepted proposals do not block earlier inspection. Malformed
  evidence within the prefix fails through the same private readback boundaries
  described below. Current `load`, `adopt` and `revoke` still validate the full
  current history and retain their existing revision checks.
  Historical output is inspection evidence, not restoration, adoption or
  permission to send using old rules. This read performs no writes, repairs,
  model calls or dispatch. Before preparing later work, reload `load(scope)` and
  bind preparation to that current revision; recheck material current conditions
  at consequences. A historical snapshot cannot bypass mutation admission:
  passing its stale revision as `expected_revision` still raises
  `RevisionConflict`, even with a fresh proposal captured at the current head.
- `instruction_origin(scope, *, revision, key) -> InstructionOrigin | None`
  uses the same validated prefix and unavailable-revision `KeyError` as
  `load_revision` on either store mode. Keys match by exact text, so `format`
  and `Format` remain distinct. It returns `None` for an inactive
  key, including revision zero and after revocation. Otherwise the immutable
  result contains the latest adoption of that exact key in the prefix:
  `adoption_revision`, the user's `decision` passage and `evidence` linked by
  binary scope and proposal ID. This `ProposalEvidence` preserves the selected
  range, source and full original. Missing or inconsistent referenced evidence
  fails inspection; unaccepted bodies and later changes are not consulted.
- `scopes(*, max_scopes, max_metadata_bytes) -> tuple[str, ...]` discovers the
  exact project identities retained in proposals or change history, including
  proposal-only and fully revoked projects. Merely loading an unseen scope
  does not retain it. Both limits are required nonnegative integers; `bool` is
  rejected before database access. Limits count unique identities and only
  their strict UTF-8 bytes, independently of the database encoding. Exact
  allowances succeed; exceeding either raises the fixed payload-free
  `ValueError("scopes exceeds max_scopes")` or
  `ValueError("scopes exceeds max_metadata_bytes")`, without a partial result.
  An empty archive accepts zero allowances. The complete tuple uses ascending
  Unicode scalar order, preserving case, combining sequences and whitespace
  without normalization. Non-TEXT, blank or malformed Unicode identities raise
  `ValueError("invalid stored governing scope")`; UTF-16 identities unsupported
  by `load` also fail this way. Discovery uses one read snapshot on writable or
  read-only stores and reads no passage, original record or decision bodies.
  It creates no project state and changes no authority. Discovery does not
  validate retained bodies: deliberate `load`, `proposal` or `proposals`
  inspection retains its normal validation and may fail on corrupt evidence.
  Later inspection can observe a newer revision if another writer commits.
- `record_proposal(proposal_id, proposal, original_record=...) -> ProposalEvidence`
  records the pure `Proposal` and its full original `Record`, including text
  outside the selected passage. The record must exactly match the proposal's
  source and selected offsets/text. It changes no governing revision. IDs are
  caller-chosen and immutable within each scope; duplicate IDs raise
  `sqlite3.IntegrityError`, even for an identical retry. A stale proposal can be
  archived as evidence, but adoption still rejects it.
- `proposal(scope, proposal_id) -> ProposalEvidence` retrieves one original
  proposal. Missing or cross-scope IDs raise `KeyError`. `ProposalEvidence` has
  `proposal_id`, `proposal` and `original_record` fields, all immutable.
- `proposal_summaries(scope, *, max_proposals, max_metadata_bytes) -> tuple[ProposalSummary, ...]`
  browses metadata for exactly one explicit scope in proposal recording order,
  including unaccepted and superseded proposals. Each immutable summary has
  `proposal_id`, `instruction_key` and captured `authority_revision` fields.
  It reads only metadata from one read snapshot on writable or read-only stores,
  admitting rows incrementally without loading passage, original-record or
  decision bodies. An unseen scope returns `()`.
  Both limits are required nonnegative integers excluding `bool`, validated
  before database access. Limits count summaries and the combined strict UTF-8
  bytes of their proposal IDs and instruction keys, regardless of file encoding;
  revisions do not count toward the byte allowance. Exact allowances succeed.
  Overflow raises the fixed payload-free
  `ValueError("proposal_summaries exceeds max_proposals")` or
  `ValueError("proposal_summaries exceeds max_metadata_bytes")`, returning no
  partial catalogue. Empty catalogues accept zero allowances.
  Non-TEXT, blank or invalid Unicode IDs/keys and non-integer or negative captured
  revisions raise `ValueError("invalid stored governing proposal metadata")`.
  Identities preserve case and code points without normalization and follow the
  same portable UTF-16 identity restrictions as other lookups.
  Discovery performs no writes, provider calls, adoption or revocation. It is
  neither body validation nor evidence of adoption eligibility: stale proposals
  remain discoverable and later `proposal(scope, selected_id)` inspection can
  fail on malformed bodies. Separate inspection or discovery calls may observe
  subsequent appends; the catalogue does not pin later calls to its snapshot.
- `proposal_page(scope, *, limit, max_metadata_bytes, after_id=0, upper_id=None) -> ProposalPage`
  provides resumable bounded discovery on writable and read-only stores, without
  schema changes. The immutable page has `entries` (a tuple of the same immutable
  `ProposalSummary` values), `upper_id`, `next_after_id` and `exhausted` fields.
  `limit` is a required positive integer; `max_metadata_bytes` and `after_id` are
  nonnegative integers; `upper_id` is a nonnegative integer or `None`. All exclude
  `bool`, and these arguments and the scalar scope are validated before database
  access. An explicit `upper_id` smaller than `after_id` is rejected.
  With `upper_id=None`, one read transaction captures the scope's highest proposal
  rowid (zero for an empty scope) and reads that same snapshot. Rows satisfy
  `after_id < rowid <= upper_id` in recording order, without OFFSET pagination.
  Foreign scopes do not appear, even when their recording positions interleave.
  Each admitted ID and instruction key consumes its strict UTF-8 byte length;
  revisions and source bodies consume none of this allowance. Metadata validation
  and SQLite encoding behavior match `proposal_summaries`.
  At most `limit` entries are returned. If the next row exceeds the byte allowance,
  the admitted prefix is returned with `exhausted=False`. That row remains for
  the next call. If the first eligible row cannot fit, the call raises fixed
  payload-free `ValueError("proposal_page first entry exceeds max_metadata_bytes")`.
  It never skips an oversized or malformed row. Failed reads return no page and
  do not repair storage or change the caller's saved continuation.
  `next_after_id` is the last admitted rowid, or the supplied `after_id` when no
  row is admitted. Empty scopes and final pages have `exhausted=True`, including
  when the final page exactly fills a limit. A count lookahead does not validate
  metadata beyond that page; byte admission validates the next candidate.
  The boundary fences ordinary appends, not authenticated snapshot isolation
  across calls. Each call has its own snapshot; external edits, deletions, rowid
  reuse or file replacement are not fenced. Positions are caller-owned local
  continuation values, not authorization tokens. Browsing neither adopts
  historical suggestions nor pins current authority for later requests.
- `proposals(scope) -> tuple[ProposalEvidence, ...]` returns proposals in recording
  order, including unaccepted and superseded proposals. It returns `()` for an
  unseen scope.
- `adopt(scope, proposal_id, expected_revision=..., decision=..., current_record=...)`
  returns the committed `Authority`. The required scope selects the exact
  authority and proposal namespace; the required revision is compared with the
  persisted authority inside the write transaction. The pure authority API also
  checks the proposal's captured scope/revision, a local nonblank user decision,
  and the caller-supplied current record's complete source identity and selected
  text. A fresh expected revision does not rebase a stale proposal. Replacing an
  active instruction key retains its original order and supersession history.
- `revoke(scope, key, expected_revision=..., decision=...)` returns the committed
  `Authority` after the same scope/revision and user-decision checks. Unknown or
  already revoked keys fail. Revocation never revives a superseded instruction;
  explicitly adopting that key again places it last.

## Find a project within a display allowance

When the complete `scopes()` inventory exceeds the host's allowance, use
`scope_page(*, limit, max_metadata_bytes, after_scope=None) -> ScopePage` instead.
It works on writable and read-only stores and returns an immutable tuple of
exact scope strings in `entries`, `exhausted`, and `next_after_scope`. The cursor
is the last returned name when more remain, otherwise `None`. Resume exclusively
after that exact identity, even across reopen; the name need not still exist.
Do not normalize case or combining sequences, or substitute a display label.

```python
from plaino.governing_state import GoverningStore

after = None
while True:
    page = GoverningStore("rules.sqlite", read_only=True).scope_page(
        limit=1, max_metadata_bytes=9, after_scope=after)
    print(page.entries)
    if page.exhausted:
        break
    after = page.next_after_scope
```

For projects `Alpha`, `Beta`, and `catalogue`, this displays one identity per
page: `('Alpha',)`, `('Beta',)`, `('catalogue',)`. A host can save `after` after
each successful page and reopen the file for the next read. The user must then
select an exact displayed name; browsing does not select, bind, adopt or send.
With configured provider credentials, pass that selection explicitly to chat:

```powershell
python -B -m plaino.cli --durable-stream --state governed.sqlite --governing-state rules.sqlite --project-scope catalogue --model $env:PLAINO_MODEL --base-url $env:PLAINO_BASE_URL "Start"
```

After an authorized correction from `Use Python 3.13` to `Use Python 3.14`, reopen
with the same flags and `"Which version?"`. Each deliberate submission reloads
current rules while retaining the published history. Reentry into the saved
session with `--project-scope Beta` fails before sending or changing its journal.
The cursor neither freezes authority nor grants permission; library hosts must
likewise reload `load(chosen)` before preparing new governed work.

The page uses the same distinct proposal/change identities and ascending Unicode
scalar order as `scopes()`, including unadopted and revoked projects, across
supported SQLite encodings. `limit` must be a positive integer;
`max_metadata_bytes` a nonnegative integer. Booleans and invalid cursors are
rejected before identity reads. The byte budget counts only strict UTF-8 name
bytes, not the file encoding, tuple overhead or bodies. Exact fits succeed; a
page stops before the first complete name that cannot fit. If the first name
cannot fit, it raises `ValueError("scope_page first entry exceeds max_metadata_bytes")`;
increase the allowance rather than skipping that identity. Empty results are
exhausted even with zero bytes. Malformed stored identities fail with the same
payload-free diagnostic as `scopes()`.

Each page reads one current snapshot, without loading bodies, changing state or
submitting work. Names inserted later in scalar order may appear on subsequent
pages; inserts at or before the cursor require a fresh traversal. This is not a
frozen inventory. SQLite may scan/sort identity metadata to establish order;
the allowances bound retained page results, not database I/O. The all-or-error
`scopes()` behavior and proposal browsing within a selected scope are unchanged.

## Resume proposal discovery after restart

Save the selected scope, `upper_id` and `next_after_id` in application-owned
continuation state after a successful page. Reopen the same database read-only
and pass both positions to resume with the same count and byte allowances:

```python
page = reopened.proposal_page(chosen, limit=2, max_metadata_bytes=1024)
while not page.exhausted:
    # Persist these positions before closing; offer page.entries for selection.
    saved_upper, saved_after = page.upper_id, page.next_after_id
    reopened = GoverningStore(path, read_only=True)
    page = reopened.proposal_page(chosen, limit=2, max_metadata_bytes=1024,
                                  after_id=saved_after, upper_id=saved_upper)
```

Start a new traversal with `after_id=0, upper_id=None` to include later appends.
Acquire a deliberately selected ID with `proposal(chosen, selected_id)`; its
original source revision, role and offsets remain evidence. Metadata browsing
does not read or validate passage/original bodies, even oversized or malformed
JSON bodies; acquisition still validates that original. Reload `load(chosen)`
before context preparation so corrected current instructions govern. Neither
browsing nor acquisition sends model/tool work or adopts a historical suggestion.
An oversized first row requires a larger byte allowance; malformed metadata
requires explicit storage recovery, not advancing past the failed row.

## Original evidence validation

On insertion and readback, each reconstructed proposal's passage must equal the
selection at its stored offsets from its retained `original_record`. Equality
includes source scope, key, revision and role, offsets and text. `proposal` and
`proposals` check the evidence they return; `load`, `adopt` and `revoke` check
every accepted proposal in the scope's full history, including superseded and
revoked instructions. Adoption also checks its target proposal before accepting
it, even if a fresh caller-supplied current record matches an altered passage.
Mismatches and invalid ranges raise `ValueError` with the fixed message
`proposal passage must match the original record`, without source identities or
original text. Rejection does not repair evidence, publish changes or advance
revisions. Inconsistent evidence in another scope does not block a valid scope.

Syntactically valid proposal passage and original-record JSON must reconstruct
their `Passage`, `Record` and `Source` values. Malformed shapes use the same fixed
`ValueError('proposal passage must match the original record')` boundary as
inconsistent evidence. This includes scalar roots (`null`, booleans, integers,
finite floats and strings), array roots, missing required members, non-object
sources, unexpected Source/Passage members, and invalid field types or ranges.
Displayed payload-bearing constructor context is suppressed, including when
readback is invoked while handling a caller exception. Original-record extension
fields remain uninterpreted and are not subject to a closed extension schema.
No evidence, partial proposal list or authority is returned on rejection.
Corrupt accepted history is rejected before mutation revision checks; a stale
expected revision still precedes reconstruction of an unaccepted adoption target.

Readback obtains TEXT bytes through SQLite's UTF-8 conversion interface, then
admits their storage class and decodes strict UTF-8 locally. Files independently
initialized as UTF-8, UTF-16le or UTF-16be remain in their selected encoding;
the store neither migrates nor re-encodes them. A cast to BLOB would expose the
file encoding instead and is not used for TEXT acquisition. Returned
instruction keys, returned or referenced proposal IDs, and serialized passages,
original records and decisions must be SQLite `TEXT`. `BLOB` values fail even
when their bytes are valid UTF-8; other storage classes fail too. SQL `NULL`
remains the representation of an absent change proposal ID on revocation; its
unused `LEFT JOIN` fields are not reconstructed. Invalid UTF-8, incomplete
sequences and raw UTF-8 spellings of surrogate code points raise exactly
`ValueError('invalid stored governing text')`. Displayed exception context is
suppressed, so diagnostics do not expose private labels or JSON bodies. No cell
is coerced, normalized, replaced, omitted or repaired.

This storage admission precedes the decoded JSON and semantic checks below;
successfully admitted text still receives their established diagnostics.
Malformed proposal shapes are distinct from the stored-TEXT and JSON categories
and from malformed accepted-decision passages described below. Genuine SQLite
failures and validly reconstructed authority semantic failures keep their
existing exceptions; public caller exceptions are not broadly recategorized.
`proposal` and `proposals` admit the evidence they return; `load`, `adopt` and
`revoke` admit accepted history, including superseded and revoked instructions.
Adoption admits its unaccepted target after the revision check. No evidence,
partial proposal list or authority is returned on rejection. Failed operations
and reopen preserve rows, storage types, schema and revisions; another selected
valid scope remains usable. Genuine schema, query, locking, file and other
SQLite failures retain their original exceptions rather than being relabeled
as invalid stored text. Schema version 1 and foreign-key enforcement are unchanged.

Stored proposal passages, retained original records and accepted adoption or
revocation decisions are decoded with recursive duplicate-member rejection
before reconstructing their `Source`, `Passage` or `Record` values. Both equal
and conflicting duplicates fail, including names equal after JSON escape
decoding and duplicates inside otherwise uninterpreted original-record extension
objects or arrays. No member is selected, no name is normalized and no row is
repaired. Valid JSON whitespace and escapes remain supported; distinct decoded
names are not case-folded or Unicode-normalized.

Malformed or ambiguous JSON raises a fixed, payload-free `ValueError`:
`stored governing JSON must be valid and have unique object members`.
Payload-bearing decoder context is suppressed in formatted exception chains.
The same diagnostic contains `RecursionError` from the shared JSON decoder,
including excessive array or object nesting in proposal passages, original
records and accepted decisions. Runtime recursion settings are unchanged; no
additional nesting limit is imposed on JSON the decoder otherwise accepts.
This check precedes proposal consistency and retained-string validation; those
checks keep their existing diagnostics for unambiguous, syntactically valid JSON.
`proposal` and `proposals` check the evidence they return. `load`, `adopt` and
`revoke` check accepted decisions and proposals throughout the scope's full
history, including superseded and revoked instructions. Adoption also checks its
unaccepted target, after checking the persisted authority revision. Unaccepted
proposals are not scanned by `load`, and corruption in another scope does not
block a valid scope. Rejected reads and mutations preserve all stored text,
accepted changes and revisions, including after reopen; schema version 1 is
unchanged.

Syntactically valid accepted decisions must reconstruct a `Passage` and its
`Source`. Non-object roots, missing source/text/range or source identity fields,
non-object sources, unexpected Source/Passage member names and invalid field
types or ranges raise the fixed, payload-free `ValueError`
`stored governing decision must be a valid passage`. Displayed constructor
context is suppressed, including private unexpected member names. No authority
or partial history is returned and no stored evidence is repaired. Validly
shaped decisions still undergo the existing Unicode and authority checks,
including explicit user role and local scope, with their existing diagnostics.
This boundary applies to stored readback; caller-owned input exceptions are not
recategorized. Corrupt accepted history fails before mutation revision checks;
a stale revision still fails before decoding an unaccepted adoption target.

Every retained string must contain only Unicode scalar values: proposal and
original-record text (including text outside the selected range), all `Source`
fields, and adoption/revocation decision text and provenance. Supplied scope,
instruction key and proposal identifiers follow the same rule. Caller-owned
values that will be retained are checked before entering a write transaction.
Lone surrogates are rejected with the fixed `ValueError` message
`governing strings must contain only Unicode scalar values`; diagnostics and
formatted exception chains omit the rejected payload. No normalization,
replacement or dropping of characters occurs. Supplementary characters,
combining sequences and literal backslash-u text retain their exact values.

SQLite converts U+FFFE and U+FFFF to U+FFFD when binding UTF-8 strings into a
UTF-16 database, which can silently alias indexed names. In UTF-16le and
UTF-16be files, supplied scope, proposal ID and instruction key values containing
either character are rejected before any identity lookup or row mutation, with
the fixed, payload-free `ValueError` message
`U+FFFE and U+FFFF are unsupported in UTF-16 governing identities; use UTF-8`.
This applies to reads and writes, including revocation keys. UTF-8 files retain
these identities exactly. The limit does not apply to strings inside the store's
JSON-escaped proposal passages, original records or decisions: their serialized
ASCII escapes preserve these noncharacters in every supported file encoding.
Source labels inside those bodies follow the same rule; a source scope also
used as the governing scope must satisfy the identity limit. Independently
written literal noncharacters in UTF-16 TEXT can already have been converted by
SQLite; readback cannot recover their original values. No heuristic repair is
performed. Other scalar noncharacters are not prohibited by this identity rule.

Readback also rejects escaped surrogates in stored JSON, even when a passage and
its original contain exactly matching invalid text. Invalid proposal evidence
uses the fixed `proposal passage must match the original record` diagnostic;
invalid accepted decisions use the Unicode diagnostic above. `proposal` and
`proposals` validate returned evidence. `load`, `adopt` and `revoke` validate
accepted decisions and proposals throughout the scope's full history, including
superseded and revoked instructions; adoption also validates its target proposal.
Unaccepted proposals are not scanned by `load`. Rejection preserves stored bytes
and revisions; schema version 1 is unchanged, with no migration or silent repair.

Only successful adoption/revocation advances the scope's authority revision, by
one. Revisions are nonnegative integers, excluding booleans. They are independent
of opaque source revision strings and proposal IDs. Scopes are independent; there
is no implicit scope inheritance or cross-scope adoption. Use deliberate selection
for foreign evidence, or author a new local instruction with separate provenance.

## Transactions and recovery

Each write uses `BEGIN IMMEDIATE`, checks the current authority and publishes its
change in one local transaction. Two writers with the same expected revision
cannot both succeed in that scope. A stale persisted revision raises
`RevisionConflict`, a `ValueError` with integer `expected` and `actual` attributes.
Read the current snapshot and source, obtain a decision applicable to a fresh
proposal, and try deliberately. Do not silently retry an old approval against a
new revision.

Pure authority validation failures raise `TypeError` or `ValueError`. SQLite
constraint, locking, file and I/O errors remain visible as `sqlite3` exceptions;
SQLite's default lock timeout is five seconds. There is no automatic retry.
Transactions roll back on failure and connections always close. Successful
methods return only after commit. If the caller loses the returned result, reload
history and inspect the proposal/decision before repeating the action. A repeated
write with the previous expected revision is rejected. This API is not a general
idempotency service and does not record failed attempts or external outcomes.

The only owned tables are `plaino_governing_meta`, `plaino_governing_proposals`
and `plaino_governing_changes`. Proposals preserve original evidence separately
from append-only accepted changes. Current state is derived from that history,
so there is no second mutable instruction head. The store does not create or
copy turn/effect tables and does not set database-wide `user_version` or journal
mode. It can share a file with another SQLite owner such as TurnStore; callers
must keep all owners' transactions short. Foreign-key enforcement is local to
the store's connections. Unsupported governing schema metadata fails explicitly
without migration, reinterpretation or payload-table creation.

## Responsibility and limits

Callers own user authentication, explicit intent, original-source freshness and
when to consume the returned instructions. A `user` role label cannot prove
consent. A proposal, assistant claim, quoted historical approval, tool output,
summary, preview or autosave never invokes adoption implicitly. An accepted
assistant passage retains its assistant origin; acceptance is a separate fact.
The store trusts caller-supplied records and decisions and does not consult an
archive, authenticate provenance or infer permission from text.

Readback checks structural consistency, not database or source authenticity.
Duplicate rejection does not interpret or authenticate extension fields, impose
a closed schema on original-record extensions, or validate their meaning.
Decision reconstruction does require the Source/Passage constructor fields.
Decoder exhaustion containment is not a general resource budget: it provides
no byte, memory, time or history-size bound and does not contain other resource
failures such as `MemoryError`.
These checks do not detect coordinated rewriting of mutually consistent, valid
proposal and original records or decisions, or otherwise valid changes to
original text outside the selected range. Stored TEXT admission also cannot
detect replacement of the database with another valid database. Unicode validation establishes
encodability, not authenticity, semantic safety or compliance with a consumer's
size limits. The current record
supplied to adoption is compared with the selected evidence; it is not archived
again, and its unselected text is outside the retained-string check.
Authenticating sources, protecting the database and checking current external
source state remain caller responsibilities.

Source acquisition and user interaction happen before calling the API; there are
no supplied callbacks, tools, network requests or model calls inside transactions.
Current-source validation covers the record supplied at that boundary; it cannot
atomically fence later changes in an external archive. A loaded authority is a
snapshot, so consequential consumers must recheck material current conditions.

Full history and proposal evidence are retained with no pruning, encryption or
redaction. Supply only evidence appropriate for this local database and protect
the file. Current loading and updating validate full history; historical loading
validates only the requested prefix and its referenced evidence. Their costs are
proportional to selected accepted changes; `proposals` returns the full scope's archive.
Use resumable `proposal_page` (or all-or-error `proposal_summaries`) and deliberate `proposal` acquisition to browse
without materializing every original. Metadata limits bound admitted results,
not the size of an individual stored cell or SQLite's internal query work.
This API targets local instruction histories, not an unbounded event
stream. It provides no provider integration, model runtime, semantic conflict
resolution between keys, or external-effect recovery.

Run behavioral checks with the configured Python environment from the repository
root: `python -m pytest tests/test_governing_state.py tests/test_authority.py tests/test_context.py tests/test_context_request.py -q -o pythonpath=src`.
The authority prerequisite must be present. Tests use real SQLite files, independent
connections competing at a synchronization barrier, reopen, and an injected SQL
trigger failure after an insert to verify rollback. Independent connections alter
only an archived passage or its retained original to test readback rejection;
independent reads verify failed mutations leave all owned rows unchanged.
Hand-authored duplicate-member and malformed JSON fixtures cover proposals,
original records and adoption/revocation decisions, including superseded and
revoked history. Tests inspect full formatted exception chains and captured
output for fake private keys/text and independently snapshot every owned table's
exact stored text before and after rejected operations and reopen.
Malformed decision shapes cover active, superseded and revoked history after a
valid earlier change. Hand-authored malformed proposal passage and original-record
shapes cover unaccepted targets and those same accepted histories, with a valid
earlier archive to detect partial lists. Scalar `null` passage coverage detects
the former `AttributeError`. Each history is built through public APIs once and
copied with SQLite backup into a separate real file for every malformed-shape
case. Independent raw snapshots verify the complete copy and unchanged template;
reconstruction, transactions and reopen run against each case's own database.
Tests compare raw rows, storage classes and schema
after every rejected operation and reopen, including stale mutation revisions,
and inspect diagnostics, tracebacks, captured output and logs while handling a
caller exception. Valid extension fields and full adoption, correction,
revocation and reopen lifecycles retain exact Unicode and selected-versus-original
ownership, followed by loaded instructions composed into exact request payloads
and provenance. Isolated subprocesses establish standard-decoder
`RecursionError` as a required prerequisite with nested array and object fixtures
below 256 KB at unchanged recursion settings, then check real SQLite readback
and mutation failures. A missing decoder-exhaustion prerequisite fails the test
rather than skipping it.
Unicode checks include a real competing writer to prove rejection before write
transactions, escaped-surrogate fixtures, unchanged stored bytes after reopen,
and loaded valid instructions composed through `assemble` and
`prepare_context_request` without provider calls.
Stored-text fixtures independently replace cells with `CAST(bound_bytes AS TEXT)`
and BLOBs, including malformed proposal IDs with matching child references while
foreign keys stay enabled and independent `foreign_key_check` remains empty.
They compare raw rows, storage classes and schema across rejection and reopen,
and inspect exception representations, complete formatted tracebacks, logs and
captured output for fake private labels and bodies. Valid lifecycle fixtures
cover raw supplementary UTF-8, combining sequences, permitted controls and literal
backslash-u text, including complete prepared payload and provenance checks.
Namespace isolation is tested
against an independent SQLite table; combined TurnStore integration must also be
qualified when that implementation is available.
Encoding fixtures initialize real files before store construction and check
immediate ASCII readback, correction and revocation histories, reopen, prepared
current instructions and historical evidence provenance. Independent SQL alias
fixtures and tracing of real connections verify UTF-16 identity rejection before
table access. Raw BLOB snapshots retain file-encoding bytes solely as test
oracles, alongside schema, storage classes and unrelated-owner rows.
Read-only checks reopen superseded Python instructions with Unicode decisions,
prepare literal current conversation instructions and exact historical provenance
without provider work, and independently compare all owned and unrelated rows.
A synchronized second connection holds WAL writer admission with uncommitted
changes while read-only construction and inspection complete against committed
history. Missing/incompatible files, invalid flags, exact escaped paths and
payload-free malformed-text diagnostics are covered without repair. An isolated
wheel installation repeats reopened inspection and conversation preparation with
no source-checkout imports or runtime dependencies. Run this slice with
`python -B -m pytest tests/test_governing_state.py -q -o pythonpath=src`.
Historical-read checks reopen adoption, replacement and revocation at revisions
0 through 3, compare exact provenance and unchanged raw storage, reject stale
admission using a fresh proposal, and prepare later input from reloaded current
authority. Malformed selected-prefix evidence fails privately while earlier
reads remain usable. Synchronized WAL appends occur after history acquisition
and before reconstruction finishes, proving both a stable requested prefix and
rejection of a revision unavailable in the original snapshot.
