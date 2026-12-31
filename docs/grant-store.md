# Durable tool grants

`plaino.grant_store.GrantStore` is an optional SQLite owner for the immutable
records in `plaino.tool_permissions`. It saves authenticated user grants and
revocation, and atomically admits a call before the host dispatches it. Ordinary
chat does not need this module. Import it directly; it has no extra dependencies.

## Admit a call

```python
from tempfile import TemporaryDirectory
from pathlib import Path
from plaino.grant_store import GrantStore
from plaino.tool_permissions import PermissionProposal, grant_permission

with TemporaryDirectory() as directory:
    store = GrantStore(Path(directory) / "permissions.sqlite")
    call = PermissionProposal("chat-7", "send_message", "external")
    # The host authenticates this user event and checks conversation access.
    saved = store.create(grant_permission(
        call, source="user", user_event_id="user-12", grant_id="grant-3",
        now=100, expires_at=160,
    ))
    admitted = store.claim(
        "grant-3", call, expected_revision=saved.revision,
        attempt_id="attempt-8", call_id="call-2", now=110,
    )
    assert admitted.allowed
    assert admitted.receipt.grant.consumed_at == 110
    # Only this successful admission permits the host to attempt dispatch.
    # This example deliberately performs no external action.
    current = store.get("grant-3")
    assert store.claim(
        "grant-3", call, expected_revision=current.revision,
        attempt_id="attempt-9", call_id="call-2", now=111,
    ).reason == "already_used"
    assert store.get_receipt("attempt-8", "call-2") == admitted.receipt
```

## Find the calls admitted by one approval

When the host retained the original user approval event but not the generated
grant or call IDs, reopen the database and inspect that exact approval:

```python
reader = GrantStore("permissions.sqlite", read_only=True)
history = reader.inspect_approval(
    "chat-7", "user-12", max_receipts=10, max_bytes=64_000,
)
if history is not None:
    print(history.current.revision, history.current.revocation_user_event_id)
    for receipt in history.receipts:
        print(receipt.attempt_id, receipt.call_id, receipt.revision)
```

The exact, case-sensitive `(conversation_id, user_event_id)` pair identifies the
originating approval, never its revocation event. Missing approvals return `None`.
Both normal and read-only stores return a frozen `ApprovalHistory` containing
the current `StoredGrant` and only that grant's original `ConsumptionReceipt`
snapshots, ordered by admission revision. One read transaction keeps these facts
consistent even when another connection claims or revokes concurrently. The
first revocation remains on the current grant; it never rewrites old receipts.

Limits must be nonnegative exact integers (not booleans). `max_bytes` counts the
compact `ensure_ascii=False`, UTF-8 JSON of `dataclasses.asdict(history)`, using
`separators=(",", ":")`, including object/array framing. An unused grant still
needs room for its current snapshot. Overflow or inconsistent selected history
raises `ValueError` without a partial result; unrelated grants are not decoded.
Validation checks original terms, contiguous claims from revision 2, one-use
consumption and the current revision including any final revocation. This is
admission evidence, not proof of execution, current permission to dispatch,
grant selection, repair or regrant. Use the existing claim CAS for new effects.

## Reopen and inspect saved grants

Keep the conversation identity outside the grant inventory, such as in the
host's authenticated session. After restart, reopen the selected database in
read-only mode and list that conversation's current grants without retaining
their individual IDs:

```python
reader = GrantStore("permissions.sqlite", read_only=True)
saved_grants = reader.list_grants(
    "chat-7", max_grants=100, max_bytes=256_000,
)
for saved in saved_grants:
    print(saved.grant.grant_id, saved.revision, saved.grant.user_event_id,
          saved.grant.consumed_at, saved.grant.revoked_at,
          saved.revocation_user_event_id)
```

The inventory is one read snapshot, scoped to an exact conversation ID and
ordered by binary grant ID. Each item is the same validated `StoredGrant` as
`get`, including the lifecycle timestamps and revocation event. It is observation
only: no item claims a grant or authorizes dispatch. A later consequence must use
the existing writable store and its explicit expected-revision CAS:

```python
writer = GrantStore("permissions.sqlite")
observed = saved_grants[0]
admitted = writer.claim(
    observed.grant.grant_id, observed.grant.proposal,
    expected_revision=observed.revision,
    attempt_id="attempt-9", call_id="call-3", now=111,
)
```

If another process claims or revokes after inspection, the recorded revision is
stale and the write raises `GrantConflict`; inspect current state again before
making a new decision. Inventory limits must be finite, nonnegative integers
(Python `bool` is rejected). `max_grants` bounds item count. `max_bytes` bounds
the compact `ensure_ascii=False` UTF-8 JSON array of each returned `StoredGrant`
dataclass, including `grant`, revision, and revocation provenance. Even an empty
array uses two bytes. If either bound is exceeded, inspection raises `ValueError`
without returning a truncated tuple. Choose explicit limits appropriate to the
host's response budget. Successful and failed inspections release their read
snapshot before returning or raising, even when a caller retains the exception
and its traceback.

`read_only=True` requires an existing compatible version-1 GrantStore database.
It opens SQLite with read-only access, validates the schema without creating or
migrating tables, and permits `get`, `get_receipt`, `inspect_approval`,
`list_grants`, `list_receipts`, and `page_receipts`. A missing, incompatible, or
unavailable database fails visibly; no file or alternate store is created.
`create`, `claim`, and `revoke` on that instance raise `PermissionError`.
Reopen a normal `GrantStore(path)` when a current decision requires an existing
mutation/CAS operation.

Schema validation requires the grant columns and version plus complete unique
keys for `grant_id`, `(conversation_id, user_event_id)`, and the receipt pair
`(attempt_id, call_id)`. Those keys must use binary collation; partial indexes
and indexes with additional key columns do not qualify. Equivalent named unique
indexes are accepted. A missing key is an incompatible schema even when the
database is empty: inspection does not repair constraints or choose between
ambiguous identities.

Grant and receipt lookups and grant updates explicitly use binary equality,
including when compatible named indexes accompany columns with other default
collations. Case-distinct identities remain distinct through inventory, readback,
claim and revocation; a wrong-case lookup does not select an existing identity.

GrantStore binds identifiers, receipt cursor positions and JSON payloads as
literal SQLite `TEXT`. A host can keep `sqlite3.register_adapter(str, str.lower)`
for its own queries without changing what GrantStore saves or looks up. For
example, if `approve-ci` admitted `read-ci`, inspecting `approve-CI` still
shows its own history, and `get_receipt(attempt_id, "read-CI")` does not find
`read-ci`. A receipt cannot settle a lost answer or authorize a repeated read.
This boundary does not repair values already rewritten before storage.

Supply a real file path in an existing directory. A missing parent, unavailable
database or SQLite failure raises an exception; no memory fallback is installed.
Empty paths and `:memory:` are rejected before path conversion. At construction,
the supplied path is converted to an absolute path, available as `store.db_path`.
A relative path such as `permissions.sqlite` is pinned against the current working
directory at that time. Every later operation uses that pinned path even if the
working directory changes; reopening with `GrantStore(store.db_path)` selects the
same location. No database is discovered or created in the new working directory.
Pinning protects against working-directory changes only; it does not protect
against replacement of the file or changes to symlinks or their targets.

Each operation opens and closes a connection, so instances can be shared across
threads and separate processes can use the same path.
An explicitly selected existing SQLite file may use UTF-8, UTF-16le or UTF-16be.
TEXT readback uses SQLite's UTF-8 conversion interface and strict local decoding,
independently of the file encoding. The store does not change the encoding or
migrate the schema. Reopening preserves current grants and historical receipts.
SQLite serializes writers with a five-second busy timeout. No tool or network
operation runs inside a transaction. The database must reside on storage with
working SQLite locking and durability; distributed admission is not provided.

## Discover admissions after a lost acknowledgement

If a host retains the conversation identity but loses the claim acknowledgement
and its attempt/call identities, inspect historical admissions from the selected
database without claiming again:

```python
reader = GrantStore("permissions.sqlite", read_only=True)
receipts = reader.list_receipts(
    "chat-7", max_receipts=100, max_bytes=256_000,
)
for receipt in receipts:
    print(receipt.attempt_id, receipt.call_id, receipt.revision, receipt.claimed_at)
```

The complete tuple includes one-use and reusable admissions in binary attempt-ID,
then binary call-ID order, from one read snapshot. Conversation selection uses
the grant's indexed owner; each selected receipt's original snapshot must agree
with that conversation. Receipt readback validates identities, metadata and
payloads through the same private boundary as `get_receipt`. It does not decode
current grant payloads or compare historical revisions with current authority.
Later expiry or revocation leaves original admitted snapshots unchanged.

`max_receipts` and `max_bytes` are required nonnegative exact integers (`bool` is
rejected), validated before SQL. Byte accounting is
`len(json.dumps([asdict(r) for r in receipts], ensure_ascii=False,
allow_nan=False, separators=(",", ":")).encode("utf-8"))`: all receipt fields
(`attempt_id`, `call_id`, nested `grant`, `revision`, `claimed_at`), array brackets
and commas count. An empty array costs two bytes. Count or byte overflow raises
`ValueError` without returning a successful prefix. Malformed selected records
raise the fixed private consistency error. Cursors and the read transaction are
released on success or failure, including when an exception traceback is retained.

Enumeration performs no claims, revocations or dispatch. Receipt presence proves
only retained local admission; absence and presence do not prove external success,
failure or remote quiescence. Use discovered identities for reconciliation with
the effect owner, never as new permission to dispatch or retry.

## Page through a long admission history

Use `page_receipts` when a complete `list_receipts` inventory would exceed the
host's response budget. Reopen with the retained conversation identity and read
bounded pages without raising the complete-inventory allowance:

```python
reader = GrantStore("permissions.sqlite", read_only=True)
page = reader.page_receipts("chat-7", max_receipts=2, max_bytes=16_000)
boundary = page.boundary
while True:
    for receipt in page.receipts:
        print(receipt.attempt_id, receipt.call_id, receipt.revision, receipt.claimed_at)
    if page.continuation is None:
        break
    page = reader.page_receipts(
        "chat-7", max_receipts=2, max_bytes=16_000, cursor=page.continuation,
    )
```

`ReceiptPage` is immutable and contains `receipts` (a tuple), `boundary` (a
`ReceiptCursor` with no position), and `continuation` (a positioned cursor or
`None` when exhausted). Order is binary attempt ID, then binary call ID, as in
`list_receipts`. A continuation resumes strictly after the last returned pair;
there is no offset or requirement to retain all earlier results. Page count and
byte limits may change between calls. `max_receipts` and `max_bytes` are required
positive exact integers, excluding `bool`, floats, infinity and NaN. Even an
empty receipt array needs two bytes. Invalid limits or malformed/mismatched
cursors raise `ValueError` before row enumeration.

Byte accounting uses the same stable receipt representation as `list_receipts`:
`len(json.dumps([asdict(r) for r in page.receipts], ensure_ascii=False,
allow_nan=False, separators=(",", ":")).encode("utf-8"))`. Dataclass field order,
all nested grant fields, UTF-8 strings, array brackets and commas count. Page and
cursor metadata are outside this receipt-byte budget. `claimed_at` is the numeric
value read back from SQLite's REAL column, so an integer claim time reads back
and encodes as a float. Any request with `max_bytes < 2` raises
`ValueError("receipt page exceeds max_bytes; allow at least 2 bytes")`.
A count or byte boundary returns a nonempty prefix and an explicit continuation.
If the next single receipt cannot fit an otherwise empty page, the fixed error is
`ValueError("next receipt exceeds max_bytes; increase max_bytes")`; retry that
same cursor with a larger byte budget. No nonadvancing empty page is returned.

The first page captures the receipt table's maximum SQLite insertion `rowid`
inside its read transaction. Both returned cursors retain it as `upper_rowid`,
plus the exact `conversation_id`; a continuation also retains `after_attempt_id`
and `after_call_id`. Later admissions have larger rowids and are excluded even
if their binary IDs sort before the position. Pass `boundary` to restart the
same captured traversal; omit `cursor` to capture a new one including later
admissions. A zero upper boundary represents an initially empty receipt table.
The position must contain either both nonblank Unicode scalar IDs or neither;
the upper boundary must be an integer from 0 through SQLite's signed 64-bit
maximum, and a zero boundary cannot have a position. A different conversation,
including different case or Unicode spelling, is rejected with
`ValueError("invalid receipt cursor")`.

Before capturing or resuming a boundary, paging checks that the receipts table
has a physical SQLite rowid with no declared column named `rowid` (case
insensitive, including generated columns). A shadowed rowid or `WITHOUT ROWID`
layout raises `sqlite3.DatabaseError("receipt paging requires an unshadowed
SQLite insertion rowid")` without enumerating receipts or changing storage.
Use a compatible retained database for paging; this API does not migrate it.
These additional layout checks apply to `page_receipts`; existing complete
inventory and admission APIs retain their schema contracts.

Cursor fields can be retained by the host across restart without saving a
connection or transaction. For example, serialize `asdict(page.continuation)` as
JSON, then reconstruct `ReceiptCursor(**saved_fields)` from
`plaino.grant_store` and pass it to a newly opened reader. Cursors describe read
positions, not authenticated credentials; the host still authorizes conversation
access. They are valid only for the same retained database. Normal GrantStore
writes preserve receipts and their rowids. External rowid changes, database
replacement/restore or maintenance that renumbers rowids invalidate captured
boundaries; no cross-file or tamper-proof snapshot is promised.

Each page owns a separate read snapshot and releases its cursor and transaction
before returning or raising, even with retained failure tracebacks. There is no
transaction spanning host think time. Revocation and expiry between pages do not
change the immutable historical snapshots, and browsing never authorizes
dispatch. Selected receipts use the existing private readback checks. Count
lookahead and an exhausted byte budget check only existence, without decoding
later receipt identities or payloads. Byte accounting otherwise validates each
candidate needed to find the byte boundary. Corruption encountered there raises
the fixed consistency error without a partial result or storage changes.
Unselected conversations and receipt data beyond count or exhausted-byte
boundaries are not reconstructed. `list_receipts` keeps its
complete-inventory overflow behavior and existing CAS operations are unchanged.

## API

- `create(grant) -> StoredGrant` accepts a fresh `PermissionGrant`, with neither
  consumption nor revocation. Revision starts at 1. Grant IDs are never replaced.
  A `(conversation_id, user_event_id)` can create only one grant in this database;
  use a separate authenticated event identity for each grant. Replaying an event
  or grant ID raises `GrantConflict`, including after consumption or revocation.
- `get(grant_id) -> StoredGrant` returns the current immutable `grant`, integer
  `revision`, and optional `revocation_user_event_id`. Missing IDs raise `KeyError`.
- `claim(grant_id, call, *, expected_revision, attempt_id, call_id, now)` returns
  `ClaimResult(allowed, reason, revision, receipt)`. The revision must be a positive
  integer matching current state; a mismatch raises `GrantConflict`. Under one
  write transaction, the real permission API checks exact conversation/tool/effect,
  expiration, revocation, previous use, and validity start. Its denial reasons are
  preserved; denials do not change state. Every successful claim increments the
  revision, saves the next grant and inserts a receipt before returning `allowed`.
- `revoke(grant_id, *, expected_revision, source, user_event_id, now)` returns
  `StoredGrant`. Only `source="user"` is accepted. Revocation is serialized with
  claims and increments the revision. Repeated revocation at the current revision
  preserves the first revocation timestamp and event. It never restores consumption
  or rewrites an earlier receipt.
- `get_receipt(attempt_id, call_id)` returns the immutable `ConsumptionReceipt`,
  or `None`. The receipt includes the stable attempt/call IDs, exact admitted grant
  snapshot, committed revision and `claimed_at` timestamp. It remains available
  after expiry and revocation, with no cleanup or release API.
- `list_receipts(conversation_id, *, max_receipts, max_bytes)` returns the complete
  bounded tuple of historical admissions described above, without needing saved
  attempt/call identities or changing authority.
- `page_receipts(conversation_id, *, max_receipts, max_bytes, cursor=None)` returns
  a bounded `ReceiptPage`, with a reusable captured boundary and any continuation.
  It works on writable or read-only instances without changing authority.

Assign the attempt and call IDs before claiming. Their pair is unique across this
database, including across grants. A reusable grant (`one_use=False`) also records
each admission and increments its revision. Reusing an admitted pair with otherwise
valid authority returns `allowed=False, reason="already_claimed"` and the original
receipt. One-use authority instead fails the permission check with `already_used`;
stale revision checks run first. Retrieve the original receipt separately to
reconcile. An existing receipt is never fresh permission to dispatch again.

## Recovery and authority

Use current trusted host scope, registered tool effect and a trustworthy clock at
the claim boundary. Times are finite UTC epoch seconds and validity is
`granted_at <= now < expires_at`. A preview from `authorize` is not admission.
Pass the revision you observed; if stale, inspect current state before deciding
what to do. Do not turn conflicts into automatic effect retries.

Consumption and its receipt commit together using `BEGIN IMMEDIATE` and SQLite
full synchronous writes. Failure before commit rolls back both. A process failure
after commit never releases one-use authority, even if dispatch did not happen.
If the return value or effect acknowledgement was lost, read the receipt and
reconcile externally. The receipt proves admission only: it is neither an attempted
effect record nor a published outcome. This module does not dispatch, retry,
record outcomes, guarantee remote idempotency, or establish exactly-once effects.
Effect failure leaves the grant spent. A deliberate new attempt requires new user
authority and new attempt identity when the previous effect has been reconciled.

Authentication and authorization of user access remain caller responsibilities.
`source="user"` is provenance, not authentication. Never deserialize model or tool
output as authority, or let tool arguments choose the trusted conversation/effect.
This store does not inspect arguments or restrict targets, paths, recipients or
resource revisions. Enforce those conditions at dispatch. Revocation after admission
cannot undo a permitted attempt; the store cannot atomically coordinate a local
revocation with a remote effect. Any required later cancellation/recheck belongs
to the effect owner.

## Database ownership and verification

Tables `plaino_grant_schema`, `plaino_grants` and `plaino_grant_receipts` belong to
this module. The namespaced schema version is 1; unknown versions fail explicitly
without migration. Receipt update/delete triggers prevent accidental rewriting.

Before reconstructing authority or admission evidence, both grant and receipt
payloads must have SQLite TEXT storage before strict UTF-8 JSON decoding. Other
storage classes are rejected, including BLOBs containing otherwise valid UTF-8
JSON, regardless of the database encoding. Duplicate object members at any depth are
rejected, even when their values agree or their names become equal after escape
decoding (for example, `"one_use"` and `"one_\u0075se"`). Invalid JSON, nonfinite
numbers (including exponent overflow), lone surrogates in strings or keys, and
malformed grant/proposal shapes also fail. No members are discarded and no stored
data is repaired. All these failures raise
`ValueError("inconsistent grant store record")`; the formatted exception chain
excludes payload text and unknown member names.
Both queries obtain TEXT as UTF-8 bytes through SQLite, rather than casting TEXT
to the file's BLOB representation, and decode inside this error boundary,
including malformed UTF-8 retained in SQLite TEXT by an external writer. SQLite
I/O and transaction errors remain visible as SQLite errors.
Numeric metadata queries check SQLite storage types before returning values to
Python. Invalid TEXT revisions or claim timestamps, including malformed UTF-8,
raise the same fixed `ValueError` without decoding or exposing their contents.

Writes enforce the same Unicode scalar and finite-number constraints on retained
grant fields before insertion or mutation. Supplied indexed grant, event, attempt
and call identifiers also reject lone surrogates before SQLite binding, using a
payload-free `ValueError`. A tool name cannot be saved as escaped surrogate
authority that fails strict readback. Valid Unicode scalar strings, including
supplementary characters, remain supported and round-trip after reopening.
The pure permission API and the caller's authentication responsibilities are
unchanged.

Within each existing read or write transaction, grant readback checks that decoded
`grant_id`, `proposal.conversation_id` and `user_event_id` exactly match the indexed
row fields. Before interpreting or comparing those indexed identities, the query
requires SQLite TEXT storage and fetches its bytes without implicit Python text
decoding. The store then admits only strict UTF-8, nonblank Unicode scalar
strings inside its fixed-error boundary. Receipt-row `grant_id` uses the same
admission boundary. BLOBs, invalid bytes, encoded surrogates, incomplete multibyte
sequences and blank identities raise the fixed `ValueError` with no displayed
payload-bearing exception context. Identities are never replaced, normalized,
coerced or repaired; combining sequences and literal backslash-u text retain their
exact identity. Malformed stored values are consistency failures; SQLite schema,
locking, I/O and transaction failures retain their existing exception boundaries.
A revocation timestamp must be present if and only if
`revocation_user_event_id` is present. Stored grant revisions must be integers at
least 1, and a present revocation event must be a nonblank Unicode scalar string.
Revocation event TEXT is decoded as UTF-8 inside the fixed-error boundary; BLOB
values and malformed text are rejected. These checks apply to `get`, `claim` and
`revoke` before returning or using the stored grant. Receipt reconstruction checks
the decoded grant ID against the receipt row's grant ID, requires an integer
revision at least 2 and a finite numeric `claimed_at`, both for `get_receipt`
and duplicate-claim handling. SQLite affinity and NOT NULL constraints alone do
not establish these types. Any such inconsistency raises
`ValueError("inconsistent grant store record")`, without including identities or
payload values. Rejection does not change rows, revisions or receipts; the store
does not repair inconsistent records. Existing CAS and permission-check ordering
is preserved.

In UTF-16le and UTF-16be files, SQLite converts the two BMP noncharacters U+FFFE
and U+FFFF to U+FFFD. Before any identity lookup or mutation, the store rejects
caller strings containing either character in indexed identities: `grant_id`,
`conversation_id`, granting/revocation `user_event_id`, `attempt_id` and `call_id`
at their applicable create/get/claim/revoke/receipt boundaries. The fixed diagnostic
is `ValueError("grant store identities must round-trip exactly in the database encoding")`.
These spellings cannot read or mutate existing U+FFFD identities. U+FFFD itself,
other noncharacters retained exactly by SQLite, combining sequences and literal
backslash-u strings remain supported. UTF-8 files retain U+FFFE and U+FFFF exactly
and continue to admit them as distinct indexed identities. This restriction does
not apply globally to source evidence: unindexed tool names can contain these
characters because grant JSON escapes them before storage and restores them
exactly on readback. Authority and receipt ownership, schema version, SQL NULLs,
permission-denial ordering and historical snapshot semantics remain unchanged.

Receipts retain historical admission snapshots. Their own decoded grant must be
unrevoked. A one-use snapshot must contain `consumed_at` agreeing with its own
`claimed_at`; a reusable snapshot must retain `consumed_at=None`. Readback never
compares receipt payloads or revisions with current grant authority. Later
legitimate consumption, expiry or revocation does not invalidate a saved receipt
or make it fresh authority. Stale-revision and permission denials still precede
duplicate-receipt lookup, so those denials do not return invalid receipt evidence.

For both current grant rows (including revoked grants) and historical receipt
snapshots, a retained one-use consumption must satisfy
`granted_at <= consumed_at < expires_at` in that snapshot's original validity
interval: the start is inclusive and expiry is exclusive. Consumption exactly at
expiry or later raises the same fixed consistency error without changing storage.
This checks the exact decoded JSON numbers, without sampling a wall clock or
comparing historical evidence with current authority. Unconsumed expired grants
and originally valid receipts remain readable after expiry or later revocation.

The existing `claimed_at REAL` column stores binary64 timestamps. JSON snapshots
retain the original integer or float values, and the immediate claim result keeps
the caller's timestamp. Readback compares one-use consumption with `claimed_at`
using `float(consumed_at) == claimed_at` solely for receipt metadata consistency,
without rounding to a new precision. The original consumption interval is judged
from exact JSON values, independently of REAL rounding.

Reusable receipts have no exact `consumed_at` evidence. After metadata and
snapshot admission, readback requires their saved timestamp to satisfy the closed
binary64 envelope `float(granted_at) <= claimed_at <= float(expires_at)` using
that receipt's original snapshot. A timestamp strictly outside either rounded
bound raises the same fixed consistency error through `get_receipt` and applicable
duplicate-claim lookup, without writes or displayed payload-bearing context.
Equality at either rounded endpoint remains admitted: for example, a legitimate
integer admission at `9007199254740995`, below expiry `9007199254740996`, saves
`claimed_at` as `9007199254740996.0`. This conservative check retains precision
ambiguity, including a REAL value at expiry or outside the exact JSON interval
when it equals a rounded endpoint. It does not establish timestamp authenticity
or exact original validity, change stored values, consult current grant state,
or sample a wall clock. The exact one-use consumption interval and its REAL
metadata comparison remain unchanged.

For example, an admitted integer timestamp `9007199254740993` remains exact in
the JSON snapshot but reads back as `9007199254740992.0` in `claimed_at`. Exactly
representable fractional timestamps such as `110.125` remain exact. This is the
existing storage representation, not row repair or coercion of malformed metadata.
An admission at integer `9007199254740995` with expiry `9007199254740996` also
remains valid: its REAL `claimed_at` rounds to `9007199254740996.0`, while its exact
JSON consumption is below expiry. These checks do not transfer authentication or
effect reconciliation from the caller to the store.

These structural checks do not authenticate the source user event or detect
coordinated valid rewriting of indexed fields and payloads. Matching admissible
identities remain structurally consistent, even when externally rewritten; this
validation does not establish their provenance. Database administrators can
still alter the file/schema; this is not a tamper-proof security boundary. Protect
the file and its backups as authority. Restoring an old backup or replacing the
database can restore old authority; this module cannot detect database rollback
or replacement.

The database path can be the same explicitly supplied path used by a TurnStore.
Other tables and `PRAGMA user_version` are left alone. No TurnStore import, turn
copy, default database discovery, shared connection, or transaction across store
APIs is provided. Test shared-path behavior against the actual TurnStore when
composing them; an unrelated-table test establishes namespace isolation only.

With project source on `PYTHONPATH`, run
`python -m pytest tests/test_grant_store.py tests/test_tool_permissions.py -q -o pythonpath=src`.
Tests exercise real SQLite transactions, concurrent connections, CAS/revocation
races, a failed receipt insert,
immutable evidence, and child-process termination/restart before and after a
deterministic external boundary. Relative-path tests change the working directory,
verify admission/revocation and reopened evidence at the original location, and
independently read SQLite state to check an alternate database stays unchanged
and no alternate file is created when absent. They use the real permission API.
Structural consistency tests create valid grants through the public API, then
change only an indexed field or the JSON payload through an independent SQLite
connection. They reopen the store and check rejection of reads, claims and
revocations against unchanged persisted rows. Inconsistent receipt fixtures use
valid foreign-key grants with the production immutability triggers active; reads
and repeated claims reject them. Valid one-use and reusable receipts round-trip
after later consumption, expiry, revocation and reopen.
Payload storage tests bind otherwise valid public grant JSON as UTF-8 BLOBs and
independently insert BLOB copies of public admission snapshots. All three database
encodings reject these payloads without changing bytes, storage types, revisions,
receipts, schema or unrelated authority; stale and permission denials retain priority
over duplicate-receipt lookup, and diagnostics exclude private fixture values.
Hand-authored ambiguous JSON fixtures retain otherwise valid final values and
indexed identities; independent SQLite snapshots verify rejected reads and writes
leave grants, revisions and receipts unchanged. Unicode tests cover rejected
surrogates, raw malformed UTF-8 TEXT payloads and successful supplementary-character
readback after reopening. Raw-byte snapshots also verify that malformed stored
text remains unchanged after rejection.
Metadata fixtures independently insert or alter fractional, text and BLOB
revisions, malformed revocation events, invalid claim timestamps and contradictory
admission snapshots. They keep foreign keys and receipt immutability active,
verify unchanged rows after rejection, check complete formatted exception chains
and captured output for private fixture markers, and retain usable unrelated
authority. Fractional and large integer lifecycles verify the REAL timestamp
representation through later claims, expiry, revocation and reopen.
Encoding tests independently initialize real shared files in UTF-8, UTF-16le and
UTF-16be before constructing the store, then exercise public one-use and reusable
lifecycles through reopen, consumption, duplicate denial and revocation. Independent
SQL checks retain original snapshots, revisions, admission times, immutable
receipts and foreign keys. Rejected alias spellings preserve owned rows, storage
types, schema, encoding and unrelated owner data through reopen; a deliberate
valid claim remains usable. Separate SQL probes establish the two noncharacters'
conversion behavior. Strict JSON/privacy and timestamp-window fixtures also run
against all three file encodings.
Consumption-window fixtures alter only current JSON consumption or insert
otherwise consistent historical receipts at and after original expiry. They
verify rejection through current read/claim/revoke and receipt/duplicate paths,
unchanged raw rows and schema through reopen, private diagnostics, denial ordering
and deliberate valid admission. Valid lifecycles include the inclusive start,
the immediately preceding float below expiry, and positive/negative integer
consumptions whose REAL receipt timestamps round to expiry.
Reusable receipt fixtures copy public admission snapshots and change only the
claimed timestamp under a distinct pair, testing strict violations of both bounds
in integer and positive/negative fractional windows. Raw rows, storage types,
schema, revisions and receipt bytes remain unchanged through rejection and reopen.
Both lookup paths also reject while a caller handles a private exception, without
displaying that exception's context in the consistency error's traceback.
Public reusable lifecycles cover fractional and large positive/negative integers
rounding up or down, including rounded expiry equality; separate fixtures retain
the intentional ambiguity at both rounded endpoints.
Indexed-identity fixtures alter only conversation/event columns using bound raw
bytes cast to TEXT, with otherwise valid payloads and existing public histories.
Receipt fixtures prepare a distinct malformed parent identity before inserting
its referencing receipt, with foreign keys enabled and immutability triggers
intact. They check `foreign_key_check`, raw grant/receipt/schema snapshots, full
formatted diagnostics and captured output/logs, denial ordering and unrelated
authority. Valid one-use and reusable histories retain supplementary characters,
combining sequences and literal backslash-u identities through expiry, revocation
and reopen. Real exclusive locks and missing-column failures verify that SQLite
errors remain visible rather than becoming consistency failures.
Read-only inventory tests reopen without retained grant IDs, compare rows and
schema before and after inspection, enforce exact JSON byte/count limits, isolate
malformed records in other conversations, and exercise claim/revocation commits
during one read snapshot. A wheel smoke installs into a temporary target and
inspects grants from outside the source checkout.
Receipt-discovery tests compare historical one-use and reusable admissions with
independent SQLite rows and direct readback after revocation and expiry across
all three file encodings. They check exact byte/count bounds, malformed selected
identities/payloads, unchanged storage and exclusive access while failure tracebacks
remain retained. A barrier-controlled WAL test commits a claim and revocation
during enumeration and observes complete before/after inventories. The isolated
installed-wheel smoke also discovers admission identities after revocation.
Retained-exception cases verify exclusive SQLite access after count/byte overflow
and malformed selected JSON/TEXT; case-distinct grant and receipt histories verify
exact readback and CAS with nonbinary column defaults and binary unique keys.
These tests do not establish live tool/provider behavior or a combined TurnStore
integration.
Receipt-page tests reopen and traverse interleaved one-use/reusable histories in
all three encodings, compare original snapshots with independent SQLite rows,
serialize continuations, and retain the insertion boundary while later claims,
revocation and expiry occur. Exact UTF-8 prefix limits, repeated oversize and
corrupt-read failures with retained tracebacks, independent exclusive locks,
deferred corruption after a count boundary, and a concurrent WAL commit exercise
the bounded read contract. The installed-wheel smoke pages and resumes serialized
cursors outside the checkout using an isolated installation target.
