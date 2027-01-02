# Transactional turn storage

`plaino.store.TurnStore` is a small standard-library SQLite store for direct conversational turns. It keeps the original request, each tool attempt, each observed result, and the published response as separate immutable evidence. The database is the authority for recovery; model and tool calls happen outside its writer transactions.

```python
from plaino.store import TurnStore

with TurnStore("conversation.sqlite") as store:
    store.create_session("chat")
    store.append_user_message("chat", "Find the current status")
    store.begin_turn("chat", "turn-1", {"input": "Find the current status"})
    store.record_attempt("turn-1", "effect-1", {
        "type": "function_call", "call_id": "call-1", "name": "status",
        "arguments": {"scope": "project"},
    })
    # Execute the tool after record_attempt commits, then record its observation.
    store.record_observation("turn-1", "effect-1", {"state": "ready"})
    store.publish_turn("turn-1", {
        "id": "response-1", "status": "completed", "output": [{"text": "Ready"}],
    })
```

## Initialization

The caller selects the SQLite file. Missing journal tables and indexes are
created together in one explicit deferred transaction. Failed setup rolls back
new schema objects and preserves preexisting schema and data; it does not migrate
incompatible tables. The acquired connection is closed on failure. The original
exception propagates unchanged when cleanup succeeds. If rollback or close also
fails, a `BaseExceptionGroup` (an `ExceptionGroup` for ordinary exceptions)
retains the original error and each cleanup failure, including their tracebacks.
Cleanup failure is not evidence that rollback or resource release succeeded.

A complete writable reopen does not start a schema transaction or reserve the
writer. The schema read finishes before missing objects are created, allowing
concurrent initialization without upgrading a retained read lock. Read-only
reopening validates without creating or changing schema. Existing SQLite
settings, the five-second busy timeout and subsequent publication transactions
are unchanged. Construction and inspection never execute, replay, reconcile or
publish an unresolved effect.

## Envelopes and boundaries

Session IDs, turn IDs, effect IDs and tool `call_id` values are non-empty strings and are unique at their respective boundaries. Requests, tool calls, observations and responses are JSON objects. A tool call requires `call_id`, `name` and `arguments`; arguments may be a JSON object or a provider-compatible JSON string. User messages are stored as `{id, role: "user", content}`. Assistant messages contain the compact JSON response envelope as their content so reopening the database does not lose provider fields.

All object keys must be strings, including objects nested inside arrays or tool arguments. Non-string keys are rejected rather than converted (for example, `1` and `"1"` cannot silently collapse into one field). JSON strings and keys must also be strictly UTF-8 encodable Unicode scalar values: lone high or low surrogate code points are rejected at the JSON boundary. Invalid keys, malformed Unicode, non-finite numbers and unserializable values raise `ValueError` before a writer transaction begins, leaving records, messages and events unchanged. Valid supplementary characters remain unchanged after persistence and reopen. String-valued tool arguments are preserved verbatim; the caller owns validation of their embedded JSON.

`begin_turn` commits a proposal. `record_attempt` commits the stable effect identity and call envelope; it does not execute the tool. `record_observation` commits the result exactly once. `publish_turn` requires every attempted effect to have an observation and atomically stores the response, assistant message and published event. Duplicate IDs, mismatched turn/effect ownership, repeated observations and repeated publication fail without changing earlier records.

`events(session_id)` reads the append-only event stream in commit order. Each event includes its ID, type, turn/effect identity, and JSON data. User messages are available from `messages(session_id)`; turn events cover the proposal and effect/publication lifecycle.

`messages`, `events` and `recover` obtain returned text cells as raw bytes with
their SQLite storage class before SQLite can implicitly decode them. Message
roles/content, event identities/kinds/payloads, turn identities/requests/responses
and effect identities/call IDs/tool calls/results must be SQLite TEXT containing
Unicode scalar strings, strictly decoded in the database's declared encoding
(UTF-8, UTF-16le or UTF-16be). Raw BLOB casts retain that encoding; admission
does not transcode through SQLite. BLOB cells are rejected even when their
bytes contain valid Unicode or JSON. Invalid encoded text, lone surrogates and other
storage classes raise exactly `ValueError('invalid stored turn text')`, with
payload-bearing decoding context suppressed from displayed tracebacks. SQL NULL
remains absence only for optional event identities, turn responses and effect
results. Admission neither coerces nor repairs stored values and does not add
an extension-field schema or change write admission.

After text admission, `events` and `recover` admit stored JSON before returning
evidence. Every event payload, turn request, non-NULL response, tool call and non-NULL result must
decode to a JSON object, matching the structural write boundary. Duplicate
members are rejected recursively, even when their values are equal or their
names match only after escape decoding. Malformed JSON, other root shapes,
`NaN`, `Infinity`, `-Infinity`, numbers overflowing to nonfinite floats and
decoded lone surrogates in keys or values are rejected too. Standard decoder
recursion exhaustion receives the same category, without changing runtime
recursion settings or adding a lower nesting limit.

A rejected JSON read raises exactly `ValueError('invalid stored turn JSON')`, with
payload-bearing decoder exception context suppressed from displayed tracebacks.
It returns no accepted prefix, observed result or published turn projection.
SQLite query, schema and I/O errors retain their SQLite exception boundaries.
SQL NULL remains absence for optional responses/results; encoded JSON `null`
is invalid evidence. Valid finite JSON values, extension fields, whitespace and
escape variations preserve their decoded meaning. Tool argument strings remain
opaque, and `messages` returns its original text, including canonical assistant
response strings, without interpreting it as JSON.

Readback admission is structural validation, not evidence authentication. It
does not compare duplicate copies of evidence or detect coordinated rewriting
into valid JSON, database replacement or a false external observation. Failed
inspection changes no stored bytes, records or schema and performs no repair,
reconciliation, dispatch or publication. A selected valid session can still be
inspected when another session contains invalid evidence; all-session recovery
rejects an applicable invalid turn/effect row.

## Recovery and crash behavior

`recover(session_id=None)` returns every proposed turn with its request, effects and response. An unobserved attempt has status `unknown`, and its turn has status `needs_reconciliation`. This is the ambiguous window after a process can have crossed an external boundary but lost its acknowledgement. Recovery does not replay it, infer success, or permit publication until a caller reconciles the effect and records an observation. A turn with no effects remains `proposed` and can be published once its response is ready.

Each `recover` call reads its selected turns and all their effects from one
SQLite snapshot, including when no session filter is supplied. Requests,
responses, observations and derived statuses therefore describe the same
snapshot even if another connection publishes or inserts records during the
read. Results retain turn/effect insertion order and contain detached values.
This applies to both writable and read-only stores.

When the connection has no active transaction, recovery opens a savepoint for
its read snapshot. The first query establishes that snapshot; recovery closes
its cursors and releases the savepoint before returning or propagating a query
or decoding failure. This inspection does not issue `BEGIN`, reserve the writer
or change journal mode, including when called during request admission.
Message and event reads also close their cursors on text or JSON admission
failure. Rejection releases only recovery's owned snapshot, so another writer can continue normally.
If the caller already owns a transaction, recovery uses that transaction's
snapshot (including its local changes) and leaves its lifetime to the caller,
without committing, rolling back or releasing a caller savepoint. Separate
public read calls (`recover`, `messages`, `events`) do not share a snapshot unless
the caller supplies a surrounding transaction; a later call normally sees newly
committed records.

Each mutating method uses a short `BEGIN IMMEDIATE` SQLite transaction with foreign keys and a busy timeout. A failed insert or constraint rolls back its complete event batch. SQLite provides writer serialization across connections; external I/O must remain between committed store calls. This implementation does not claim remote idempotency, distributed locking, or exactly-once external effects.

Opening a writable store creates missing tables and indexes effects and publication
events by turn ID. Older journals remain readable without the indexes; a read-only
open never adds them. There is no migration for incompatible table layouts.

## Read-only inspection

`TurnStore(path, read_only=True)` opens only the explicitly selected existing
SQLite file using a `mode=ro` URI. Paths are escaped for Unicode and literal URI
characters on Windows and POSIX. `read_only` accepts only `bool`, defaults to
`False`, and is a keyword option. No schema creation or migration runs in
read-only mode: opening validates the required tables, column types and rowid
access used by the store. Missing files, directories, non-SQLite files and
incompatible schemas raise SQLite errors without creating a fallback database.

```python
from plaino.store import TurnStore

with TurnStore("interrupted.sqlite3", read_only=True) as store:
    turns = store.recover("chat")
```

Read-only stores support `sessions`, `session_page`, `messages`, `events`, `message_page`,
`event_page`, `publication`, `recovery_page`, `unpublished_page`, `unobserved_page`, `read_unobserved_attempt`,
`read_pending_dispatch`, `recover` and `export_transcript`
with their normal detached return values and ordering. Except for `sessions`,
`session_page`, `unpublished_page` and `unobserved_page`, these APIs include original payloads; use
the [CLI status command](cli.md#inspect-saved-recovery-state) for the restricted
identity/status projection. Every mutation (`create_session`,
`append_user_message`, `begin_turn`, `record_attempt`, `record_observation`,
`publish_turn`) rejects with `PermissionError` before starting a write
transaction when given valid inputs. SQLite also enforces read-only access at
the connection boundary. Invalid inputs can fail validation first.

Inspection does not create a session, publish an outcome or retry an attempt.
An observed effect remains `observed` even when its turn is still `proposed`;
only a published response makes a turn `published`. The caller owns
reconciliation using the original evidence and independent external outcome
checks. Recovery IDs are local locators, not grants or provider completion
claims. The CLI guide includes an executable offline interruption-to-inspection
example with no external dispatch.

## Read one published turn

For a saved durable conversation, run:

```sh
python -m plaino.cli --state conversation.sqlite --session-id release --state-status --durable-stream
```

Choose the `turn_id` of the desired `published` entry in `turns`, not an effect
ID, provider response ID or message position. For direct chat omit
`--durable-stream`. Status reports identities and statuses, not answers.
Once you have the pair, a separate Python host needs no credentials or history
scan. For example, to display the saved answer instead of a stream preview:

```python
import json
from plaino.session import prepare_conversation_history
from plaino.store import TurnStore

turn_id = input("Published turn ID: ")
with TurnStore("conversation.sqlite", read_only=True) as store:
    receipt = store.publication("release", turn_id, max_bytes=65_536)

if receipt.get("schema") != "plaino.session.turn/1":
    raise ValueError("expected a conversation receipt")
rows = [{"role": "assistant", "content": json.dumps(receipt)}]
for message in prepare_conversation_history(rows):
    if message["role"] == "assistant":
        print(message["content"])
```

`publication(session_id, turn_id, *, max_bytes)` returns the detached original
response object, including any native provider receipts. The host above checks
the conversation schema and projects the assistant envelope. The store accepts
host-defined objects too; it adds no schema, speaker or authority.

On writable and read-only stores one SQLite statement selects only the exact
pair's `response_json`. The turn must have exactly one `published` event for
the same session with no effect ID, and no pending effects. Missing or foreign
IDs, inconsistent publication markers and unpublished turns (including
reconciliation without publication) raise `KeyError`. A later interruption
neither hides an earlier publication nor becomes resolved by reading it.
The lookup never decodes requests, separate effect payloads or other receipts,
and does not compare message or event payloads. It closes its cursor and preserves
any caller transaction and its snapshot, including local changes.

IDs must be nonblank strings. `max_bytes` must be a positive `int` (not `bool`).
Only the response object counts, as compact UTF-8 JSON with `ensure_ascii=False`
and `separators=(",", ":")`. Exact fits succeed; overflow raises
`ValueError("publication exceeds max_bytes")`. Invalid arguments and malformed
stored TEXT or JSON also raise `ValueError`. The selected object is decoded
before charging, so memory use can scale with that one response.

## Rediscover saved conversations

After deliberately selecting a database file, use
`sessions(*, max_sessions, max_metadata_bytes) -> tuple[str, ...]` on a writable
or read-only store to discover its exact conversation identities before loading
history or recovery evidence:

```python
with TurnStore("conversation.sqlite", read_only=True) as store:
    identities = store.sessions(max_sessions=100, max_metadata_bytes=16_384)
    # Present identities for deliberate selection, then read only that session.
    if "chat" in identities:
        history = store.messages("chat")
        unresolved = store.recover("chat")
```

The catalogue reads only `sessions.session_id` in `sessions.rowid` insertion
order. Empty sessions and sessions with only a user message are included.
Identities retain their original spelling, including combining characters;
there are no inferred titles or completion claims. Prompts, responses, grants,
bindings and effect payloads are neither loaded nor returned. Malformed message
or request evidence does not prevent discovery, but a later selected history
or recovery read still applies its normal admission checks.

Both limits are required nonnegative integers, excluding `bool`, validated
before SQL access. `max_sessions` counts identities; `max_metadata_bytes` counts
their strict UTF-8 bytes, regardless of the database's storage encoding.
Exact allowances succeed. An empty database returns `()` even with zero limits;
a zero count allows only an empty catalogue. The result is complete or an error:
the first excess row raises `ValueError('sessions exceeds max_sessions')` or
`ValueError('sessions exceeds max_metadata_bytes')`, with no partial tuple or
silent truncation. Invalid limits raise `ValueError` naming the limit.

Identities pass the existing raw TEXT/type/encoding admission before decoding;
non-TEXT and malformed encoded identities raise
`ValueError('invalid stored turn text')`. Empty or whitespace-only identities raise
`ValueError('session_id must be a nonempty string')`. SQLite errors propagate.
The owned cursor closes on success and failure. This single SELECT does not
start a writer transaction or alter a caller-owned transaction's lifetime;
without a surrounding caller transaction, later reads may see newer commits.
The result is bounded, though one stored identity can require proportional
memory before its byte budget is checked.

The selected file is the trust boundary: identities are local locators, not
authentication, authority, grants or evidence that an external effect completed.
Catalogue discovery does not search other files, validate their payloads, create
sessions, change schema, reconcile effects or execute model/tool work. Hosts own
file selection, identity presentation and subsequent deliberate selection.

### Page through a large catalogue

Use `session_page(*, limit, max_metadata_bytes, after_id=0, upper_id=None)` when
the complete catalogue exceeds one read allowance. It works on writable and
read-only stores and uses the same canonical `sessions` table:

```python
with TurnStore("conversation.sqlite", read_only=True) as store:
    page = store.session_page(limit=20, max_metadata_bytes=4096)
    boundary = page["upper_id"]
    while True:
        for row in page["rows"]:
            print(row["session_id"])
        if page["exhausted"]:
            break
        page = store.session_page(
            limit=20, max_metadata_bytes=4096,
            after_id=page["next_after_id"], upper_id=boundary,
        )
    # After deliberate selection, use the exact identity with existing APIs.
    selected = "chat"
    recovery = store.recover(selected)
```

Each detached page contains `rows` of `{id, session_id}`, a reusable `upper_id`,
`next_after_id` and `exhausted`. Rows follow insertion order, preserving complete
identities literally. `limit` is a required positive integer; the byte allowance
and positions are nonnegative integers. All exclude `bool` and nonintegers;
invalid arguments raise `ValueError` naming the argument before SQL. Arbitrarily
large finite Python integers are accepted without SQLite binding overflow.

An omitted upper boundary captures the maximum session insertion position in
the call's snapshot, or zero for an empty catalogue. `after_id` is exclusive and
`upper_id` inclusive. Reuse the captured boundary to exclude later inserts even
when their names sort before existing names; explicitly start a new traversal
to include them. More matching identities yield `exhausted=False` and the last
returned position as `next_after_id`. Otherwise `exhausted=True` and
`next_after_id=None`, including full final pages, empty catalogues and positions
at or beyond the boundary. Keep positions with their source file. They are local
catalogue locators, never chronology, permission or evidence of completion.

The byte charge is the sum of strict UTF-8 session identity bytes, excluding row
IDs and page framing and independent of SQLite's UTF-8/UTF-16 storage encoding.
Exact fits succeed. If the next identity exceeds the remaining allowance after
a nonempty prefix, that prefix is returned and continuation leaves the identity
unconsumed. An identity that cannot fit an empty page raises the fixed actionable
`ValueError('session identity exceeds max_metadata_bytes; increase max_metadata_bytes')`.
Increase the allowance to continue; identities are never truncated and a
nonadvancing empty success is never returned. Zero bytes permits only an empty
range. `sessions` retains its existing all-or-error contract.

Only session metadata is queried. Selected identities pass the same private
TEXT/type/encoding and nonempty admission described above; continuation probes
read positions alone. Malformed original payloads in other tables cannot block
browsing, and unknown attempts retain their original recovery facts. Each call
captures its boundary and rows in one read snapshot. Owned cursors and snapshots
close on success or failure before returning, so detached pages and retained
exceptions do not keep a read lock. A caller-owned transaction/savepoint supplies
its own snapshot and local changes and is neither committed nor rolled back.
Pages reserve no writer and change no records or journal mode. Later calls may
see newer commits; the boundary fences inserts, not external rewrites, deletions
or database replacement. One selected identity can still require proportional
memory before its byte allowance is checked. Browsing performs no dispatch,
publication or reconciliation.

## Browse bounded pages

After selecting one session, use either public read:

```python
message_page(session_id, *, limit, max_bytes, after_id=0, upper_id=None)
event_page(session_id, *, limit, max_bytes, after_id=0, upper_id=None, turn_id=None)
```

Both return a detached dictionary with `rows`, `upper_id`, `next_after_id` and
`exhausted`. Message rows have the same `{id, role, content}` shape as `messages`;
event rows have the same `{id, turn_id, effect_id, type, data}` shape as `events`.
IDs are the original database row IDs, ordered ascending, with possible gaps
from other sessions. Assistant content remains its exact original response
string; event `data` preserves decoded JSON values, including extension fields
and opaque tool argument strings. Neither API derives outcomes or current
instructions: an unresolved attempt remains an `attempt`, without an invented
observation. Mutating returned rows does not modify storage or later reads.

`after_id` is exclusive and defaults to zero. With `upper_id=None`, the call
captures the selected session's maximum message or event ID (zero when empty)
in its read snapshot. An explicit `upper_id` is inclusive and returned unchanged.
Reuse that boundary for each subsequent page of the same table/session. When
more matching rows exist within the boundary, `exhausted` is `False` and
`next_after_id` is the last returned ID. Otherwise `exhausted` is `True` and
`next_after_id` is `None`, even if the final page fills `limit` exactly. Unknown
sessions, empty sessions and ranges with no matching rows yield empty exhausted
pages. `after_id >= upper_id` also yields an empty exhausted page.

For events, optional `turn_id` is a nonblank literal string, admitted before SQL
without trimming, normalization or wildcard matching. `None` keeps the session-wide
read. A supplied ID filters by the exact session/turn pair before retrieving or
decoding payloads. The same filter applies to the captured maximum ID and the
identity-only lookahead. Missing or cross-session turns yield empty exhausted
pages (captured `upper_id=0`). IDs remain global event IDs, not turn-local positions.
Reuse the same selector and boundary for continuation. This selects original
evidence, not turn status, governing authority or reconciliation permission.
Only complete selected envelopes count against `max_bytes`; unrelated earlier,
later or foreign payloads are neither decoded nor charged, even if corrupt or
oversized. Selected corruption or overflow still fails the whole page. This works
on writable and read-only legacy journals with no new catalogue or schema migration;
the snapshot ownership rules below are unchanged.

```python
from plaino.store import TurnStore

with TurnStore("conversation.sqlite", read_only=True) as store:
    page = store.message_page("chat", limit=2, max_bytes=16_384)
    boundary = page["upper_id"]
    while True:
        for message in page["rows"]:
            print(message["role"], message["content"])
        if page["exhausted"]:
            break
        page = store.message_page(
            "chat", after_id=page["next_after_id"], upper_id=boundary,
            limit=2, max_bytes=16_384,
        )
```

Use `event_page` identically, capturing its own boundary. Later appends through
other connections are excluded when the boundary is reused. Start a new
traversal explicitly with `upper_id=None` to include them. Boundaries are local
locators for append-only traversal, not authentication, a transaction spanning
page calls, or protection against external database rewrites/deletion/replacement.
There is no total ordering between message and event IDs. Keep the selected
file, session and table associated with each boundary.

`limit` must be a positive integer. `max_bytes`, `after_id` and explicit
`upper_id` must be nonnegative integers. All exclude `bool`; invalid arguments
raise `ValueError` naming the argument before any SQL, including snapshot setup.
Limits and bounds accept arbitrary Python integers, including values beyond
SQLite's signed 64-bit row ID range. Session validation matches `messages` and
`events`.

The byte charge is the sum of the strict UTF-8 byte lengths of each complete
returned row envelope serialized with Python
`json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":"))`.
It includes IDs, field names, punctuation, nullable identities, escaped text
and complete nested JSON. It excludes the outer page dictionary and list
delimiters/separators. This rule is independent of the database encoding and
stored JSON whitespace/escape spelling. Row keys use the order shown above;
nested objects retain stored member order. Exact-fit allowances succeed. A zero
allowance permits only an empty page. Accounting traverses containers iteratively
and uses the standard encoder only for scalars, preserving this byte charge
throughout the stored JSON decoder's admitted nesting range without changing
runtime recursion settings. The selected row budget is the next
`limit` matching rows, or all remaining rows if fewer exist. If those rows do
not fit, the call raises `ValueError('page exceeds max_bytes')`, returning no
successful prefix and truncating no text. Callers can deliberately request a
smaller row limit or larger byte allowance.

Only those selected payload rows are read/decoded, followed by an identity-only
lookahead to determine continuation. Payloads outside the page, before the
exclusive lower bound, beyond the upper bound, or in another session are not
decoded. Each selected row uses the existing strict raw TEXT and JSON admission;
malformed selected values raise the same private `invalid stored turn text` or
`invalid stored turn JSON` errors described above. SQLite errors propagate.
Returned bytes/row count are bounded, but one stored row and its decoding and
serialization can require proportional memory before budget rejection.

Each call uses one read snapshot for boundary capture, selected rows and
lookahead. When it owns the snapshot, it closes cursors and releases its
savepoint on success, overflow or failure; no writer transaction or journal-mode
change is issued. A surrounding caller transaction supplies its own snapshot,
including local changes, and retains its lifetime. Subsequent calls normally
see newer commits while still honoring an explicitly reused upper boundary.
These reads do not create a second journal, reconcile, publish, or execute work.
Existing complete reads and transcript export retain their contracts.

## Locate unpublished turns across sessions

```python
unpublished_page(*, limit, max_metadata_bytes, after_id=0, upper_id=None)
```

If execution stopped between a durable proposal and its first attempt,
`unobserved_page` has no effect to find. Instead, look for turns whose
`response_json` is SQL `NULL`. Each appears once in turn insertion order as
`{id, session_id, turn_id, attempt_count, unobserved_count}`. The counts include
all stored effects and the subset with SQL `NULL` results, respectively,
including local markers. No request, response, message, event, call or result
body is decoded. The store selects the page first, then counts matching
effects in the same snapshot. On an unindexed database this can scan the
effects table, but it does not build an index of result bodies. The scan skips
effect keys larger than the largest selected turn ID in the database encoding
before reading their contents. Both locators
check for more rows at the count limit by position alone, without fetching
the next identities. Unpublished history includes **reconciled** turns: recording
an operator decision does not publish the abandoned answer.

For streamed chat, use the turn position `id` to read just the selected record
through the [durable runner](streaming-store.md), not the generic store's
`proposed` status. Here `client` is the host's streaming client; inspection
does not call it.

```python
from plaino.store import TurnStore
from plaino.streaming_store import DurableStreamingTurnRunner

with TurnStore("conversation.sqlite", read_only=True) as store:
    page = store.unpublished_page(limit=20, max_metadata_bytes=4096)
    if page["rows"]:
        selected = page["rows"][0]
        runner = DurableStreamingTurnRunner(client, store)
        rows = runner.recovery_page(
            selected["session_id"], after_id=selected["id"] - 1, upper_id=selected["id"],
            limit=1, max_effects=20, max_bytes=65_536,
        )["rows"]
        if not rows or any(rows[0][key] != selected[key] for key in ("id", "session_id", "turn_id")):
            raise RuntimeError("Position changed; rediscover the turn")
        print(rows[0]["status"])
```

As with `session_page`, pass a positive `limit` and nonnegative byte budget.
Only the strict UTF-8 bytes of both identities per row count. Exact fits succeed;
a later overflow leaves the next row for continuation. If the first row cannot
fit, increase `max_metadata_bytes` after `ValueError`. Until `exhausted`, pass
`next_after_id` as the exclusive `after_id` and reuse the inclusive `upper_id`:
the initial maximum position across **all** turns (zero if empty). Each call
uses one snapshot and preserves any caller transaction. Otherwise later pages
reflect new observations and omit newly published turns, but exclude inserts
beyond that boundary. Restart discovery if the database or positions change.

Neither counts nor empty pages prove remote status or grant clearance. Even
zero attempts can classify as `needs_reconciliation`. Serialize session access,
recheck current identities, effects and publication, and independently verify
provider entry or outcome before an explicit operator decision via `runner.reconcile`
on a writable store. An interrupted request is not evidence of no provider entry.

## Locate unobserved attempts

```python
unobserved_page(*, limit, max_metadata_bytes, after_id=0, upper_id=None)
```

Use this cross-session locator after reopening a selected database. It joins
`effects` to `turns` and returns only effects whose stored `result_json` is
SQL `NULL`, without decoding request, response, tool-call, observation, event
or message bodies. Each row is an identity-only locator:
`{id, turn_position, session_id, turn_id, effect_id, call_id}`. `id` is the
effect insertion position; `turn_position` is the turn insertion position used
by `recovery_page`. Rows are ordered by effect position, not grouped by session.
To find the original target of a pending read without loading even the other
results in its turn, pass the exact locator to `read_unobserved_attempt`:

```python
import json
from plaino.store import TurnStore

with TurnStore("conversation.sqlite", read_only=True) as store:
    page = store.unobserved_page(limit=20, max_metadata_bytes=4096)
    for locator in page["rows"]:
        if locator["session_id"] == "chat" and locator["call_id"] == "settings":
            attempt = store.read_unobserved_attempt(locator, max_bytes=1024)
            call = attempt["tool_call"]
            if call["name"] == "read_pin":
                target = json.loads(call["arguments"])
                print(target["path"], target["revision"], attempt["status"])
```

This first-page example prints `ci.toml r7 unknown` for a `read_pin` call
with those JSON-string arguments. The reader returns the six locator fields, `status="unknown"` and
the detached original `tool_call`, including native fields and unchanged
argument strings or objects. It reads neither turn bodies nor events, sibling
calls, results or dispatch diagnostics. `max_bytes` is a required nonnegative
integer (not `bool`) counting the whole returned object as compact UTF-8 JSON
without ASCII escaping. An exact fit succeeds. The bound is on the returned
envelope, not the memory needed to decode the selected call.

On normal and read-only stores the lookup checks both positive positions and
all four nonblank IDs together in one snapshot. The owner must be unpublished,
the result SQL `NULL`, and the stored call ID must match. Invalid locators,
malformed selected evidence and over-budget envelopes raise `ValueError`.
An existing caller transaction keeps its snapshot; on a fresh read a committed
observation invalidates the old locator. Restart discovery rather than replaying
the call. This is attempted input, not evidence of execution or authority to
retry. Seek independent readback.

To check whether that function reached its handler, use the same locator with
`read_pending_dispatch`. For example, after a 70,000-byte manual read, a
65,536-byte `recovery_page` cannot return the whole turn. The recorded timeout
for the subsequent `settings` call fits a 4,096-byte report in both direct and
streamed runs:

```python
with TurnStore("conversation.sqlite", read_only=True) as store:
    page = store.unobserved_page(limit=20, max_metadata_bytes=4096)
    locator, = [item for item in page["rows"]
                if item["session_id"] == "chat" and item["call_id"] == "settings"]
    report = store.read_pending_dispatch(locator, max_bytes=4096, max_effects=16)
    print(report.phase, report.handler_started, report.action.value)
    # failed True await_readback
```

The same six locator checks, unpublished owner and unknown result are required
in one SQLite snapshot, including the diagnostic lookup. `max_effects` is a
positive integer bounding all effect identities in the owning turn, including
observed siblings. SQLite's JSON functions check the function kind and diagnostic
ownership, type, name and link before returning their bodies. Keys match exactly
after decoding, and `arguments.effect_id` must be a JSON string. Repeated link
keys (including `arguments` or its `effect_id`), competing links and collisions with another
call are errors, not missing diagnostics. Python decodes only the selected call
and its diagnostic, not other results, model requests, events or turn bodies.
Neither bound limits SQLite's internal work or the memory needed to decode
selected evidence.

`max_bytes` is a nonnegative integer counting the complete detached
`dataclasses.asdict(report)` encoded as strict UTF-8 JSON with `ensure_ascii=False`,
`allow_nan=False` and `separators=(",", ":")`. Exact fits succeed. Neither
limit accepts booleans. Overruns, stale locators, non-function attempts and
inconsistent links raise `ValueError`, not a partial report. See
[pending dispatch recovery](recovery.md#inspect-a-pending-function-dispatch)
for missing and unobserved diagnostics.

The `unobserved_page` dictionary contains `rows`, `upper_id`, `next_after_id`
and `exhausted`. Its cursor and snapshot rules match `session_page`: `limit` is
positive, the byte allowance and positions are nonnegative, and an omitted
`upper_id` captures the maximum position of **all** effects (zero if empty).
Until exhausted, pass `next_after_id` as the exclusive `after_id` and reuse
the inclusive `upper_id`. The byte budget counts only the four exact text
identities per row in strict UTF-8. Exact fits succeed. If the next row does
not fit, the page stops before it; if even the first row cannot fit, increase
`max_metadata_bytes` after `ValueError`. Positions and framing cost no bytes.

Each call uses one read snapshot and preserves any caller transaction and
its snapshot. Otherwise later pages see newly committed observations: those
effects disappear, but attempts beyond the captured boundary stay excluded.
Malformed selected identities fail admission; unrelated damaged bodies do not
block discovery. Keep both positions with their database. Rewrites, `VACUUM`
or file replacement can invalidate positions; recheck identities and current
status, and restart discovery on mismatch. An empty page is **not** clearance
to resend: even a proposal with no unobserved attempts can still block work.
Only the runner or reconciliation owner can authorize continuation.

## Browse bounded recovery records

```python
recovery_page(session_id, *, limit, max_effects, max_bytes, after_id=0, upper_id=None)
```

Use this read after reopening one selected conversation to inspect complete
requests, responses and correlated attempted effects without loading every saved
request. It returns the same page dictionary as `message_page`: `rows`,
`upper_id`, `next_after_id` and `exhausted`. Each row is the complete `recover`
record with an additional first key `id`, the turn's SQLite insertion position:
`{id, turn_id, session_id, status, request, response, effects}`. Turns and their
effects retain insertion order; Unicode turn IDs are not sorting keys. Positions
can have gaps belonging to other sessions. Effect records retain `effect_id`,
`call_id`, `status`, `tool_call` and `result`. Values are detached and use the
same strict stored TEXT/JSON admission and status semantics as `recover`:
unobserved effects remain `unknown`, their turns need reconciliation, and an
observed unpublished turn remains `proposed`.

```python
from plaino.store import TurnStore

with TurnStore("conversation.sqlite", read_only=True) as store:
    page = store.recovery_page("chat", limit=2, max_effects=20, max_bytes=65_536)
    boundary = page["upper_id"]
    while True:
        for turn in page["rows"]:
            print(turn["turn_id"], turn["status"])
        if page["exhausted"]:
            break
        page = store.recovery_page(
            "chat", limit=2, max_effects=20, max_bytes=65_536,
            after_id=page["next_after_id"], upper_id=boundary,
        )
```

`limit` is a required positive integer counting turns. `max_effects` and
`max_bytes` are required finite nonnegative integer budgets for the whole page.
`after_id` is an exclusive nonnegative insertion position; an explicit `upper_id`
is inclusive and nonnegative. All exclude `bool`, nonintegers and negative values;
invalid arguments raise `ValueError` naming the argument before SQL. A session
must be a nonempty string. Arbitrarily large Python integer budgets and bounds
are accepted without overflowing SQLite integer bindings.

An omitted upper boundary captures the selected session's maximum turn insertion
position in this call's snapshot, or zero when empty. Reuse it to exclude later
turn inserts; start a new traversal to include them. More matching turns yield
`exhausted=False` and the last returned position as `next_after_id`. Otherwise
`exhausted=True` and `next_after_id=None`, including a full final page. Empty or
missing sessions and empty ranges return empty exhausted pages. Keep the file,
session and turn boundary together; message/event boundaries are independent.

The effect charge is the sum of all effects in the selected turns. The byte
charge is the sum of compact strict UTF-8 JSON bytes for each complete row,
including `id`, original request, response, every effect and the derived status.
It uses the same `ensure_ascii=False`, `allow_nan=False`, `separators=(",", ":")`
convention and iterative accounting as the other page reads, excluding outer
page/list framing. Exact-fit budgets succeed. Zero effects permits turns with
no effects; zero bytes permits only an empty page. The selection is the next
`limit` turns, or fewer at the end. The first budget overflow raises the fixed
`ValueError('recovery page exceeds max_effects')` or
`ValueError('recovery page exceeds max_bytes')`. Request fewer turns or increase
the named budget. No prefix, truncated turn or nonadvancing empty success is
returned when the first turn is too large. Effect count is checked before
decoding an excess effect; bytes are checked after constructing each complete
record. Processing stops on overflow without decoding later turn payloads.
Continuation uses insertion positions only, so corrupt unselected turns and
other sessions do not prevent an earlier selected page from succeeding.

Each page captures its boundary, turn records, responses and all their effects
from one SQLite snapshot. A concurrent atomic publication cannot split its
response and effect observations within that page. Owned cursors and the read
savepoint close on success, count/byte overflow, decoding failure or SQL failure;
SQLite exceptions retain their category and decoding errors remain private.
A caller-owned transaction/savepoint supplies its own snapshot and keeps its
lifetime and local changes. These reads reserve no writer and change no journal
mode. Without a caller transaction, later pages see newer commits: existing turns
can acquire effects, observations and responses between pages. The captured
upper boundary fences new turn membership only; it does not freeze statuses,
protect against external rewrites, or authorize execution. This is bounded
inspection, not an execution-admission shortcut or a cross-page recovery snapshot.

Returned records/effect counts/bytes are bounded, but a single selected stored
field and its JSON decoding can still require proportional memory before budget
rejection. Inspection performs no provider request, tool dispatch, reconciliation,
settlement or publication and makes no claim about remote outcomes. `recover`,
`message_page` and `event_page` retain their existing contracts.

## Export original session evidence

`export_transcript(session_id, path, *, limits, include_hashes=False)` explicitly
exports one existing session through the versioned [transcript API](transcript.md).
It returns the evidence record count only after atomic destination replacement.
An unknown session raises `KeyError`; an existing empty session exports a
header-only archive. The parent directory must already exist.

This executable offline example creates saved state, reopens it read-only, and
exports/imports original evidence without executing a tool:

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from plaino.store import TurnStore
from plaino.transcript import Limits, import_jsonl

limits = Limits(max_records=100, max_bytes=100_000, max_record_bytes=10_000)
with TemporaryDirectory() as directory:
    database = Path(directory) / "conversation.sqlite"
    archive = Path(directory) / "originals.jsonl"
    with TurnStore(database) as store:
        store.create_session("chat")
        store.append_user_message("chat", "Q")
        store.begin_turn("chat", "turn-1", {"input": "Q"})
        store.record_attempt("turn-1", "effect-1", {
            "call_id": "call-1", "name": "lookup", "arguments": {},
        })
    with TurnStore(database, read_only=True) as store:
        assert store.export_transcript(
            "chat", archive, limits=limits, include_hashes=True,
        ) == 3
        evidence = import_jsonl(archive, limits=limits)
        assert evidence[0].content == {
            "message_id": 1, "session_id": "chat", "content": "Q",
        }
        assert evidence[-1].state == "attempt"
        assert evidence[-1].content["effect_id"] == "effect-1"
        assert store.recover("chat")[0]["status"] == "needs_reconciliation"
```

The fixed grouping is all canonical messages in `message_id` order, then all
original events in `event_id` order. There is no inferred total chronology
between these tables. Message records use identity `message:<message_id>`, kind
`message`, their original role, source ID as `order`, and state `recorded`.
Their content contains `message_id`, `session_id` and the exact original content
string. Assistant provider receipts remain strings, without expansion into
replacement messages. Event records use identity `event:<event_id>`, kind
`event`, role `store` (the recording source), source ID as `order`, and their
original kind as `state`. Content contains `event_id`, `session_id`, nullable
`turn_id`/`effect_id`, and the complete decoded payload object as `data`.
These identities are stable within the source database, not globally unique
across unrelated databases. JSON whitespace/key ordering in event payloads is
not retained; JSON values and strings, including Unicode and CR/LF, are retained.

Both groups come from one SQLite read snapshot. Export closes its owned cursor
and snapshot on exhaustion, early iterator finalization or failure, before
destination replacement. It uses an existing caller transaction without ending
it; that caller's snapshot can include its own local changes. Otherwise export
reads committed state, and concurrent publications cannot split their message
and event records across snapshots. This read can delay writers in rollback
journal mode; export does not change the journal mode or reserve a writer.

Records are traversed incrementally under the required transcript record,
total-byte and line-byte budgets. Overflow never truncates a session. At most
one source row is decoded at a time (plus the exporter's bounded identity set);
a single stored row and its JSON decoding can still require proportional memory.
Selected text and event JSON pass the same strict stored-evidence admission as
the other read APIs. Malformed evidence, budget overflow, staging/write/flush,
iterator-cleanup or replacement failures propagate without a success count,
preserve prior destination bytes, and remove staging files. A destination naming
the source database, including a same-file alias, is rejected before replacement.
Callers must coordinate concurrent filesystem path changes and archive writers.

Export does not reconcile unknown attempts, fabricate observations, publish
responses, include derived recovery statuses/current instructions, or send model
or tool work. An unresolved effect remains an original `attempt` event with no
invented observation. Import returns inert evidence; it does not install active
state or grant authority. An archive is not a database backup or an external
outcome check. Original evidence may contain sensitive values: select and protect
the archive deliberately; lossless export does not redact it.
