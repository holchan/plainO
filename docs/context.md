# Scoped context

This package implements pure selection and assembly operations. It does not run a
conversation, extract decisions, store memory, read files or call a model.

`Source(scope, key, revision, role)` identifies caller-supplied original evidence.
Keys and revisions are opaque strings, not paths to resolve. Roles are preserved
verbatim; `document`, `user` or an adapter-specific role can all describe origins.
`Record(source, text)` holds the original text. These values are immutable.

`select(record, start=..., end=...)` copies exactly one passage. Offsets are
zero-based, half-open Python Unicode character indices, not UTF-8 byte offsets,
grapheme indices or tokens. Both bounds are required. Invalid bounds raise
`ValueError`; nothing is clamped or normalized. Empty passages are permitted.
The resulting `Passage` retains source identity, origin role and offsets, with only
the selected text. It does not retain the rest of the record. Selecting an old
revision uses that old text even when a newer record is also available.

`assemble(scope, instructions=(), selected=(), messages=(), max_items=...,
max_bytes=..., cancellation=None)` returns an immutable tuple of
`ContextItem(kind, passage)` values. All arguments after `scope` are keyword-only:

1. Current instructions, in supplied order, marked `instruction`.
2. Deliberately selected passages, in supplied order, marked `evidence`.
3. Local messages, in supplied order, marked `message`.

Instructions and messages must belong to the requested scope; a mismatch fails.
Only `selected` permits deliberate evidence from another scope. Repeated passages
are retained and counted each time. Calling again starts from the supplied inputs;
there is no global conversation, inherited batch or implicit archive selection.

Assembly acquires each group with `iter` only when that group is reached, after
validating the top-level scope and limits. It owns that exact acquired iterator
for the call and invokes its optional synchronous `close()` once on exhaustion or
rejection, before opening the next group or returning context. It does not close
the iterable wrapper separately or acquire later groups after a failure. Retain
original records separately; a fresh explicit call needs fresh readers when the
previous ones have been consumed or closed.

To stop local assembly cooperatively, pass a caller-owned
`plaino.cancellation.CancellationToken` as `cancellation`. Only that type or `None`
is accepted; invalid values fail before any group is acquired. An already requested
token raises `CancellationRequested` before iteration, retaining its literal
`reason` and `turn_id`. Omitting the argument, passing `None`, and passing an active
token produce identical context and enforce identical item and UTF-8 byte limits.
`Source`, `Record`, `Passage` and `select` do not require a token.

Assembly checkpoints before and immediately after each group acquisition, before
and after each pull (including exhaustion), between source-label validation and
body accounting chunks of at most 4096 characters, after cleanup, and before
returning. A request observed at a checkpoint stops further consumption and local
validation, closes only the exact acquired reader once, and raises without returning
a partial or completed tuple. A request from `iter`, `next` or `close` is observed
at the next checkpoint; execution inside caller code cannot be interrupted.
Cancellation remains primary if cleanup also fails, with cleanup retained as its
`__cause__`, including when cleanup itself requests cancellation and then fails.
Assembly never marks the token stopped, closes it, settles an effect, or mutates
originals or earlier contexts. The host owns stop and outcome observations; these
checkpoints provide no external cancellation or atomic admission guarantee.

Iteration and admission errors remain the primary exception, with their identity
preserved. If cleanup also fails, its exception is retained as the explicit
`__cause__`. A cleanup-only failure propagates instead of returning a successful
tuple; cleanup is never retried. A cleanup return that is awaitable, a generator
or an async generator raises `TypeError` (`context iterator cleanup must be
synchronous`). Assembly does not await or advance deferred work. It synchronously
disposes only fresh native coroutine and generator returns without running their
bodies. Other deferred returns, including suspended work and async generators,
remain caller-owned; cleanup implementations must retain them for explicit
disposal. Cleanup exceptions can contain caller-supplied diagnostics.

Assembly admits only Unicode scalar text in its `scope` and every retained source's
`scope`, `key`, `revision` and `role`. It checks the assembly scope before opening
any group iterator, even for empty context. It checks source fields as each passage
is consumed, including empty passages in all three groups, before comparing scopes
or encoding body text. Lone high/low surrogates and adjacent Python surrogate code
units raise `ValueError` naming only the field category, without source labels or
payload-bearing displayed exception chains. Rejection stops consumption without
returning a partial tuple. Valid supplementary characters, combining sequences and
literal backslash-u names are preserved exactly, without normalization or repair.

This admission belongs to `assemble`, not the original-value constructors or
`select`. Callers may retain original records and source labels containing
surrogates; selection still copies the exact requested range. Assembly checks no
unselected text, so a valid passage remains usable when its original record contains
surrogate text elsewhere. Originals and previously returned contexts are unchanged.

The caller owns the current instruction snapshot. To apply a correction, pass the
new current passages on the next call; keep the former records separately as
evidence. Assembly does not infer acceptance, resolve conflicting instructions,
choose the highest revision, or turn a brainstorm into authority. Manually authored
`Passage` values must describe the source truthfully; these pure operations do not
authenticate an external archive or decide whether a supplied instruction is current.

`kind` and the source's origin `role` serve different purposes. Selecting an old
assistant statement marks it as evidence while retaining its assistant origin.
No provider role mapping or text quoting format is universal. A future adapter
must explicitly map these items, keep evidence distinct from instructions, validate
supported roles and tool-call/result relationships, and account for its own framing
and token limits. This package does not validate tool exchanges or produce a
provider-ready request.

Both limits are mandatory nonnegative integers. `max_items` bounds the number of
items; `max_bytes` bounds the sum of selected text encoded as strict UTF-8. Metadata,
provider framing and tokens are excluded; metadata admission does not charge bytes
against this text-only budget. A body whose character count already exceeds the
remaining byte allowance is rejected without scanning its Unicode. Otherwise the
entire body receives strict UTF-8 validation: invalid Unicode raises
`UnicodeEncodeError` even after a valid prefix exceeds the byte allowance. The
error retains the full selected body and absolute, half-open character offsets
within that body, including adjacent surrogate code units without repair.
An excess raises `ValueError` naming the limit, before any result is returned.
Every supplied passage is required: there is no silent
truncation or optional-history dropping. Select fewer/smaller passages or deliberately
increase the limit. Empty text still counts as an item.

Assembly visits at most `max_items + 1` input items before rejecting excess count,
and holds only the bounded result and selected-text references. Strict UTF-8 body
accounting uses at most 64 KiB of live scratch independently of passage length;
it never encodes a whole large passage at once. This bounds accounting scratch,
not caller-owned text or metadata, result bookkeeping, execution inside a
caller-supplied iterator, or total process memory. No archive scan or persistent
cache occurs.

Run [the focused example](../examples/context.py) after the local installation in
the [README](../README.md). It leaves a rejected cloud-database brainstorm among
the originals, uses a current offline instruction, selects only an old UTF-8 label
passage, and assembles an independent arithmetic question separately.

## Integration limits

These operations are ordinary Python functions with no runtime dependencies.
They return context values to the caller; persisted context, Responses API model
turns, tool dispatch, transactional recovery and chat presentation are not
implemented.
