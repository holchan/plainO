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
max_bytes=...)` returns an immutable tuple of `ContextItem(kind, passage)` values:

1. Current instructions, in supplied order, marked `instruction`.
2. Deliberately selected passages, in supplied order, marked `evidence`.
3. Local messages, in supplied order, marked `message`.

Instructions and messages must belong to the requested scope; a mismatch fails.
Only `selected` permits deliberate evidence from another scope. Repeated passages
are retained and counted each time. Calling again starts from the supplied inputs;
there is no global conversation, inherited batch or implicit archive selection.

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
provider framing and tokens are excluded. Invalid Unicode raises
`UnicodeEncodeError`. An excess raises `ValueError` naming the limit, before any
result is returned. Every supplied passage is required: there is no silent
truncation or optional-history dropping. Select fewer/smaller passages or deliberately
increase the limit. Empty text still counts as an item.

Assembly visits at most `max_items + 1` input items before rejecting excess count,
and holds only the bounded result and selected-text references. Encoding one
passage can temporarily allocate up to four times its character count. Bounds
apply to assembly's output, not the caller's original archive, preconstructed
passages, metadata sizes or time spent inside a caller-supplied iterator. No archive
scan or persistent cache occurs.

Run [the focused example](../examples/context.py) after the local installation in
the [README](../README.md). It leaves a rejected cloud-database brainstorm among
the originals, uses a current offline instruction, selects only an old UTF-8 label
passage, and assembles an independent arithmetic question separately.

## plainA boundary

The operations are ordinary Python functions ready for composition around a
public provider boundary. There is no copied runtime, private store or sibling
checkout import. This foundation currently has no runtime dependency on plainA.
No installed plainA revision or compatible provider pair has been qualified.

When the actual plainA artifact and consumed public operations are available,
declare the supported dependency, install the intended local wheel with
`--no-index --no-deps`, record its version/hash and source revision, and run real
consumer/provider contract checks against the exact pair. Do not install a package
named `plaina` from an index as a substitute. A version constraint alone does not
identify the intended artifact. Graph execution, persisted context, progression,
model protocols and presentation remain separate implementation work.
