# Derived context cache

`plaino.context_cache` provides an optional in-memory cache for the immutable
`ContextItem` tuples returned by [context assembly](context.md) or a prepared
conversation's `plan.items`. Each caller
creates and owns its `ContextCache`. Original records, current instructions and
the authoritative source revision registry remain outside the cache. Nothing
reads files, extracts memory, calls a model or assembles context implicitly.

## Use

```python
from plaino.context import Record, Source, assemble, select
from plaino.context_cache import ContextCache, ContextKey, PassageRevision

cache = ContextCache(max_entries=32, max_bytes=64_000)
original = Record(Source("archive", "notes", "saved-3", "document"), "Keep café.")
chosen = select(original, start=0, end=len(original.text))
key = ContextKey.from_passages(
    "chat", instruction_revision="accepted-2", selected=[chosen],
)
context = cache.get(key)
if context is None:
    context = assemble("chat", selected=[chosen], max_items=1, max_bytes=64)
    retained = cache.put(key, context)
    # False means the context is usable but was not retained due to capacity.

assert [(item.kind, item.passage.text) for item in context] == [("evidence", "Keep café.")]

# A lookup can use current caller-supplied revisions without loading source text.
changed = ContextKey(
    "chat", "accepted-2",
    selected=[PassageRevision(Source("archive", "notes", "saved-4", "document"), 0, 10)],
)
assert cache.get(changed) is None
assert cache.invalidate(key) is True
```

For reuse across calls, keep the cache in the caller that owns that scope's
lifetime. A new instance starts empty. No installation beyond the standalone
package is required; import this API by its module path.

## Keys and currentness

`PassageRevision(source, start, end)` contains an existing `Source` (scope, key,
revision and origin role) and a half-open Python character range. The source
revision must identify the original text exactly. Offsets are character indices,
including combining characters, rather than UTF-8 byte or grapheme indices.
`PassageRevision.from_passage(passage)` copies this identity without retaining
the passage text or its original record.

`ContextKey(scope, instruction_revision, instructions=(), selected=(),
messages=())` describes ordinary assembly inputs. Its groups contain
`PassageRevision` values. `ContextKey.from_passages(...)` accepts the equivalent
groups of `Passage` values. Group containers/iterables are detached into tuples;
keys and their contained revision values are immutable and hashable. Order,
duplicates, group membership, scope, every source identity field and both range
endpoints participate in equality. Strings are opaque: there is no Unicode
normalization, path resolution or revision ordering. Keys compare and hash the
literal Unicode values of labels, bound scopes and required text, even when a
host supplies a `str` subclass with case-insensitive equality. The same spelling
as a plain `str` hits the same entry. Instructions and messages
must have the key's scope; deliberately selected evidence may cross scopes.

`ContextKey.from_passages` consumes instructions, selected evidence and messages
in order. It acquires each group's iterator once and calls its optional
synchronous `close()` once before opening the next group. This also applies
when iteration, passage conversion or scope validation fails. Rejection stops
reading immediately and leaves later groups untouched. The factory never closes
a separate iterable container. The direct `ContextKey` constructor still copies
revision groups to tuples without explicitly closing their iterators.

Cleanup failure prevents the factory from returning a key. If conversion or
iteration already failed, the original exception propagates with the cleanup
error as its cause. As with `put`, deferred cleanup definitions and results
raise `TypeError` without running their bodies.

Key labels must contain Unicode scalar values. `ContextKey` validates `scope`
and `instruction_revision` before opening any supplied group iterator.
`PassageRevision` validates every source label (scope, key, revision and role)
before returning a reusable reference. Both factory methods apply the same
admission rules. Surrogate code points raise a payload-free `ValueError`,
including adjacent Python surrogate code units. Supplementary characters,
combining characters and literal backslash-u text remain exact; no normalization
or escape decoding occurs. These rules belong to cache admission and do not
change the original context value constructors.

`instruction_revision` is a required nonempty caller-owned revision for the
governing instruction snapshot, including an explicitly empty instruction set.
Use a new revision when the accepted governing state changes. Individual
instruction passage revisions also participate in the key.

A hit proves only that this cache has a value for that exact key. Supplying an
old key still returns old context after external edits or instruction corrections.
The cache cannot authenticate text, verify acceptance, detect reused revision
labels or determine currentness. Before consuming context, obtain current
revisions from the external authority or explicitly invalidate old entries. Keep
original records separately; cache eviction and invalidation only remove derived
values. Recheck material authority at a consequential boundary.

## Reopen a selected quote in a governed session

Use `ContextKey.from_conversation(binding, *, authority, selected=(),
required_effects=(), recent=(), current_input)` for a prepared conversation.
The project and numeric revision must match the supplied `Authority`, even
when there are no active rules. Instructions come from `authority.instructions`
in their original project scope. Effects must come from that project or session.
History must be session-local user or assistant passages, followed by a
session-local user input. The key stores these exact bodies, not just labels:
editing `explain path` to `explain PATH` misses even with unchanged offsets.

For example, two pending verifications can both report `unknown` at revision
`r1`. If the host selects `verify:CI`, an entry for `verify:ci` misses. Prepare
again with the selected fact in `required_effects` and cache that plan's items
under its own key. Inserting the other occurrence raises `ValueError` without
changing either entry, its byte charge or eviction order. Invalidating one key
leaves the other intact. The caller must check which operation is relevant and
whether its status is still current. A hit neither settles an unknown attempt
nor authorizes a retry.

Only `selected` takes an ordered tuple of **pins**, not bodies. Use the
`selected` occurrences actually admitted by the planner, not omitted candidates
or required effects. The source owner must ensure each pin identifies immutable
text; a pin alone cannot detect a changed original under the same revision.
Preserve order and duplicates. The other inputs are passages. Bound keys never
match ordinary keys, even when the project and session have the same name.

This host has an existing `rules.sqlite` for `project` and no prior messages
or required effects. It retains a preview, then reloads the rules before using
the pin. The selected text remains evidence, even if it quotes an old rule.

```python
from plaino.context import Passage, Record, Source, select
from plaino.context_budget import OptionalEvidence
from plaino.context_cache import ContextCache, ContextKey, PassageRevision
from plaino.conversation_context import ConversationBinding, prepare_conversation_context
from plaino.governing_state import GoverningStore

cache = ContextCache(max_entries=4, max_bytes=32_000)
prompt = Passage(Source("chat", "current-input", "current", "user"), 0, 4, "test")

def inputs():
    authority = GoverningStore("rules.sqlite", read_only=True).load("project")
    binding = ConversationBinding("project", "chat", authority.revision)
    return dict(binding=binding, authority=authority, current_input=prompt)

def prepare(snapshot, quote):
    return prepare_conversation_context(
        **snapshot, selected=(OptionalEvidence(quote),), model="demo",
        max_items=16, max_bytes=4096, max_request_bytes=8192,
    )

def remember(original):
    snapshot = inputs()
    preview = prepare(snapshot, select(original, start=5, end=20))
    pins = tuple(PassageRevision.from_passage(item.passage)
                 for item, origin in zip(preview.plan.items, preview.origins, strict=True)
                 if origin == "selected")
    if pins and cache.put(ContextKey.from_conversation(**snapshot, selected=pins), preview.plan.items):
        return pins
    return ()

pins = remember(Record(Source("archive", "notes", "saved", "assistant"), "Old: Use Python 3.13."))
fresh = inputs()
key = ContextKey.from_conversation(**fresh, selected=pins)
items = cache.get(key)
if pins and items is not None:
    recovered = items[len(key.instructions)].passage
    prepared = prepare(fresh, recovered)
```

For a continuing chat, include the current published `recent` passages and any
`required_effects` in both snapshots. A miss requires explicit source selection
or proceeding without the optional quote. A hit does not authorize submission:
an old binding and an old snapshot can still match each other. Check authority
again before sending, and pass the freshly prepared context and matching
authority to the existing durable runner only on deliberate submission.
Neither the key nor the cache opens a store, writes a journal or sends a turn.

## Operations and limits

- `get(key)` returns an immutable context tuple and marks it most recently used.
  A miss returns `None`; an empty tuple is a hit.
- `put(key, context)` copies the iterable to a tuple and validates its count,
  kinds, source identities and ranges against the key. For bound keys it also
  checks every non-pin body. A mismatch raises
  `ValueError`; unsupported types raise `TypeError`. It consumes at most the
  expected item count plus one, then rejects excess. Body text containing
  surrogate code points raises the fixed `ValueError` message
  `context body must contain only Unicode scalar values`, without retaining or
  displaying a payload-bearing `UnicodeEncodeError` chain. This also applies to
  directly supplied `ContextItem` values and when retention is disabled. Invalid
  input raises rather than returning the capacity-only result `False`. Iterator
  failures propagate; all validation and accounting finish before any cache
  mutation. After successful iterator acquisition, its optional synchronous
  `close()` runs exactly once before mutation, return or rejection, including
  capacity rejection. The input container is not closed separately; invalid keys
  and failed `iter(context)` calls do not close an unacquired input. Iterators
  without `close` remain supported. A cleanup failure prevents retention. If
  admission or iteration already failed, that same exception propagates with
  the cleanup failure as its cause. Deferred cleanup definitions and results
  (coroutines, generators, async generators or awaitables) are rejected with
  `TypeError`; their deferred bodies are never driven. Only fresh native
  coroutine/generator results are disposed synchronously; suspended work and
  other deferred results remain caller-owned. A failed replacement preserves
  its previous value, byte charge and LRU position.
  The cache cannot verify the text against an external original or validate the
  caller's instruction revision.
- Successful insertion or replacement returns `True`, marks the entry most
  recently used and evicts least recently used entries until both bounds hold.
  Replacement releases the previous byte charge. No clock or randomness affects
  eviction. Misses, rejected insertions and failed insertions do not refresh use.
- `max_entries` and `max_bytes` are required nonnegative integers, exposed as
  read-only properties. Either limit being zero disables retention. An entry
  larger than `max_bytes` returns `False` without evicting or replacing anything.
  The caller can still use its assembled value.
- `len(cache)` reports retained entries; `size_bytes` reports accounted payload
  bytes. `invalidate(key)` removes that exact entry and returns whether it existed.
  `clear()` removes all entries. Both release their byte charges.

Byte accounting includes selected text and metadata. Each entry is charged for
the strict UTF-8 encoding of compact JSON with `ensure_ascii=False` and separators
`(',', ':')`, in this structure (all items in assembly order):

```text
[scope, instruction_revision,
 [[kind, source.scope, source.key, source.revision, source.role, start, end, text], ...]]
```

For a bound key the charge is `[session_scope, str(authority_revision),
project_scope, authority_revision, selected_count, non_pin_bodies, items]`.
`items` has the same layout as above. `non_pin_bodies` charges the additional
key text in instruction, required effect, recent and current input order. The
selected count splits evidence into quotes and effects; the last message is
always the current input.

JSON escaping and punctuation count. Invalid Unicode is rejected at key or body
admission before encoding. Accounting encodes strings in chunks of at most 256
Python characters, counting string quotes once and preserving the exact JSON
charge above. Live encoding/escaping scratch stays below 64 KiB independently of
body, scope, instruction revision or retained source-label length. This applies
to complete admitted entries and capacity rejections; every retained occurrence
still counts, including repeated passages and metadata.

The charge is a deterministic payload budget, not a measurement or bound of total
Python heap usage. Caller-owned strings, key construction, validation costs,
integer formatting and per-item/container bookkeeping remain outside the scratch
bound and byte charge. Validation and accounting scan the complete input before
capacity rejection or mutation, including when either capacity limit is zero;
their running time grows with input size. Entry count additionally bounds fixed
entry overhead. Key construction consumes caller iterables; callers must bound
those iterables and metadata themselves.

Assembly's `max_items` and text-only `max_bytes` are separate from cache capacity.
This cache stores complete validated assembly values and never truncates them.
If consumption budgets change, the caller must recheck them before reuse; the
cache does not claim that a hit fits a new provider or assembly budget.

The cache has no persistence, TTL, background work, source-wide invalidation or
cross-process sharing. Callers synchronize access when sharing an instance
between threads. Scope-wide invalidation can use a scope-owned instance's
`clear()` or caller-maintained exact keys. There is no runtime dependency and no
automatic use by `assemble` or any other API.

## Verification

From the checkout root with the project's test dependencies available:

```powershell
python -m pytest tests/test_context_cache.py tests/test_context.py tests/test_context_request.py -q -o pythonpath=src
```

`test_installed_governed_cache_reuse_across_cli_and_host` runs installed CLI,
Python host and CLI again against the same SQLite journal. It checks captured
loopback requests and retained provenance after a project correction. Replies
are scripted, not evidence of live model behavior.
`test_reopened_chat_keeps_the_exact_required_effect_with_a_warm_cache` compares
fresh and cached preparations, then checks the submitted verification, published
history and both unresolved operations after reopening the chat.

The tests use real `Source`, `Record`, `Passage`, `select` and `assemble` values.
They cover stale and mismatched revisions, instruction corrections, independent
scopes, changed/deleted caller-owned files, mutable containers, Unicode ranges
and bytes, early key admission, payload-free invalid-body diagnostics, acquired
file-reader release during key conversion and insertion, ordered group cleanup,
cleanup failures and deferred cleanup rejection, failed
insertions, explicit invalidation and deterministic eviction. They also exercise
cache-to-request composition and the documented example from an installed wheel
in an isolated temporary target. Fresh interpreter processes measure accounting
allocations with `tracemalloc` after fixture construction, covering large retained
and rejected supplementary-character bodies, large labels and control escaping.
Literal JSON fixtures independently check exact charges and capacity boundaries.
