# Context budget planning

`plaino.context_budget.plan_context` creates a pure bounded context from existing
`Passage` values. It does not read source records, resolve revisions, call a
provider, or mutate its inputs.

```python
from plaino.context import Record, Source, select
from plaino.context_budget import OptionalEvidence, plan_context

policy = Record(Source("chat", "policy", "r2", "user"), "Use offline storage.")
archive = Record(Source("archive", "notes", "r1", "assistant"), "Consider cloud storage.")
current_instruction = select(policy, start=0, end=20)
older_quote = select(archive, start=0, end=23)

plan = plan_context(
    "chat",
    instructions=(current_instruction,),
    selected=(OptionalEvidence(older_quote, priority=2),),
    max_items=8,
    max_bytes=12_000,
)
assert [item.kind for item in plan.items] == ["instruction", "evidence"]
assert plan.items[1].passage.source.scope == "archive"
assert plan.text_bytes == 43
assert plan.token_count is None
```

Instructions are governing inputs. `assemble` validates their scope and every
instruction must fit the item and strict UTF-8 text-byte limits; otherwise
planning raises `ValueError`. Instructions are never truncated or silently
dropped. Optional evidence is considered by descending `priority`, with input
order breaking ties. Priorities must be integers (excluding booleans); negative
priorities are supported. Accepted evidence is emitted in the original caller
order, so priority affects admission without rewriting provenance order. This is
a greedy whole-passage policy, not a search for the largest possible context:
rejected candidates are not reconsidered or split, and a smaller later candidate
can still fit.

`plan.items` contains immutable `ContextItem` values. Each selected passage keeps
its original source identity, role, character offsets and exact text.
`plan.omitted` contains `OmittedEvidence` values with the original
`OptionalEvidence` and one reason: `"item_limit"`, `"byte_limit"`, or
`"token_limit"`, in original caller order. The first failed check supplies the
reason: item count, then bytes, then tokens. A rejected passage is never partially
included. Repeated passages retain their separate positions and are counted each
time; empty text still uses one item. No role, revision or evidence contents can
promote an optional passage into an instruction.

Both `max_items` and `max_bytes` are mandatory nonnegative integers, excluding
booleans. `max_items` bounds the output and separately bounds the optional
candidate pool, including candidates that would be omitted. Each input iterator
is consumed at most `max_items + 1` values. An excess required item or optional
candidate raises `ValueError`, with no partial plan returned. A scan-bound failure
does not produce an omission list for unread evidence. For larger pools, first
select a bounded candidate set or increase `max_items`; this also increases the
output item limit. Required inputs are validated before optional iteration starts.

`plan.text_bytes` counts every instruction and accepted evidence passage in the
plan, encoded as strict UTF-8. It is a payload-byte measurement, never an
inferred token count. Encoding errors propagate as `UnicodeEncodeError`; text is
never normalized or encoded with replacement. Offsets remain half-open Python
character indices, including combining characters and supplementary code points.

For token accounting, supply a deterministic, side-effect-free
`tokenizer(text) -> nonnegative int` callback. It receives the concatenated exact
text with no inserted separators, in the same order as the returned items.
Counts are not summed per passage: adjacent text can change tokenization. Add
`max_tokens` to enforce a nonnegative token limit, or omit it to measure only.
`plan.token_count` is `None` without a callback, including for an empty plan.
A token limit without a callback, an invalid count (including a boolean), or a
required instruction token overflow raises `ValueError`. Callback exceptions
propagate; there is no byte-based token fallback. The caller is responsible for
using the appropriate actual tokenizer. These counts do not establish billed
usage. Provider framing, metadata, and special-token policy remain outside this
pure API.

The caller decides which evidence is eligible and which instruction snapshot is
current. The planner is not an automatic memory policy. `plan.items` is already
assembled context and can be consumed by an adapter that accounts for framing
limits. To assemble again, explicitly pass each item's `passage` in the matching
`instructions` or `selected` iterable; `assemble` accepts passages, not
`ContextItem` objects. `plan.context`, `plan.bytes_used`, and `plan.tokens_used`
are read-only aliases for `items`, `text_bytes`, and `token_count`.

The planner has no persistent state or I/O of its own. Limits do not bound the
caller's existing passage allocations, metadata, iterator execution time, or
tokenizer execution time and memory. Strict encoding temporarily allocates the
encoded passage. Token admission can tokenize the growing context once per
candidate; without a token limit it only measures required and final text when a
callback is supplied. Byte-only planning does not construct combined candidate
text. This API neither resolves source revisions nor authenticates provenance;
manually supplied passages must describe their originals truthfully.

## Verification

Run the focused checks from the repository root with the project source visible:

```powershell
$env:PYTHONPATH = "src"
python -m pytest tests/test_context_budget.py tests/test_context.py tests/test_context_selection.py -q
```

Use the configured Python environment with pytest installed. A successful check
exits zero. The tests cover independent expected passages, stable priorities and
caller ordering, both generator bounds, duplicates, strict Unicode bytes,
provenance offsets, required instruction failures, and optional token accounting
with injected deterministic callbacks. They do not establish conformance to a
provider tokenizer or provider request limits.
