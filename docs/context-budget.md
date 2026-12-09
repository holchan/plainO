# Context budget planning

`plaino.context_budget.plan_context` creates a pure bounded context from existing
`Passage` values. It does not read source records, resolve revisions, call a
provider, or mutate its inputs.

```python
from plaino.context_budget import OptionalEvidence, plan_context

plan = plan_context(
    "chat",
    instructions=(current_instruction,),
    selected=(
        OptionalEvidence(recent_quote, priority=10),
        OptionalEvidence(older_quote, priority=2),
    ),
    max_items=8,
    max_bytes=12_000,
)
```

Instructions are governing inputs. `assemble` validates their scope and every
instruction must fit the item and strict UTF-8 text-byte limits; otherwise
planning raises `ValueError`. Instructions are never truncated or silently
dropped. Optional evidence is considered by descending `priority`, with input
order breaking ties. Accepted evidence is emitted in the original caller order,
so priority affects admission without rewriting provenance order.

`plan.items` contains immutable `ContextItem` values. Each selected passage keeps
its original source identity, role, character offsets and exact text.
`plan.omitted` contains `OmittedEvidence` values with the original
`OptionalEvidence` and one reason: `"item_limit"`, `"byte_limit"`, or
`"token_limit"`. A rejected passage is never partially included. A selected
iterator is consumed at most `max_items + 1` values; an additional value raises
an explicit scan-bound error, so an unbounded generator cannot be exhausted.

`plan.text_bytes` counts every instruction and accepted evidence passage in the
plan, encoded as strict UTF-8. It is a payload-byte measurement, never an
inferred token count. To use a real tokenizer, pass both `max_tokens` and a
`tokenizer(text) -> nonnegative int` callback. The callback receives the
concatenated exact candidate text, allowing provider-specific tokenization
without pretending byte estimates are measured tokens. `plan.token_count` is
`None` unless a callback was supplied. A token limit without a callback is
rejected. Provider framing, metadata, and special-token policy remain outside
this pure API.

The caller decides which evidence is eligible and which instruction snapshot is
current. The planner is not an automatic memory policy. Its `plan.items` can be
passed to `plaino.context.assemble` or adapted by a provider-specific boundary
that accounts for framing limits.

## Verification

Run the focused checks from the repository root with the project source visible:

```text
PYTHONPATH=src C:\wt\.venvs\7a0ca34df061fe6b889a\Scripts\python.exe -m pytest tests/test_context_budget.py -q
```

The tests cover independent expected passages, stable priorities and caller
ordering, generator bounds, strict Unicode bytes, provenance offsets, required
instruction failures, and optional measured tokens.
