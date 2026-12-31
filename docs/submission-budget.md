# Fit historical quotes before a durable send

`plaino.submission_budget.fit_conversation_context` is an opt-in, read-only host
operation for ordinary **tool-free** prepared chat. It returns the actual
`PreparedConversationContext`, exact local character charges and per-occurrence
omissions. It does not send, read a journal, select history, consult authority
storage, call tools or providers, retry, or modify a submitted snapshot. Ordinary
chat and both runners retain their existing admission and recovery rules.

## Host call

Supply the current `Authority`, explicit `ConversationBinding`, model, current
user `Passage`, required effect facts and caller-selected recent passages, just as
for `prepare_conversation_context`. Give optional evidence as a bounded tuple of
`OptionalEvidence`; `max_candidates` defaults to `max_items`. For example, inside
a serialized host that has already reopened its store and loaded current rules:

```python
from plaino.submission_budget import DirectSubmissionBudget, fit_conversation_context

budget = DirectSubmissionBudget(max_context_chars=6000)
fit = fit_conversation_context(
    binding, authority=authority, model="fixture-model", current_input=current_input,
    recent=recent, required_effects=required_effects, selected=tuple(quotes),
    max_candidates=32, max_items=64, max_bytes=4096, max_request_bytes=4096,
    budget=budget,
)
print(fit.charges)
for omission in fit.omitted:
    print(omission.index, omission.evidence.passage.source, omission.reason)

# Only after the host deliberately approves this exact prepared value:
result = runner.run(
    binding.session_scope, current_input.text, model="fixture-model",
    prepared_context=fit.prepared, authority=authority,
    max_context_chars=budget.max_context_chars,
)
```

For `DurableStreamingTurnRunner`, choose `StreamingSubmissionBudget` with the
same `max_request_chars`, `max_stored_chars`, `StreamingTurnLimits` and
`include_usage_details` as the runner. Those are constructor arguments, not
`run` arguments. The default allowances match each runner. Do not supply tools
or separate instructions: current rules come from the bound authority.

## Selection and accounting

Required inputs are prepared first and never shortened or displaced. Each actual
candidate uses `prepare_conversation_context`, including its item, UTF-8 passage,
UTF-8 request and optional token bounds. Optional choices rank by descending
priority, ties by first caller occurrence. A rejected choice does not block later
smaller quotes. Accepted occurrences and omission diagnostics retain caller order;
duplicate passages have distinct zero-based indices. Equal non-null group labels
form one whole choice and require equal priorities.

For each optional quote, fitting captures only `Source.scope`, `key`, `revision`
and `role` once as built-in strings before trying any choices. A speaker such as
`Speaker.USER` (a `StrEnum` with value `"user"`) retains its literal spelling,
not a display label. Extra subclass fields such as `ui_label` are not inspected,
charged, sent or saved. Non-string, blank or invalid Unicode labels still fail.
Fitting leaves the caller's objects untouched; an omission refers to the original
choice. The prepared quote keeps its text and half-open source offsets.

`charges.submission_chars`, `request_chars` and `proposal_chars` count compact
`ensure_ascii=True`, finite JSON, not UTF-8 bytes or tokens. Direct admission checks
the submission and the entire `plaino.session.proposal/1` (including both request
copies) against `max_context_chars`. Stream admission checks the submission and
stream request against `max_request_chars`, then `plaino.streaming.proposal/1`,
including configured limits and optional usage-detail flag, against
`max_stored_chars`. These version-1 formats are intentionally coupled to runner
admission and verified against reopened SQLite records.

An omission reports the first failed allowance: preparation's `item_limit`,
`byte_limit`, `token_limit`, `request_byte_limit`, or the local
`submission_char_limit`, `request_char_limit`, `proposal_char_limit`. Local failures
also include the rejected candidate's charges. Inspect `fit.omitted`, not the
inner preparation plan, for all fit omissions. Invalid/stale bindings, malformed
inputs, safety failures and required-only overflow raise instead of returning a
partial success. Callers own currentness and must use matching runner settings;
the runner revalidates the exact snapshot before I/O.

## Reentry and limits

Published history remains canonical. Quotes are evidence, never adopted rules or
extra history messages. Reopening governed durable CLI chat reloads current rules
and sees published exchanges once; fitting does not persist the omitted quotes.
To reopen a published quote, use `read_submitted_passage` on the matching
`TurnStore.recovery_page` row with the session ID, turn ID and selected item
index. For example, `[11,15)` in `Use Python 3.13` still reads `3.13` from the
original speaker even when `Use Python 3.14` governs the next question.
After an incomplete stream, previews are not published answers. CLI reentry reports
the original unknown model/publication attempts and refuses a successor until
explicit reconciliation, without another POST. Fitting cannot discharge that fence.

Local fit does not measure HTTP POST size, provider tokens/cost, future output or
continuation room, establish remote quiescence, or authorize sending. Scripted
loopback HTTP and installed-wheel host/CLI scenarios in `tests/test_submission_budget.py`
check direct exact fit, stream allowances, publication, and interrupted reentry;
they are not live-provider instruction-following evidence.
