# Keep ordinary history after a confirmed direct failure

If an ordinary `--state ordinary.sqlite` chat retained a failed provider reply,
`--durable-stream` stops before sending a new prompt. A Python host can review
that one observation and explicitly allow a **new** turn. It does not need to
copy the conversation or repeat the failed request.

With plainO installed, run `python -B -m plaino.cli --state ordinary.sqlite
--state-status` from the directory containing the journal. Find the proposed
turn and its observed effect in session `chat`. Use their IDs in this example,
not the provider's response ID:

```python
from plaino.direct_failure import acknowledge_direct_failure, inspect_direct_failure
from plaino.store import TurnStore

state = "ordinary.sqlite"
with TurnStore(state, read_only=True) as store:
    review = inspect_direct_failure(
        store, session_id="chat", turn_id="YOUR_TURN_ID", effect_id="YOUR_EFFECT_ID",
        limit=20, max_effects=40, max_bytes=2_000_000,
    )
print(review.turn_id, review.effect_id, review.provider_id, review.provider_status)
```

Inspection reads one `TurnStore.recovery_page`. Its detached review contains
identities, the failed status, the read bounds and a fingerprint, not the prompt,
instructions or provider error text. For a later page, pass `after_id` and
`upper_id` from the preceding page's `next_after_id` and `upper_id`. Stop when
`exhausted` is true. An absent target, exceeded budget or ineligible observation
raises `ValueError`; inspection neither writes nor contacts a provider.

Only the tool-free direct request (model, text messages ending with the user,
optional instructions) and its single matching `responses.create` attempt qualify.
The observed response needs a nonblank ID, `failed` status, empty output and an
error object with a nonblank code, type or message. Unknown attempts, pending or
partial replies, answers, tool activity and published turns do not qualify.
Prepared proposals and [durable stream reconciliation](cli.md) have other owners.

After checking the identities and deciding to continue, run this separately in
the same host. Serialize session writers, including CLI use, during the check
and publication. The read and publication are not a single transaction.

```python
with TurnStore(state) as store:
    publication = acknowledge_direct_failure(
        store, review, actor="operator", decision="allow_new_turn",
    )
print(publication["status"])  # published
```

The host supplies the actor and decision; the review is not an authorization
token. Acknowledgement rereads the captured window and rejects changed facts,
including changes to private fields. `publish_turn` atomically records a
`plaino.session.turn/1` receipt with `messages: []` and `host_reconciliation`
containing `actor`, `decision`, `effect_id`, `provider_id` and `provider_status`.
The original failed observation remains unchanged. Published here means a local
disposition, not a completed model reply, automatic retry or remote guarantee.

If publication raises or its acknowledgement is lost, reopen the store read-only
and inspect `recovery_page` for this turn before doing anything else. A matching
published receipt is already settled; do not publish again. If still proposed,
review it afresh. Stop on conflicting evidence. No action clears another turn's
unresolved effects.

Only a deliberate new prompt sends work. Use the same state and session with
`--durable-stream`, your configured `--model` and `--base-url`. After
`Remember tea.` / `Remembered` and an acknowledged failure, asking `Next?`
sends just those three messages, not the failed prompt, error or host receipt.

**Token cutoffs.** Use `inspect_direct_cutoff` with the same bounds and acknowledgement. Only an identified nonstreaming `incomplete` token-limit reply without error, parent or tool work qualifies; incomplete text is never promoted. Responses evidence requires `stream: false` and `max_output_tokens` as the reason; if present, `object` must be exactly `"response"`. Optional `created_at` accepts null or finite nonnegative Unix seconds, never a boolean or string; `completed_at` must be absent or null. Supported standard envelope fields are validated, not stripped: empty tool declarations, null parent/action fields, echoed instructions, storage/background flags, sampling, text/reasoning and service/cache metadata remain original evidence, not authority. Nonempty tools, conflicting or malformed fields require other recovery. For normalized `MAX_TOKENS`, pass `native_attempts={(session_id, turn_id, effect_id): adapter}` to both steps, restoring the exact `GenerateContentProvider` or `CohereChatProvider` capabilities from independent dispatch records, not the reply. Revalidation snapshots the complete native evidence under that adapter's byte, depth and occurrence limits, with no client I/O; page bounds remain separate. Known counts must be consistent within each report; absent/null counts are not estimates, and native thought tokens need not fit candidate tokens. Native timestamps require calendar-valid `YYYY-MM-DDTHH:MM:SS`, optional one-to-nine fractional digits and `Z` or an offset with hours 00 through 23 and minutes 00 through 59; only supported safety ratings qualify. Text metadata supports structured token/byte/log-probability alternatives and exact citation shapes: `file_citation` requires nonblank `file_id`/`filename` and a nonnegative integer `index`; `file_path` requires `file_id`/`index`; `container_file_citation` requires nonblank `container_id`/`file_id`/`filename` and `0 <= start_index < end_index <= text length`; `url_citation` requires nonblank `url`/`title` and that same range. Boolean indices, missing/extra fields and actual tool work are refused. These annotations remain original text metadata, not tool authorization. Native diagnostics admit string `finishMessage`, neutral `citationMetadata` (empty or empty `citationSources`), finite nonpositive `avgLogprobs`, nonnegative integer `tokenCount`, empty `blockReasonMessage` and absent/null/empty Cohere `logprobs`; malformed diagnostics or tool-bearing citations remain ineligible. After restart, inspect any existing `provider_status="incomplete"` receipt before acting again. After explicit acknowledgement, only a deliberate new prompt sends work: `--durable-stream --instructions "Use Python 3.14." "Current version?"` retains prior complete exchanges but excludes the cutoff prompt, partial text and receipt. Scripted loopback replies do not establish live-model conformance.
