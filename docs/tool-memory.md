# Quote a saved tool output
`plaino.tool_memory.import_tool_output` acquires one completed call's literal output into a supplied `EvidenceStore`. Select session, turn, effect and call IDs explicitly; the caller owns both stores. For a saved `read-2` output of `{"text":"Use Python 3.13 here"}`:

```python
from plaino.evidence_store import EvidenceStore
from plaino.store import TurnStore
from plaino.tool_memory import import_tool_output
archive = EvidenceStore("archive.sqlite", allowed_scopes=("old",))
with TurnStore("turns.sqlite", read_only=True) as turns:
    saved = import_tool_output(archive, turns,
        session_id="old", turn_id=turn_id, effect_id=effect_id,
        call_id="read-2", limit=1, max_effects=5, max_bytes=100_000, max_output_bytes=4096)
quote = archive.select(saved.source, start=13, end=24, max_selected_bytes=11)
```

`quote.text` is `Python 3.13`. Offsets are half-open Python character positions in the original output, including JSON punctuation and escapes. Pass `(OptionalEvidence(quote),)` from `plaino.context_budget` as `selected` to `prepare_conversation_context` with the destination session binding, current input and current authority from `GoverningStore`. An adopted correction to Python 3.14 supplies the current instructions; the old tool quote is evidence, not authority.

Each import reads exactly one `TurnStore.recovery_page` in `(after_id, upper_id]`. Defaults are zero and the current session high-water mark. `limit` is a positive turn count; `max_effects` and `max_bytes` are nonnegative whole-page limits, including unselected turns/effects. Bytes count compact UTF-8 JSON recovery rows. Missing selections fail without following a cursor; explicitly choose another window if needed.

Admission requires a published streaming proposal matching the first model request, exactly one matching `stream.publish` attempt with its `stream_publication_recorded` receipt, and final stream/effect matching the last round. Every noninitial request must continue its predecessor's response ID. Each observed model attempt must match its round and end with its only matching `response.completed`, without error, failed, cancelled or incomplete events, response errors or incomplete details. Retained events pass `ResponsesEventAdapter` correlation validation and default `EventOutputLimits`; completed function items and arguments must also agree literally with the final snapshot. The selected function call must uniquely match the attempted call ID, name and exact arguments, a completed dispatch with `handler_started is True`, its terminal result and the next request's correlated `function_call_output`.

Unknown attempts, failed handlers, diagnostics, mismatches and reconciliation alone cannot supply a quote. Handler completion records only what the handler returned, not external success. Acquisition sends no request, dispatches no tool, changes no rule and performs no reconciliation.

Only `function_call_output.output` is archived, without parsing JSON, normalizing Unicode or including arguments, sibling outputs or dispatch details. `max_output_bytes` is a nonnegative integer charged for the complete strict UTF-8 body even on repeat imports; metadata is excluded. Page/output limits govern admission, not SQLite or decoder memory.

The source scope is the session ID; its role is `tool`. The key is `tool-output/1:` followed by the compact JSON string array `[turn_id, effect_id, call_id, name]`, using `json.dumps(..., ensure_ascii=False, separators=(",", ":"))`; JSON quoting preserves embedded separators. Revision is the lowercase SHA-256 of the original UTF-8 body. `saved.inserted_count` is 1 for a new record and 0 for the identical pin/body. Validation precedes the single atomic archive write. Invalid selections, correlations or output limits raise `ToolMemoryError`; page errors, denied scopes (`ScopeDeniedError`), conflicting pins (`SourceConflictError`) and storage errors propagate. Failures leave the archive unchanged; check selection and permissions before retrying.
