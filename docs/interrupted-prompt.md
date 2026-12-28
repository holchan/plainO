# Recovering an interrupted prompt

`read_interrupted_prompt` returns only a submitted user's question from one bounded, caller-selected `TurnStore.recovery_page`. The caller supplies the session, turn, unknown streamed model-effect ID, page window, aggregate effect/record byte limits, and a separate UTF-8 prompt-byte limit. The operation is read-only and local: it does not inspect a provider, retry a request, dispatch a tool, reconcile an effect, or publish messages.

```python
from plaino.interrupted_prompt import read_interrupted_prompt
from plaino.store import TurnStore

with TurnStore("chat.sqlite", read_only=True) as store:
    prompt = read_interrupted_prompt(
        store,
        session_id="support",
        turn_id="turn-id-from-state-status",
        effect_id="unknown-model-effect-id-from-state-status",
        limit=1,
        after_id=0,
        upper_id=None,
        max_effects=12,
        max_bytes=100_000,
        max_prompt_bytes=16_384,
    )
draft = prompt.text
print(draft)
```

The result is detached and retains exact whitespace and Unicode. `initial_effect_id` identifies round zero; `effect_id` identifies the selected unknown model attempt, which can be a later tool-follow-up round. Governed input also returns its retained `Source` and original half-open character range. Ordinary string input has `source`, `start`, and `end` set to `None`; no provenance is invented.

The same words can occur in history under a different source or range. An exact duplicate of the current passage in recent history is ambiguous. For a follow-up, the reader checks the preceding streams against their retained output references, dispatch outcomes and continuation requests. It never uses tool output as the question.

Missing or ambiguous rows, inconsistent links, published or reconciled turns, unattempted effects and exceeded limits are rejected without returning a partial prompt. A successful read proves only what the local journal retained, not whether a provider received or completed the request. Edit `draft` separately without rewriting evidence. A new send still requires the existing recovery checks: resolve the unknown turn first.
