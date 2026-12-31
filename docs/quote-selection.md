# Quote part of a saved passage

Use `plaino.quote_selection.select_preview_quote` to narrow evidence in a
[governed preview](conversation-context.md). For example, a previous turn
selected `Python 3.13` at `[4,15)` in `was Python 3.13 only`. To quote just
`3.13`, keep the `Passage` returned by
[`read_submitted_passage`](context-request.md). Wrapping its text in a new
`Record` would incorrectly make offset 4 the beginning of the original.

Here `saved` is that passage, `authority` is the current project snapshot
and `question` is the new session's user passage. The preview has just one
optional selection and no earlier messages. Inspect it before choosing a span:

```python
from plaino.context_budget import OptionalEvidence
from plaino.conversation_context import ConversationBinding, prepare_conversation_context
from plaino.quote_selection import select_preview_quote

binding = ConversationBinding(authority.scope, question.source.scope, authority.revision)
options = dict(authority=authority, model="quote-model", max_items=3, max_request_bytes=4096)

def prepare(passage):
    return prepare_conversation_context(
        binding, current_input=question, selected=[OptionalEvidence(passage)],
        max_bytes=1000, **options,
    )

preview = prepare(saved)
index = preview.origins.index("selected")
path = preview.request.provenance[index].request_path
part = preview.request.payload["input"][path[1]]["content"][0]["text"]
start = part.index('"text":"Python 3.13"') + len('"text":"Python ')
quote = select_preview_quote(
    preview, request_path=path, start=start, end=start + 4, max_selected_bytes=4, **options,
)
assert (quote.text, quote.start, quote.end) == ("3.13", 11, 15)
assert quote.source == saved.source
narrowed = prepare(quote)
```

Pass the actual highlight coordinates for repeated text. `[start,end)` counts
Python characters in the **input text part** before outer request encoding,
not UTF-8 bytes or offsets in the decoded quotation. A newline occupies two
characters (`\n`) there; select both. The decoded newline costs one byte.
Empty spans, split escapes, framing, metadata, required effects, instructions
and messages raise `ValueError`. Nothing is truncated to fit a limit.

The operation checks the retained items, ordered origins, binding, full request
and provenance against the supplied authority and model. Text and source labels
must match character for character, even for a `str` subclass with caseless
comparison. No case folding or Unicode normalization is applied. Changing
`Straße` to `STRASSE` before the highlight shifts the visible range and raises
`ValueError`, even if the highlighted `3.13` looks unchanged. Prepare again
from the saved passage, display the fresh part and select a new range. Don't
reuse offsets from the edited preview. Refresh the authority first if the rule
changed.

`max_items` and `max_request_bytes` cover the entire preview, not just the
quote. The check establishes internal consistency, not independent
authentication of a caller's plan or archive.
It never reads the file or a cache, adopts a rule, writes or sends. Inspect
the new preview and explicitly submit it with the matching current authority
only when ready.
