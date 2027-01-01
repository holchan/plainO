# Role-preserving input records

`plaino.messages` provides the small value layer between caller-owned
conversation history and a Responses API request. It does not call a provider,
choose current instructions, or read source references. The caller supplies
current instructions through its request configuration; message history cannot
promote quoted text into instructions.

```python
from plaino.messages import Message, SourceReference, TextPart, to_responses_input

history = [
    Message(
        "user",
        [TextPart("Find the answer in the attached note.")],
        [SourceReference("notes", "note.txt", "rev-3", "document")],
    ),
    Message("assistant", [TextPart("I will check it.")]),
]
payload = to_responses_input(history)
```

`Message` accepts exactly the provider-supported roles `user`, `assistant`,
and `tool`. `TextPart` accepts Unicode scalar text, including empty text,
supplementary characters, combining sequences, control characters and literal
backslash-u text, without normalization or replacement. Python surrogate code
points, including adjacent high/low code units, raise the fixed
`ValueError("text must contain only Unicode scalar values")` before UTF-8
encoding. Its diagnostic and displayed exception chain contain no supplied
text. Nonstring text still raises `TypeError`. The existing 262,144-byte limit
uses strict UTF-8 accounting: the character-count rejection runs first, so text
longer than 262,144 characters still raises `text exceeds 262144 UTF-8 bytes`,
even if it contains a surrogate.

An assistant tool call
uses `FunctionCallPart(call_id, name, arguments)` where `arguments` is bounded,
valid JSON whose top level is an object. Numbers must remain finite when parsed
as Python numbers, including nested values; exponent overflow such as `1e999`
is rejected. Every decoded string value and object key, at any nesting depth,
must contain only Unicode scalar values (U+0000–U+D7FF and U+E000–U+10FFFF).
For example, `{"text":"\uD83D\uDE00"}` is accepted: the paired escapes decode
to U+1F600. Lone surrogates such as `{"text":"\uD800"}` or `{"\uDC00":0}`
are rejected with `ValueError`, as are reversed or unmatched pairs. Ordinary
Unicode, control escapes such as `\n`, and literal backslash-u text such as
`{"text":"\\ud800"}` remain valid. Argument validation errors identify the
`arguments` boundary without displaying keys or argument contents.
Validation preserves the exact original argument string, including whitespace,
escape case and numeric spelling, both on the call and in converted history.
The 262,144-byte argument limit is separate from the standard JSON decoder's
runtime nesting capacity. A below-limit argument string can still exhaust that
capacity; `FunctionCallPart` contains the decoder's `RecursionError` with the
fixed `ValueError("arguments exceed JSON decoder nesting capacity")`, suppressing
displayed exception context and exposing no keys or body text. It does not
change interpreter recursion settings or impose an additional depth limit on
arguments the decoder can handle. Invalid text and decoder exhaustion return
no value or partial conversion and leave existing history and caller collections
unchanged; callers must supply usable text or decodable arguments.
A tool result has one `TextPart` and a
matching `tool_call_id`. Calls and results must occur in order, each call has
exactly one result, and duplicate call IDs are rejected.

Identity and provenance text is validated at construction, before an immutable
value is returned: `SourceReference.scope`, `key`, `revision` and `role`,
`FunctionCallPart.call_id`, and a tool message's `tool_call_id` must contain only
Unicode scalar values. High or low surrogate code points raise a fixed
field-category `ValueError`, such as `call_id must contain only Unicode scalar
values`, without a payload-bearing exception chain. Existing nonblank and
512-character limits still apply; these earlier rejections also suppress
incidental exception chaining, including when an overlong value contains a
surrogate. Valid supplementary characters, combining
text, literal backslash-u names (for example, `r"\ud800"`) and surrounding
whitespace retain their exact spelling; no decoding, normalization or trimming
is performed. Function names retain their existing 1–64 ASCII letter, digit,
underscore or hyphen restriction.

`SourceReference(scope, key, revision, role, start=None, end=None)` preserves
where caller evidence came from, including optional half-open offsets. It is
metadata on the immutable record. The Responses schema has no source-reference
field, so conversion does not expose it to the model, turn it into text, or
silently place it in an unsupported payload field.
References retain their source fields, optional offsets, order and repeated
occurrences locally, including separate occurrences with equal metadata.

Correlation failures raise `ValueError` with one of these fixed diagnostics:

* `duplicate function call id`;
* `tool result has no preceding function call`;
* `duplicate tool result for function call`;
* `function calls are missing results` (for one or several missing results).

These errors contain no supplied call IDs, function names, arguments, result
text or provenance values, and suppress incidental exception chaining so
ordinary traceback display and exception logging remain payload-free.
Conversion rejects the history without returning a partial result, repairing or
omitting records, or changing caller collections. The caller must correct the
call/result ordering or pairing and submit a complete history again.

`to_responses_input` returns detached ordinary dictionaries:

* user and prior assistant text become `input_text` content in `EasyInputMessage` records;
* calls become `{type: "function_call", call_id, name, arguments}`;
* results become `{type: "function_call_output", call_id, output}`.

Assistant history uses the input-message form: it retains `role: "assistant"`
and input text parts. It does not manufacture provider output IDs, completion
status, annotations or phase. If those output metadata need replaying, retain
them separately; this API supports text history and explicit calls/results only.
The text shape follows the published
[EasyInputMessageParam](https://github.com/openai/openai-python/blob/2441cae4ec82c44782dfb392c57818489028784a/src/openai/types/responses/easy_input_message_param.py)
and
[ResponseInputTextParam](https://github.com/openai/openai-python/blob/2441cae4ec82c44782dfb392c57818489028784a/src/openai/types/responses/response_input_text_param.py)
contracts. Local tests check this supported schema subset; no live provider
acceptance or model instruction-following behavior is claimed.

The values are frozen and input collections are copied at construction. Text,
arguments, parts, references, message count and encoded payload bytes are
bounded; limits are explicit errors rather than truncation. Sets, mappings,
strings and bytes are rejected as histories because their ordering or shape is
ambiguous. Unsupported roles, image-like content, malformed JSON, duplicate
JSON keys, orphan results and missing results are rejected. Unicode is preserved
and byte budgets use strict UTF-8 encoding.

History conversion and `Message` construction own each iterator they acquire
from history, content and source-reference collections. On success or rejection,
they call that iterator's optional `close()` exactly once before returning or
raising. They do not close a distinct iterable container or drain rejected
input. Invalid roles and converter limit settings are rejected before acquiring
the affected input. Count limits still pull the first item beyond the limit;
byte overflow stops before pulling the next history item. Snapshots retain
exact part and reference order, identity and repeated occurrences.

With or without cancellation, `StopIteration` from the acquired history
reader's `__iter__()` is a startup failure. Only `StopIteration` from
`next(reader)` signals normal exhaustion.

Cleanup must complete synchronously. A cleanup exception prevents a successful
return; when admission also fails, the original admission exception remains
primary and cleanup is its explicit cause. If a cause is already attached,
an exception group retains it together with the new cleanup failure, so failures
releasing both content and reference readers remain available in tracebacks.
An awaitable, generator or async generator returned by `close()` raises
`TypeError("message iterator cleanup must be synchronous")`.
Conversion neither awaits, schedules, advances nor
retries deferred cleanup. Fresh native coroutines and generators are closed
without running their bodies; other deferred work remains caller-owned.
Rejected admission returns no partial value and does not change caller-owned
records or unsent collections. A consumed iterator is not rewound: to retry,
the host must supply a new reader over its retained original evidence.

`to_responses_input(history, *, cancellation=None)` optionally accepts a
caller-owned `plaino.cancellation.CancellationToken`. Other values raise
`TypeError` before acquiring history. A prerequested token raises
`CancellationRequested` before reading history; its literal `reason` and
`turn_id` are preserved. For example:

```python
from plaino.cancellation import CancellationRequested, CancellationToken

token = CancellationToken(turn_id="preview-1")
token.request("Preview superseded")
try:
    payload = to_responses_input(history, cancellation=token)
except CancellationRequested as cancelled:
    assert cancelled.reason == "Preview superseded"
```

The converter checks for cancellation around reader acquisition and each
pull, between parts and bounded JSON accounting chunks, at exhaustion before
validating outstanding function calls, and after cleanup before returning.
Once it observes cancellation, it consumes no further history and closes only
the acquired reader. It returns no partial array and preserves the original
messages and source references. Blocking iterator or cleanup code must return
before the converter can check for cancellation again.

An observed cancellation remains the exact primary exception if cleanup also
fails, with cleanup evidence chained by the policy above. An earlier iterator
or validation failure remains primary even if cleanup requests cancellation.
If cleanup first requests cancellation, the converter observes it before
success; a simultaneous cleanup failure is chained using the same policy,
retaining any explicit cause already attached to that cancellation. If cleanup
itself raises `CancellationRequested`, that exact exception and its existing
cause survive without a second checkpoint. Deferred cleanup is still rejected
synchronously. Conversion does not mark the token stopped,
closed or externally unknown. Those observations remain caller-owned. A
deliberate retry uses a fresh token and a new reader over retained history;
omitting cancellation preserves the existing payload and limit behavior.

`max_bytes` limits the UTF-8 bytes of the complete compact JSON input array,
counted as `json.dumps(payload, ensure_ascii=False, separators=(",", ":"))`.
The bound includes array/message framing, JSON escaping, names and call/result
IDs. It excludes caller-owned request fields such as current instructions.
This matches the local encoder's JSON byte count; a provider may apply its own
wire representation separately.
Even an empty history needs two bytes for `[]`; a lower budget is rejected.

JSON byte accounting escapes and UTF-8 encodes string fields in chunks of at
most 1,024 characters, including text, original argument strings, names and
call IDs. Temporary accounting storage is bounded independently of the full
string length: rejecting an oversized item does not allocate its whole escaped
JSON string or UTF-8 copy. Conversion stops at byte overflow without pulling
the next history item, returning a partial array or changing caller records
and source references. This scratch-space guarantee is separate from storage
for caller-owned history and the returned dictionaries and lists; accepted
payloads still retain their complete original strings.

The default limits are conservative local safety bounds (1,000 messages, 64
parts per message, 1,000,000 encoded input bytes). Callers can lower them with
`max_messages` and `max_bytes`; increasing limits beyond these defaults is not
supported by this value layer. Provider token limits and the meaning of source
access permissions remain the caller/adapter's responsibility.

## Ask another endpoint about a finished tool read

Given a saved `turn_id` and a `ResponsesProvider` named `fresh` supporting
user/assistant roles, instructions and function calls, ask without a parent ID:

```python
from plaino.messages import Message, TextPart, published_tool_exchange, to_responses_input
from plaino.store import TurnStore

with TurnStore("versions.sqlite", read_only=True) as store:
    pending = store.unobserved_page(limit=1, max_metadata_bytes=4096)
    if pending["rows"] or not pending["exhausted"]:
        raise RuntimeError("Resolve outstanding attempts before asking again")
    page = store.recovery_page("versions", limit=10, max_effects=30, max_bytes=65536)
    row, = [item for item in page["rows"] if item["turn_id"] == turn_id]

exchange = published_tool_exchange(row, session_id="versions", turn_id=turn_id,
                                   call_id="read-7", max_messages=4, max_bytes=4096)
question = Message("user", (TextPart("Which version was recorded?"),))
items = to_responses_input((*exchange, question), max_messages=5, max_bytes=8192)
reply = fresh.create({"model": "fresh", "instructions": "Report the recorded value.", "input": items})
```

Only `create` submits work. Serialize access and authorize sharing first. Select
one complete direct `TurnRunner` row by session, turn and function call ID.
The frozen history keeps the last question, call with original arguments, exact
tool output and completed assistant text. Session, turn, effect ID and role are
local source locators, not authority. Earlier prompts, instructions, definitions,
metadata and references stay off the wire.

For a registry-only call, selection checks three observed effects, the parent, continuation and publication,
including JSON types, timing and usage (a missing counter makes its sum unknown).
Mixed, streamed, reconciled, contradictory or over-budget rows fail without a
prefix. Inspect the journal; do not replay the tool. Ordinary history is unchanged.

### Select a governed read after a rule correction

For a published `plaino.session.proposal/1`, explicitly supply both the saved
`ConversationBinding` and a caller-loaded current `Authority` snapshot:

```python
exchange = published_tool_exchange(
    row, session_id="versions", turn_id=turn_id, call_id="read-7",
    binding=saved_binding, authority=current_authority, max_messages=4, max_bytes=4096,
)
items = to_responses_input((*exchange, question), max_messages=5, max_bytes=8192)
reply = fresh.create({"model": "fresh", "instructions": current_authority.instructions[0].text,
                      "input": items})
```

The binding must exactly match the saved project, session and authority revision.
The current snapshot must belong to that project and retain the historical
instruction basis: ordered passages, source identities and original offsets.
A later correction is valid; a foreign project, unavailable revision or changed
historical basis is rejected. Selection does not reactivate yesterday's rule.

The prepared request and every origin/provenance entry are checked against the
initial model attempt. Exactly one final session-bound `current_input` supplies
the published question; earlier user-shaped evidence or history cannot replace
it. Only that question, the call, exact output and completed answer are returned.
Validation is local: no store reads, file reads, tool execution or network I/O.
Prepared-context validation admits at most 4,096 occurrences and 1,000,000 compact
UTF-8 request bytes; returned history obeys the explicit message/byte limits above,
including equality. No partial history is returned on any mismatch or overflow.

These checks establish consistency with caller-supplied evidence, not permission
to disclose it or authentication of a journal. The host owns source trust,
outstanding-effect inspection, current authority loading and explicit sending.
Unknown/unpublished follow-ups cannot be selected and must be reconciled, not
retried as another read. Ordinary flat proposals still require neither option;
the governed options are not a way to reinterpret an ordinary proposal.

### Reuse a WorldTools read without spending another grant

For an approved `WorldTools` read, allow four effects in `recovery_page` and
look up the receipt independently by the **function** effect ID, not the admission ID:

```python
from plaino.grant_store import GrantStore

receipt = GrantStore("ci.db", read_only=True).get_receipt(row["effects"][1]["effect_id"], "read_1")
if receipt is None:
    raise ValueError("Missing admission receipt; inspect the original attempt")
exchange = published_tool_exchange(
    row, session_id="ci", turn_id=turn_id, call_id="read_1",
    admission_receipt=receipt, binding=saved_binding, authority=current_authority,
    max_messages=4, max_bytes=8192,
)
```

Omit `binding` and `authority` together for an ordinary read. With the receipt,
the observed order must be model request, function call, world admission, model
request. Selection checks the claim at admission time against the read scope:
session, tool, provider binding, advertised parameters and decoded arguments.
Both admission copies must match exactly, including floating-point zero signs
(`-0.0` and `0.0` identify different read scopes). Without a receipt it never skips
an admission. A receipt proves neither execution nor sharing permission and grants no new read.

Only the four messages count toward the compact UTF-8 input limit. Authorize disclosure
before calling `fresh.create` above; keep the grant and admission local. A recorded 3.13
read stays historical under a current 3.14 rule. A lost final reply blocks selection even
with a spent grant and observed read. Inspect `--state ci.db --session-id ci --state-status`
and reconcile the unknown model attempt instead of resubmitting or sharing a partial exchange.
