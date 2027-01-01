# Change tool presentation

`plaino.tool_views.ToolView` projects an explicitly selected set of registered
operations into Responses function tools or Chat Completions function tools.
Selection, definitions, normalization and result formatting execute no handler.
The same [ToolRegistry](tools.md) remains the dispatch and consumed-call owner.
No workflow or model request is required to use this API; ordinary direct chat
can continue without tools.

## Use an active selection

This standalone example uses the existing bounded [file tools](file-tools.md).
It normalizes both native call envelopes before a host permission decision,
dispatches once, and formats that same observation in both presentations.

```python
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from plaino.file_tools import register_file_tools
from plaino.tool_permissions import PermissionProposal, authorize, grant_permission
from plaino.tools import ToolRegistry
from plaino.tool_views import ToolView

with TemporaryDirectory() as directory:
    Path(directory, "notes.txt").write_bytes(b"blue\n")
    events = []
    registry = ToolRegistry(observe=events.append)
    register_file_tools(registry, allowed_root=directory)
    responses = ToolView(registry, ["inspect_file"], presentation="responses")
    chat = ToolView(registry, ["inspect_file"], presentation="chat_completions")
    assert len(responses.specifications()) == len(chat.specifications()) == 1

    proposal = responses.normalize({
        "type": "function_call", "id": "fc_item", "call_id": "call-1",
        "name": "inspect_file", "arguments": '{"path":"notes.txt"}',
    })
    alternate = chat.normalize({
        "type": "function", "id": "call-1", "function": {
            "name": "inspect_file", "arguments": '{"path":"notes.txt"}',
        },
    })
    assert proposal.call == alternate.call
    # The host derives effect classification from its trusted registration.
    scope = PermissionProposal("chat", proposal.name, "read")
    grant = grant_permission(scope, source="user", user_event_id="user-1",
        grant_id="read-notes", now=1, expires_at=10, one_use=False)
    assert authorize(scope, permission=grant, now=2).allowed
    result = registry.dispatch(proposal.call)
    assert json.loads(result["output"])["source"]["bytes"] == 5
    assert responses.format_result(result) == result
    assert chat.format_result(result) == {
        "role": "tool", "tool_call_id": "call-1", "content": result["output"],
    }
    assert chat.format_observed_results(
        (proposal,), (events[-1],), max_calls=1, max_bytes=1024,
    ) == (chat.format_result(result),)
```

The explicit host decision precedes dispatch. A view never creates a grant or
infers an effect from model arguments. Production hosts must derive identity and
authority from authenticated input, recheck current conditions, and atomically
consume any one-use grant as described in [tool permissions](tool-permissions.md).
The source labels in this example document provenance; they do not authenticate
an actor.

## Admit a complete batch before dispatch

A standalone continuation owner can admit every native call before making any
permission decision. Pass the complete, ordered collection of assembled native
envelopes to `normalize_batch`; do not normalize and dispatch one envelope at a
time when a later invalid proposal must prevent earlier effects.

Run the following inside the example's `with TemporaryDirectory()` block, while
the file and registry are available. This deliberately supplied batch inspects
the same file twice under distinct call identities:

```python
envelopes = [
    {"type": "function_call", "id": "item-first", "call_id": "inspect-first",
     "name": "inspect_file", "arguments": ' { "path": "notes.txt" } '},
    {"type": "function_call", "id": "item-second", "call_id": "inspect-second",
     "name": "inspect_file", "arguments": '{"path":"notes.txt"}'},
]
proposals = responses.normalize_batch(envelopes, max_calls=2, max_batch_bytes=4096)
# Admission and synchronous reader release have finished before any authorization.
for proposal in proposals:
    scope = PermissionProposal("chat", proposal.name, "read")
    if not authorize(scope, permission=grant, now=2).allowed:
        raise PermissionError("Read permission is required")
    observation = registry.dispatch(proposal.call)
    print(responses.format_result(observation))
```

The returned tuple contains immutable `NormalizedToolCall` values in literal
input order, retaining original arguments and detached envelopes. No prefix is
returned on rejection. Both presentations reject a repeated executable call ID,
even with different names or arguments. Responses additionally rejects reuse of
any supplied item `id` by distinct calls; omitted item IDs remain supported.
Arguments are not parsed here: malformed JSON and schema validation still belong
to registry dispatch.

Both required limits must be nonnegative exact integers, excluding `bool`, and
are checked before acquiring input. Strings, byte strings, mappings and set-like
unordered collections are rejected. Lists, tuples and ordered readers are
supported. `max_calls=0` admits only an empty batch; detecting an excess consumes
its first entry, never the later tail. `max_batch_bytes` counts the ASCII byte
length of the compact `ensure_ascii=True` JSON **array of original envelopes**,
including brackets, commas, escaped Unicode, whitespace inside argument strings
and every repeated occurrence. An empty batch costs two bytes. An exact fit
succeeds; a one-byte shortage rejects. Each envelope is counted with bounded
scratch before allocating its serialized snapshot. The view's `max_call_bytes`
continues to apply independently to each call.

Batch admission acquires one reader with `iter(envelopes)` and synchronously
closes only that acquired reader before returning or raising. It releases on
exhaustion, invalid/inactive/unfinished envelopes, duplicate IDs, count or byte
overflow, and iterator failure. Rejection does not drain, retry, notify registry
observers or consume registry call IDs. Acquisition failure has no reader to
close. Cleanup failure prevents success; on dual failure the original admission
or iteration exception stays primary with cleanup as its explicit cause.
Deferred cleanup is rejected with
`TypeError("native-batch iterator cleanup must be synchronous")`, using the same
producer-ownership convention as active-name selection: only fresh native
coroutines are disposed; no deferred body is executed.

This API admits a native tool batch for a host that owns continuation. It does
not replace `TurnRunner`'s Responses response preflight, which checks response
messages and turn-local call correlations within that runner's continuation.
It adds no runner, automatic dispatch, authorization or settlement. Admission
does **not** make handler execution atomic: if a later authorized handler fails,
an earlier handler's effects remain. Current permissions, dispatch validation,
attempt records and reconciliation retain their existing owners.

## Presentation contract

| Boundary | `responses` | `chat_completions` |
| --- | --- | --- |
| Tool definition | Flat `{type: "function", name, description, parameters, strict}` | `{type: "function", function: {name, description, parameters, strict}}` |
| Complete call | `{type: "function_call", call_id, name, arguments}` | `{type: "function", id, function: {name, arguments}}` |
| Registry call identity | Original `call_id` | Original `id` |
| Result | `{type: "function_call_output", call_id, output}` | `{role: "tool", tool_call_id, content}` |

`ToolView(registry, names, presentation=...)` requires an explicit iterable of
distinct registered names. An empty selection advertises no tools. Definitions
follow selection order and are detached snapshots. Later registration or changes
to returned definitions do not expand that view. Construct a new view to change
the selection or presentation. Names, descriptions, parameter schemas and
`strict: False` retain the registry's meaning; no aliases or wrapper operations
are introduced.

Configuration is validated before consuming the active-name iterable. Selection
checks each name against a finite registry snapshot and rejects the first
duplicate, non-string or unregistered name with a payload-free `ValueError`,
without requesting another name. Iterator failures propagate without retries.

After taking the registry snapshot, selection acquires one iterator with
`iter(names)` and owns that reader until selection ends. Its optional `close()`
is called exactly once, synchronously, on exhaustion, name rejection or iteration
failure, before the view is constructed. If the iterable returns a distinct
reader, only that reader is closed. Iterator acquisition failure propagates
without cleanup; ordinary lists, tuples and empty selections remain supported.

A close exception prevents construction. If selection and cleanup both fail,
the original selection exception remains primary, with the cleanup exception as
its explicit cause. A close return that is awaitable, a generator or an async
generator raises the fixed, payload-free
`TypeError("active-name iterator cleanup must be synchronous")`. The view does
not await, iterate, schedule or retry that work. Only a fresh native coroutine
return is closed to avoid an unawaited-coroutine warning; other deferred work,
including started coroutines and generators, remains owned by its producer.
Cleanup failure never publishes a partially constructed view or dispatches work.

The optional keyword `max_call_bytes` admits only native envelopes whose compact
`ensure_ascii=True` JSON snapshot fits that allowance. For example,
`ToolView(registry, ["inspect_file"], presentation="responses", max_call_bytes=4096)`
limits each retained call snapshot to 4096 ASCII bytes. The count matches
`json.dumps(envelope, ensure_ascii=True, separators=(",", ":"))` and includes
all keys, identity fields (including Responses item `id` and optional `status`),
argument text, escaping, quotes and object framing. Original argument whitespace
counts too; this is neither an argument UTF-8 limit nor a provider request limit.

`max_call_bytes` must be a nonnegative integer, excluding `bool`, or `None`.
Omitting it or passing `None` preserves unbounded snapshot admission. Zero rejects
every complete envelope; an exact fit succeeds. After envelope validation and
before allocating its full serialized snapshot, a bounded view counts bytes
without parsing or rewriting arguments. Over-budget calls raise the fixed,
payload-free `ValueError("native call exceeds byte allowance")`; rejection
dispatches nothing, notifies no registry observer and consumes no call ID. A
later fitting call with the same ID can still be normalized and explicitly
dispatched, subject to the registry's existing validation and consumed-ID rules.

`normalize(envelope)` accepts one decoded complete call dictionary, not an entire
response, assistant message, textual command or stream delta. For Responses,
optional `id` must be a nonempty scalar string; optional `status` must be
`"completed"`. Its item `id` is evidence distinct from executable `call_id`.
Chat Completions requires exactly `id`, `type` and `function`, whose fields are
exactly `name` and `arguments`. Field names, including nested function fields,
must be exact plain strings, not objects with custom equality or hashing. For
both single calls and batches, `type` and any supplied `status` must also be
plain `str` values matching the native literals exactly. Both formats reject
extra fields, hybrid formats, inactive names, missing identity, partial calls, structured arguments and
non-scalar strings with payload-free `ValueError` diagnostics before dispatch.
There is no format guessing or text-command fallback. Providers must assemble
streamed calls and reject duplicate envelope JSON keys before producing a dict.

The returned `NormalizedToolCall` is an immutable proposal value with
`presentation`, `call_id`, `name`, original `arguments` text, detached `call` for
the registry, and detached `source` for the original native envelope. Arguments
are neither parsed nor rewritten here. The registry still rejects malformed,
duplicate-key, non-finite or schema-invalid argument JSON before handler entry.
Neither constructing this value nor possession of native IDs grants authority.
Preserve the surrounding provider response/event and its provenance separately;
the per-call envelope does not replace full provider evidence. The public
[ResponsesClient](responses.md) preserves the returned item before normalization;
the registry's observations retain its canonical call identity and arguments.

`format_result(result)` requires exactly the registry's `type`, `call_id` and
string `output`. It preserves the entire output string, including failure
details and warnings that effects may have occurred. It does not classify tool
text as instructions or infer success. The continuation owner correlates the
result with the authorized call and explicitly publishes it to the provider.

## Continue with a complete set of observations

If your host owns a serialized provider loop, keep the normalized proposals in
provider order. Collect the terminal events from `ToolRegistry(observe=...)`,
not the `attempted` events or bare `dispatch` return values. Once the host has
checked local outcomes, it can explicitly send a Responses continuation:

```python
outputs = responses.format_observed_results(
    (read_a, read_b), (terminal_b, terminal_a), max_calls=2, max_bytes=4096,
)
answer = client.create({
    "model": model, "previous_response_id": original_response["id"],
    "input": list(outputs),
})
```

Both inputs must be nonempty tuples. Each distinct call ID must have one
`completed` event with `handler_started` exactly `True`, matching call ID,
name, original argument **text** and nested `function_call_output` ID. Equivalent
JSON with different spacing does not match. The view checks the original native
envelope in its own presentation and requires the name in the target selection.
A Responses item `id` never replaces `call_id`. Either view can project calls
from either presentation; the detached dictionaries come back as a tuple in
proposal order. Selecting a different output view does not reapply its input
`max_call_bytes` or convert provider conversation state.

`max_calls` and `max_bytes` are required nonnegative integers, not booleans.
The byte limit includes brackets and commas in the **output** array serialized
with `json.dumps(outputs, ensure_ascii=True, separators=(",", ":"))`, not the
rest of the HTTP request. Exact fits pass. A missing, extra, repeated, failed,
inconsistent or over-budget set raises `ValueError` without returning a prefix.

This is correlation, not proof of permission or success. The host must bind
each exact operation to current authority, journal the attempt, claim its grant
before dispatch and record the actual observation. A completed handler can
return a file error such as `stale_revision`: check the file result's `kind`,
source revision and selected range against the approved read separately. The
formatter preserves opaque output text, consumes no grants and does no I/O.
If a terminal is missing, leave the attempt unknown and reconcile it rather
than resending a partial set or repeating the read. Do not also run this loop
when `TurnRunner` owns continuation.

## Authority and recovery boundaries

Changing presentation changes no root, permission, precondition, process grant
or effect identity. The adapter owns no handlers, authorization policy or effect
ledger. Use the same registry and operational resources across views. Reusing a
consumed call ID through another view still returns `duplicate_call`, including
after validation failures and handler errors. A deliberate new call ID is a new
proposal requiring current authorization, not a retry authorization.

Unknown effects remain subject to [durable recovery](store.md). Normalizing a
new presentation cannot settle a recorded attempt. Reconcile unknown attempts
before another consequence; a new registry after restart does not remember old
consumed IDs. This adapter adds no persistence, retry, cancellation or remote
quiescence guarantees. Tool descriptions, arguments and returned document text
remain data, never accepted governing instructions.

## Evaluation and limits

Compare the projected definitions, raw envelopes, canonical proposals, provider
receipts, tool observations, and independently read world results. Record model
and provider provenance separately from the selected presentation. Flat versus
nested schemas and result envelopes are observable differences, not evidence
that one format is universally best. External harnesses may have different state
ownership and cancellation semantics.

Run from the repository root with the configured Python environment:

```powershell
python -B -W error -m pytest -q -p no:cacheprovider -o pythonpath=src tests/test_tool_views.py tests/test_tool_result_sets.py
```

The tests exercise both formats over the same registered deterministic
search/edit **fixtures**, real temporary file readback, real scoped file tools,
permission decisions, consumed identities, and SQLite reopen with an unknown
effect. A loopback HTTP fixture exercises the public Responses client without a
live model. Closeable-reader tests cover synchronous release on selection and
rejection, cleanup failures and producer ownership of deferred work. Real file
readers are retained while their files are renamed after success or failure,
checking Windows handle release before garbage collection. Literal serialized
envelopes test exact-fit byte admission in both
formats, and an isolated `tracemalloc` regression checks rejection of an existing
4 MiB argument with less than 256 KiB of admission scratch. These tests establish
adapter protocol behavior, not real-model competence. Complete-batch tests also
exercise a deliberate host authorization/dispatch boundary, ordered real file
effects and consumed-ID protection across views. An offline wheel is installed
into a temporary isolated environment outside the checkout for batch admission
and file readback; no shared environment is modified. With the configured wheel
build dependencies, the installed-host test sends two pinned reads in call
order, withholds a missing-terminal continuation, checks SQLite outcomes and
grant receipts after reopen, and runs ordinary chat. The HTTP replies are
scripted; Chat Completions result formatting requires no network connection.
