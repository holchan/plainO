# Share a turn journal across Responses services

Wrap each direct `ResponsesProvider` declaring function support with `plaino.provider_call_ids.ScopedCallProvider`.
The host owns one stable, nonsecret namespace per service/account ID domain across restarts;
use distinct namespaces for independent domains. The binding is neither authenticated nor inferred
from URLs, models, prompts, call order or retries. It accepts nonblank Unicode scalar text of at
most 128 characters; case, whitespace and Unicode spelling are significant.

For example: `TurnRunner(ScopedCallProvider(selected, namespace="east-account"), tools, journal, tool_observations=observations)`.
Supply a direct `ResponsesClient`, an open `TurnStore` with a new or reopened session, and `WorldTools`
bound to that session, store and `ToolObservations`. Select real grants separately for exact operations.
`scoped.journal_call_id("call_0")` supports lookup, not authorization or continuation admission.
Ordinary direct chat still needs only `ResponsesClient` and `TurnRunner`, without this adapter.

Use a fresh adapter per caller-serialized exchange. Initial input is a string or an ordered list of
user and assistant text messages ending in the new user message. Each message has only `role`,
string `content` and optionally `type: "message"`. The endpoint must declare each role used.
An endpoint declaring only `user` cannot continue assistant history. Tool items, media and
instruction roles are not dialogue. Pass current instructions and selected function definitions separately.

For example, after an unscoped east lookup, reopen the same journal and session with west's
own approval and a provider declaring both roles and function support:

```python
from plaino.composition import preview_direct_request

scoped = ScopedCallProvider(west, namespace="west")
runner = TurnRunner(scoped, tools, journal, tool_observations=observations)
options = {"model": model, "instructions": "Quote the current version"}
preview = preview_direct_request(runner, "release", "What changed?", **options)
```

With instruction support declared, `preview["input"]` contains the prior question, the literal
answer (for example `3.13`) and `What changed?` once, not old instructions or tool receipts.
Preview reads the journal and tool definitions without sending, writing or claiming a grant.
For an already assembled payload, `scoped.validate_request(payload)` performs no I/O. Both return
detached requests without consuming the exchange. Preflight before calling
`runner.run("release", "What changed?", **options)`: the runner records an attempt before `create`.
Preview is not authorization or recovery clearance.

`create` permits at most one `previous_response_id` continuation after the initial request.
Return every `function_call_output` exactly once in proposal order with projected IDs
and string outputs. Only IDs change: the matching parent, instructions and output bytes survive.
Streaming, custom tools, native tool history and further function rounds are unsupported.

Observed replies retain response/item IDs, operation, status, argument spelling and usage;
`provider_evidence` retains the complete decoded native reply, `provider_namespace` the binding,
and `native_call_ids` the journal-to-native map. IDs are `plaino:v1:` + lowercase hex of namespace
UTF-8 bytes + `:` + lowercase hex of native ID UTF-8 bytes. Reserve this prefix when mixing scoped
and unscoped calls. The journal's unique constraint still rejects repeated attempts in one domain.

The selected provider's `SnapshotLimits` bound requests, native replies and projections including
both evidence copies. Preview validates journal and translated native forms. Create consumes pending
correlations only after local admission, immediately before submission, even if acknowledgement is
lost. If projection expansion exceeds the limit, a compact bounded observation retains the original
reply, response identity and available ID map; reported failure usage is retained whenever it fits.
If that observation cannot fit, the outcome remains unresolved. Pending correlations are in memory
only: do not retry, change namespaces or mint a grant to bypass an unknown outcome. Reopen the same
journal/session and reconcile the original attempt before new work. There is no remote deduplication
or exactly-once guarantee. `tests/test_provider_call_ids.py` exercises real HTTP, files and SQLite
with scripted loopback replies, not live-model behavior or remote-service guarantees.
