# Chat Completions text adapter

`plaino.chat_completions.ChatCompletionsProvider` lets the existing synchronous
`TurnRunner` converse through an injected native Chat Completions client. The
client implements `create(native_request)` and returns a decoded JSON dictionary
synchronously. It owns transport, authentication and any service configuration.
The adapter adds no dependency, HTTP stack, provider registry or response cache.
Construction, `require(required)` and `validate_request(payload, streaming=False)`
perform no client calls. Validation returns a detached public request.

Declare supported capabilities and the native role for separate current
instructions explicitly:

```python
from plaino.chat_completions import ChatCompletionsProvider
from plaino.providers import ProviderCapabilities
from plaino.session import TurnRunner
from plaino.store import TurnStore

# native_client is your synchronous create(native_request) implementation.
provider = ChatCompletionsProvider(
    native_client,
    capabilities=ProviderCapabilities(
        message_roles={"user", "assistant", "developer"},
        instructions=True, usage=True,
    ),
    instruction_role="developer",
)
provider.require(ProviderCapabilities(
    message_roles={"user", "assistant"}, instructions=True,
))
with TurnStore("conversation.sqlite") as store:
    store.create_session("python")  # Create once; omit on reopening this session.
    answer = TurnRunner(provider, store=store).run(
        "python", "Which Python applies?",
        model="configured-model", instructions="Use Python 3.14",
    )
    print(answer.messages)
```

This is an injection example; it does not configure a live service. Use
`instruction_role="system"` only when that exact role is supported and declared.
The role must be `system` or `developer`; when `instructions=True`, it must also
appear in `message_roles`. The adapter never infers a role from a model name.
Declarations advertising streaming, function calls, cancellation or remote
inspection raise `UnsupportedCapability` at construction. No such operations
are implemented in this create-only adapter.

## Request conversion

The accepted public fields are `model`, `input`, optional `instructions`, an
optional empty `tools` array and optional `stream: false`. The native request
contains only `model`, `stream: false` and `messages`.

Separate instructions become the first message with the configured instruction
role and the literal instruction string. Omitted instructions add no message;
an empty string adds an explicit empty message. Explicit null is unrepresentable
and raises `ValueError`. Text is never coerced or promoted from evidence.

String input becomes one user message. Array input accepts message objects with
`role`, `content` and optional `type: "message"`. Each declared role remains
exact. String content remains a string; an ordered list of
`{"type": "input_text", "text": "..."}` parts becomes an ordered list of native
`{"type": "text", "text": "..."}` parts. For example, a selected original
`Use Python 3.13` in a JSON evidence envelope remains unchanged inside a user
text part while the separate current instruction is `Use Python 3.14`.
The source's quoted `system` role stays inside that string.

`previous_response_id`, function tools, historical calls/results, undeclared
roles, media, extra message fields, unknown request fields and streaming reject
before client entry. `UnsupportedCapability` identifies unsupported semantics;
invalid shape or JSON admission raises the fixed `ValueError` message
`Invalid Chat Completions request`. Validation does not mutate caller data.
For preflight admission before creating a durable attempt, call
`validate_request` explicitly; `TurnRunner` itself records an attempt before
calling `create`.

## Results and incomplete outcomes

A reply must have a nonempty string `id`, exactly one choice at integer index
zero, an assistant message, and a recognized finish reason. On `stop`, string
`content` becomes an `output_text` part when `refusal` is absent or `null`.
A string `refusal` with missing, `null` or empty `content` produces just one
refusal part. Neither adapter combines nonempty `content` with a non-null
`refusal`: these native fields compete, unlike ordered Responses content parts.
There is no fabricated output-item ID or completion timestamp. The response ID is the
exact native ID. The entire admitted decoded reply, including native model,
creation time, extra fields and finish reason, remains separately under
`provider_evidence`.

The top-level `error` must be absent or `null`. Any other value, including
`false`, `0`, an empty string or an empty container, contradicts a choice.
For example, `finish_reason: "stop"` alongside `error: {"code": "overloaded"}`
establishes neither completion nor a settled provider failure. For either a
contradictory error or competing answer and refusal, the adapter raises
`ResponsesProtocolError` after one call without a `response` receipt.
`TurnRunner` leaves the attempt unknown and publishes neither the question nor
the answer. After restart, `--state FILE --state-status` identifies the attempt.
The published conversation stays readable. `--durable-stream` blocks reentry
with `needs_reconciliation`; the host must [reconcile the unknown attempt
with evidence](session.md) before sending another prompt in that session.

Reported `prompt_tokens`, `completion_tokens` and
`prompt_tokens_details.cached_tokens` map to input, output and cached counters.
Only present exact nonnegative integer counters are mapped. Missing counters
stay absent, and reported zero stays zero. Null `prompt_tokens_details` or
`cached_tokens` means cache metadata is unavailable: the cached counter stays
absent while other reported counters and literal native evidence survive.
A missing/null usage object supplies
no normalized usage. `usage=True` declares counter support, not a promise that
every response contains counters.

The keyword-only `include_usage_details=False` constructor option preserves the
default normalized shape. Set it to `True` to additionally map only reported
`usage.total_tokens` to `usage.total_tokens` and
`usage.completion_tokens_details.reasoning_tokens` to
`usage.output_tokens_details.reasoning_tokens`. The option requires an exact
`bool` before any client attribute access. It adds no native request fields.
Totals are never computed from input and output counts: input 11, output 4 and
reported total 19 remain 11, 4 and 19. Explicit zero stays zero. Missing/null
total, completion details or reasoning counts remain unavailable, with no
corresponding normalized counter. Other native usage fields remain evidence
only. The complete admitted native receipt stays unchanged in
`provider_evidence`, detached from the client and normalized values.

When enabled, nonnull detailed counts must be exact nonnegative integers;
booleans, negative values, strings and fractional values reject. Nonnull
completion details must be a JSON object. These violations raise the fixed
`ResponsesProtocolError("Invalid Chat Completions response")` after the single
client call. Default mode ignores these detailed fields for normalization while
retaining them as bounded JSON evidence. Both modes apply the same result
admission limits. Neither mode retries automatically.

To collect detailed metrics, compose the public
[`TurnTelemetry`](telemetry.md) with an enabled adapter and a caller-owned
monotonic clock:

```python
import time
from plaino.chat_completions import ChatCompletionsProvider
from plaino.providers import ProviderCapabilities
from plaino.telemetry import TurnTelemetry

provider = ChatCompletionsProvider(
    native_client,
    capabilities=ProviderCapabilities(message_roles={"user", "assistant"}, usage=True),
    instruction_role="system",
    include_usage_details=True,
)
metrics = TurnTelemetry(clock=time.monotonic, include_usage_details=True)
response = provider.create({"model": "configured-model", "input": "Explain scoped context."})
metrics.record({"type": "response." + response["status"], "response": response})
print(metrics.snapshot()["usage"])  # Unreported counters are None; reported zeros are 0.
```

This example observes one synchronous response; it does not add streaming or
publication. `TurnRunner` persists the normalized response and original receipt
in `TurnStore`; its own telemetry has a separate contract and is not enabled by
the adapter option.

`length`, `content_filter`, `tool_calls` and legacy `function_call` finishes
become `incomplete`, with the original reason under `incomplete_details`.
Text/refusal fragments remain incomplete; tool proposals remain native evidence
and are never normalized as executable calls. `TurnRunner` retains the response
observation and publishes no conversation answer or tool dispatch. A malformed
reply, ambiguous choices, invalid JSON or a deferred result raises the fixed
`ResponsesProtocolError` message `Invalid Chat Completions response`. The
adapter never awaits, iterates, dispatches or retries deferred work. Fresh native
coroutines/generators are closed without entering their bodies; other deferred
objects remain caller-owned.

Client exceptions become `ResponsesTransportError` with the fixed message
`Chat Completions client outcome is unknown`, suppressing native exception text
from displayed error chains. No response receipt is invented. The real runner
and store retain the model attempt as unknown and publish no messages. Reopening
SQLite and constructing a fresh adapter does not clear that fence: successor
turns require [caller-owned reconciliation](session.md). Local failure does not
prove remote rejection or quiescence. The adapter supplies no automatic retry.

## Admission and ownership

`request_limits` and `result_limits` are public `SnapshotLimits` values. Defaults
are depth 64, 100,000 occurrences and 8 MiB per value. Depth starts at root zero;
object keys count as occurrences, and aliases count again. Cycles, non-finite
numbers, non-string keys, lone surrogates and non-JSON values reject. Bytes use
the ASCII spelling of standard-library JSON with `ensure_ascii=True`,
`allow_nan=False` and default separators. Exact fits succeed.
Admission charges aggregate bytes during traversal, including punctuation and
each alias occurrence. String escaping uses bounded chunks, so over-budget
values reject before scanning their full expanded contents.

Request limits apply independently to both the public request and the converted
native request. Result limits apply to the native decoded reply; normalized
results additionally contain its detached evidence and converted text. Transport
must bound its own bytes before decoding: this adapter receives decoded objects.
No mutable client/request/result object becomes a second owner of conversation
history. `TurnRunner` retains continuation/publication ownership; `TurnStore`
retains durable messages and attempts. Each ordinary prompt reloads canonical
history, so reopening with a fresh adapter includes saved messages once and the
current instruction once. Prepared governed requests retain their original
source/revision/range provenance locally and do not change governing authority.

## Deterministic verification

From the checkout root using the configured Python test environment:

```powershell
python -B -m pytest tests/test_chat_completions.py -q -o pythonpath=src
```

The suite captures literal native requests and replies, uses real reopened
SQLite stores and real governed preparation, compares canonical conversations
with `ResponsesProvider`, and checks unknown-attempt fencing after native
acceptance loses its acknowledgement. It builds a wheel, installs into a
temporary target and repeats two ordinary prompts outside the checkout under
isolated Python imports, then reopens a detailed-usage turn and collects its
reported total and reasoning counters. A scripted loopback test switches a saved
CLI conversation to Chat Completions, then verifies that a conflicting reply
blocks durable CLI reentry without another POST or journal change.
These checks establish deterministic protocol and
persistence behavior. They do not establish live-service compatibility, billing,
remote quiescence or model instruction following.
