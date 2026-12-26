# Responses HTTP client

`plaino.responses.ResponsesClient(base_url, api_key=None, timeout=60, *,
max_stream_bytes=None, stream_cancellation=None)` submits
one explicit model request per operation using the Python standard library.
Construction and module import perform no network I/O. There is no implicit
conversation history, environment credential lookup, tool dispatch or retry.

```python
from contextlib import closing
from plaino.responses import ResponsesClient

client = ResponsesClient("https://api.openai.com/v1", api_key="YOUR_API_KEY")
payload = {
    "model": "YOUR_MODEL",
    "input": [{"role": "user", "content": "Compare these two labels."}],
    "instructions": "Use only the labels supplied in this request.",
    "tools": [],
}

response = client.create(payload)
print(response["status"])

# This is a separate model turn. Stopping consumption requires closing it.
with closing(client.stream(payload)) as events:
    for event in events:
        if event["type"] == "response.output_text.delta":
            print(event["delta"], end="", flush=True)
```

Replace the example credentials and model explicitly; no live credential is
needed for the loopback tests. The example requests two separate turns if run
in full. Returned function calls are proposals; this module does not execute
them or publish tool outcomes.

## Requests

`base_url` is an absolute HTTP or HTTPS URL such as `https://provider.example/v1`.
The client appends `/responses`, or uses an existing final `/responses` path.
Trailing slashes are accepted. URL credentials, queries and fragments are
rejected. The constructor rejects surrogate code points, HTTP-disallowed control
characters (including DEL), hostnames the standard library cannot encode and
non-ASCII request paths before constructing an HTTP connection. Local URL failures
raise a fixed-category `ValueError` without displaying the rejected endpoint or
chained parser/encoding details, including when called while handling an exception.

Supply percent-escaped ASCII path spellings, such as
`https://provider.example/caf%C3%A9/space%20here/percent%25`. Raw Unicode path text
is rejected at construction; the client does not percent-encode, decode or double
escape paths. Accepted path spelling is preserved through the existing
`/responses` assembly and trailing-slash handling. Internationalized hostnames
supported by the standard library's IDNA transport remain accepted, as do IPv4
and bracketed IPv6 configuration. Admission does not resolve DNS or impose an
additional hostname policy. The caller continues to own the explicit endpoint;
the client does not repair a rejected URL or choose an alternate endpoint.

HTTPS uses the standard library's certificate verification. HTTP is
available for loopback simulations and explicitly configured endpoints.
Redirects are errors and never forward credentials to another location. The
client connects directly and does not discover proxy settings.

`api_key`, when supplied, becomes an `Authorization: Bearer ...` header. Otherwise
the header is absent. `timeout` is a finite positive socket timeout in seconds,
not a total turn deadline. The client emits no logs. Its exception messages
omit request and provider contents.

`create(payload: dict) -> dict` immediately performs one JSON POST with
`stream: false`. `stream(payload: dict) -> Iterator[dict]` performs one POST with
`stream: true` when first advanced. Calling or closing an unstarted iterator
does not submit a request. Each method sets its own stream flag without mutating
the supplied dictionary.

Both methods require an explicit nonempty `model` string and `input` string or
array. Optional `instructions` is a string or null; optional `tools` is an array
of objects. Other JSON fields, including reasoning settings, continuation IDs
and tool results, pass through without defaults or provider-specific schema
rewriting. Every dictionary key must be a string, recursively throughout the
supplied payload, including unknown extension fields, input arrays, tool schemas
and argument objects. Integer, bool, float and null keys raise `ValueError`
instead of being coerced to JSON member names, even if coercion would collide
with a string key (for example, `1` and `"1"`). String keys such as `"1"`, `"true"`,
`"null"`, `""` and Unicode names pass through exactly. Lists and tuples retain
their existing JSON array serialization; separate objects may reuse member names.
Non-string keys, unsupported values, non-finite numbers, invalid UTF-8 strings
and cyclic containers fail before opening an HTTP connection, without changing
the caller's payload. Validation is immediate for `create` and lazy at first
advancement for `stream`; closing an unstarted stream does not validate or submit.
Failure messages omit key values, request contents and credentials.
Nested input/tool schemas and model capabilities remain provider-validated.
No conversation state is retained between calls. Callers must not mutate a
payload while it is being serialized; lazy streams capture it at first advance.

## Results and failures

Successful HTTP status codes are 200–299. JSON results require an
`application/json` or `application/*+json` content type, strict UTF-8 JSON object,
nonempty `id`, supported `status`, and array `output`. Additional provider fields
are preserved, including observed model, tool proposals and usage. Statuses
`completed`, `incomplete`, `queued` and `in_progress` are returned unchanged;
callers must inspect status before claiming completion. There is no automatic
polling of queued responses. For submission, `failed`, `cancelled`, or a non-null
top-level `error` raises `ResponsesProviderError`. Inspection also accepts terminal
failure/cancellation status objects as described below.

`create` and `retrieve` have a fixed successful-body budget of **8 MiB (8,388,608 bytes)**,
defined by `plaino.responses.MAX_DIRECT_BODY_BYTES`; there is no constructor or
environment setting. The budget counts body bytes before UTF-8 decoding, after
HTTP transfer framing is removed. A valid JSON body exactly at the limit is
accepted. The client reads at most the budget plus one detection byte, regardless
of `Content-Length`, including chunked responses and responses without a declared
length. Overflow raises `ResponsesProtocolError` while reading, without waiting
for the remaining body or returning a partial response.

For `create`, `retrieve` and `stream`, each encountered complete HTTP transfer chunk-size
line must end in CRLF. A bare LF raises
`ResponsesProtocolError("Invalid HTTP chunk-size line ending")` before interpreting
the size token or reading that chunk's data or trailers. This includes positive
sizes, zero termination and lines with existing semicolon extensions. Rejection
occurs as soon as the LF arrives, without waiting for data, the trailer blank
line or EOF. It applies to successful reads and bounded non-success HTTP-body
reads that encounter the line, even after a complete direct JSON value. The
response and socket are released without retry; the diagnostic omits body,
extension and credential contents. The finite size-line acquisition bound is
unchanged: absent-LF/partial-CRLF truncation and overlong lines remain transport
failures. Extension and trailer syntax policy is unchanged.

Each correctly terminated HTTP transfer chunk-size token
must contain one or more ASCII hexadecimal digits before conversion. Signs,
underscores, `0x` prefixes and leading/trailing whitespace are rejected, including
whitespace before an optional semicolon extension. Invalid tokens raise
`ResponsesProtocolError("Invalid HTTP chunk size token")`; negative spellings
retain `ResponsesProtocolError("Invalid negative HTTP chunk size")`. Rejection
occurs before reading data belonging to that chunk or accepting a malformed zero
terminator such as `+0` or `0_0`. This applies to successful bodies and non-success
HTTP-error evidence reads, so malformed framing cannot turn a bounded read into
a read until EOF. The fixed diagnostic omits body data, chunk extensions and
credentials. Rejection releases the HTTP response and connection without waiting
for chunk data or retrying, even after a complete direct JSON value was received.
Mixed-case hexadecimal digits, leading zeroes, zero termination and existing
positive chunk extensions remain accepted; extension parsing is unchanged.
Size-line acquisition keeps the standard library's finite bound, and truncated
size lines remain transport failures. Valid HTTP-error bodies retain their
existing 64 KiB evidence limit.

When consumption reaches the boundary after a positive-sized HTTP transfer
chunk, its two-byte chunk-data separator must be CRLF. A fully read separator
with any other spelling raises
`ResponsesProtocolError("Invalid HTTP chunk-data separator")` before the next
chunk-size line or its body is read. This fixed diagnostic omits body data,
separator-adjacent contents and credentials. It applies to `create`, `stream`
and bounded HTTP-error evidence reads that reach the boundary. The client closes
the transport without retry or waiting for the next size line or EOF. EOF or
truncation while obtaining the two bytes remains a `ResponsesTransportError`.
Valid positive chunk extensions remain supported.

Consuming a zero chunk requires a complete trailer section before HTTP body
completion. Each encountered trailer line, including the final empty line, must
end in CRLF. EOF before that empty CRLF line raises `ResponsesTransportError`,
even after a complete JSON value or CRLF-terminated nonempty trailer lines.
A bare-LF trailer line or terminator raises
`ResponsesProtocolError("Invalid HTTP trailer line ending")` immediately,
without waiting for subsequent framing or EOF. Trailer values are discarded;
diagnostics omit them, body contents and credentials. The existing finite
64 KiB per-line acquisition boundary remains in force; an overlong trailer line
is a transport error. A consumed trailer section is also limited to 64 KiB
aggregate (`MAX_TRAILER_BYTES`) and 100 nonempty fields
(`MAX_TRAILER_FIELDS`). Aggregate bytes count the exact wire bytes acquired for
each line, including each CRLF and the final empty line's CRLF; fields count
nonempty CRLF-terminated lines only. Exact limits are accepted. The first line
that would take either aggregate over its limit raises a content-free
`ResponsesProtocolError` immediately, before another line is acquired. These
aggregate limits apply whenever body consumption reaches the trailer section,
including successful direct responses and non-success HTTP-error body reads.
Zero-chunk extensions and complete empty or nonempty CRLF trailer sections
remain supported.

These checks apply to encountered framing in direct reads, streaming reads and
HTTP-error evidence reads. A bounded HTTP-error read that reaches complete
framing preserves its status and body; encountered truncated or malformed
trailers fail visibly instead. The client does not read past the 64 KiB
HTTP-error evidence cap to inspect unused trailers. Framing errors close the
transport without retry and do not establish a remote provider failure.

Direct JSON decoding rejects duplicate object members at every nesting level,
including names equal after JSON escape decoding. It also rejects `NaN`,
`Infinity`, `-Infinity` and numeric literals such as `1e400` that overflow to a
non-finite float. Finite numbers and additional provider fields are preserved.
Strict wire UTF-8 decoding alone does not reject ASCII JSON escapes such as
`\ud800`. After JSON decoding, `create` and `retrieve` validate every decoded string and object
key as Unicode scalar text, including nested arrays, unknown extension fields
and provider-error bodies. Lone high or low surrogates raise
`ResponsesProtocolError("Expected a UTF-8 JSON response")` before envelope or
provider-status interpretation; unusable decoded evidence is never returned in
a response or `ResponsesProviderError`.

Valid escaped surrogate pairs become their supplementary characters. Literal
UTF-8, combining sequences, empty strings, control escapes and literal
backslash-u text retain their exact meanings. String validation uses a traversal
stack proportional to the parsed JSON depth within the existing body budget;
excessive parser nesting also fails through `ResponsesProtocolError`. This
admission applies only to direct incoming JSON: embedded function-call arguments
remain strings and are not parsed as another JSON document. SSE validation
belongs to the separate streaming parser.

Ambiguous JSON and invalid decoded strings fail before response validation, even
if the envelope would report completion or a provider error. The HTTP response
and connection are released on overflow or decoding/validation failure;
diagnostics omit body contents, member names and credentials. No retry, polling
or tool execution follows.
Truncated HTTP messages remain transport errors; the separate 64 KiB HTTP-error
evidence limit and valid provider-error evidence are unchanged.

All client errors inherit from `ResponsesError`:

| Error | Meaning and evidence |
| --- | --- |
| `ResponsesHTTPError` | Non-success status, including redirects. `status_code` and up to 64 KiB of raw `body` bytes are retained. |
| `ResponsesTransportError` | Connection failure, timeout or interrupted HTTP message. The remote turn may already have been accepted. |
| `ResponsesProtocolError` | Invalid HTTP transfer-chunk size-line ending, token, separator or trailer line ending, over-budget trailer section, oversized direct body, ambiguous/invalid JSON, invalid media type, response shape/status, stream event or missing terminal event. |
| `ResponsesProviderError` | Provider-declared failure or cancellation. Original `response` and/or `event` are retained. |

Invalid local configuration/payloads raise `ValueError` or `TypeError` before
network I/O. Exceptions from `plaino.streaming.iter_sse` propagate unchanged.
Raw error evidence can contain sensitive provider content; inspect it deliberately
and do not log it indiscriminately. Generic exception messages do not interpolate
that evidence or the API key.

There are no automatic retries, even after rate limits or a lost acknowledgement.
An exception is not proof that a submitted model turn had no remote effect.
Reconcile against available provider evidence before deliberately resubmitting.

## Inspect a known response after interruption

If an interrupted submission or stream yielded a response ID, deliberately read
the provider's retained outcome with
`retrieve(response_id: str, *, include_failed_response: bool = False) -> dict`.
The flag must be a boolean; other values raise `TypeError` before I/O.
The method sends exactly one GET to the configured Responses collection
path plus one percent-encoded identity segment. It sends configured authentication
and `Accept: application/json`, with no body or model request. Construction stays
idle. The ID must be a nonblank Unicode scalar string; invalid IDs fail locally
before connection construction. Slashes, query/fragment delimiters, percent signs
and Unicode inside an ID are encoded as segment contents, preserving the endpoint
and origin. Returned `id` must equal the literal requested ID.

By default, a non-null top-level `error` raises `ResponsesProviderError` with
the decoded evidence. To distinguish a retained failure from an unsuccessful
lookup, explicitly inject the opt-in operation into the provider adapter:

```python
import functools

from plaino.providers import ProviderCapabilities, ResponsesProvider
from plaino.responses import ResponsesClient

# A fresh client can inspect an ID retained from an earlier interrupted stream.
client = ResponsesClient("https://provider.example/v1", api_key="YOUR_API_KEY")
provider = ResponsesProvider(
    client,
    capabilities=ProviderCapabilities(outcome_inspection=True),
    inspect=functools.partial(client.retrieve, include_failed_response=True),
)
observation = provider.inspect_response("resp_known")  # One GET; no resubmission.
print(observation["status"])
```

The example declares only inspection support. Declare other adapter capabilities
explicitly if also using it for model turns. Readback preserves the literal model,
output, usage and additional provider fields. `queued` and `in_progress` remain
nonterminal observations. A later read requires another explicit call; there is
no polling, retry, cancellation or replay. Default inspection also returns valid
`failed` and `cancelled` objects with an absent or null `error`.

With `include_failed_response=True`, a `failed` response must have an HTTP 2xx
status, the requested ID, array `output` and an `error` object with nonblank
string `code` and `message`. Missing or malformed failure details raise
`ResponsesProtocolError`. An error-only object or a non-null error on any other
status still raises `ResponsesProviderError`. Keep the detached observation
private: it retains the literal error message, output and provider extensions.

For a durable stream, pass this adapter to `inspect_stream_attempt` **instead of**
calling `inspect_response` first. The receipt correlates that one GET with the
unknown model attempt. `prepare_stream_reconciliation` can draft the identified
terminal status without copying the private details. Neither step releases the
turn; a named operator must explicitly apply the draft with `--reconcile-turn`
and `--reconciliation` before sending a new prompt.

The same response shape rules, strict UTF-8 JSON,
duplicate-member, finite-number and decoded scalar checks apply, as do the direct
body limit, overflow detection and all consumed HTTP framing checks described
above. Mismatched IDs and malformed bodies raise `ResponsesProtocolError`;
truncated HTTP bodies raise `ResponsesTransportError`. Non-success HTTP statuses
retain the existing `ResponsesHTTPError` and bounded body evidence. Each path
releases the response and connection without returning a partial observation.

Inspection requires a known ID and provider-retained response. An unknown ID or
an unavailable/deleted response cannot be reconstructed by this client; a failed
GET does not recover the missing outcome or justify resubmission. GET evidence
does not publish a TurnStore answer, settle attempted effects, consume permission
or adopt governing state. The host owns retaining observations and explicit local
reconciliation. Even a terminal readback is not remote exactly-once proof.

## Streaming and cancellation

To bound a stream even when the peer sends only heartbeats, configure the
client in Python. These keyword-only options do not change the request body,
`create` or `retrieve`. Both default to `None`.

```python
from plaino.cancellation import CancellationToken
from plaino.responses import ResponsesClient

stop = CancellationToken(turn_id="preview")
client = ResponsesClient("http://localhost:8000/v1", timeout=10,
                         max_stream_bytes=8_388_608, stream_cancellation=stop)
```

Each `client.stream(payload)` gets a fresh byte allowance. The constructor
requires a positive built-in `int` (not a bool) for a supplied limit and a
`CancellationToken` for a supplied token. The client shares that same token
across its streams and never resets or closes it. A host can call
`stop.request("user stopped preview")` from another thread. A request before
first advancement prevents the POST; later streams on this client also stop
before submission. Use a fresh token and client for an independent scope.

Streams require `text/event-stream`. HTTP bytes are read incrementally and passed
to `plaino.streaming.iter_sse(chunks)`; UTF-8 decoding, SSE framing, frame limits
and `[DONE]` handling belong to that module. Each yielded object must have a
nonempty string `type`. Text, tool, usage and unfamiliar typed events retain
their original dictionaries and order. Nothing aggregates deltas or executes
tool calls.

If consumption encounters a bare-LF HTTP transfer chunk-size line, an invalid
size token or a malformed chunk-data separator, earlier valid events
remain delivered once and unchanged, and iteration fails visibly before any data
from the rejected or following chunk can reach the SSE parser. A later terminal
event following that corrupt framing is never accepted, including when it would
otherwise complete an empty-output response. Validation occurs only as consumption
reaches a boundary; chunk data stays incremental without buffering a whole HTTP
chunk. The client stops at an accepted terminal event without reading ahead to
inspect its unused chunk-data separator or any later framing. Explicit early
close also leaves unused framing unexamined. A bare-LF zero line after a
nonterminal prefix raises the size-line protocol error, rather than a
missing-terminal error. HTTP size-line admission does not change SSE line
syntax: LF, CRLF and lone CR remain supported inside valid HTTP chunks.

If a nonterminal stream prefix is followed by an unfinished trailer section,
iteration raises `ResponsesTransportError`; an encountered bare-LF trailer line
raises the fixed trailer-line `ResponsesProtocolError`. Earlier events remain
delivered once, and neither failure manufactures completion. Accepted completed
or incomplete terminals and explicit early close stop without inspecting unused
trailers, even if those trailers are malformed or unfinished.

`response.completed` and `response.incomplete` must contain a valid `response`
with the matching status. Their events are yielded and then iteration ends.
An EOF or `[DONE]` without either terminal response is an explicit protocol
failure. `error`, `response.failed` and `response.cancelled` events raise
`ResponsesProviderError` with the original event, if the parser yields them;
the parser may instead raise its own error while decoding provider errors.

Exhaustion, exceptions and explicit iterator `.close()` release the HTTP response
and connection. Use `contextlib.closing` when breaking out early; a `for` loop's
`break` alone does not close a retained iterator. Closing a suspended iterator is
local interruption, not remote cancellation acknowledgement or refund evidence.
The parser checks for cancellation even while consuming ignored comments.
`CancellationRequested` preserves the local reason and `turn_id`. A checkpoint
cannot interrupt a blocking socket read; `timeout` bounds stalled socket I/O,
not total turn time. No provider cancellation endpoint is called.

`plaino.streaming.SSEStreamTooLargeError` or local cancellation releases the
response without draining it. Already delivered text is only a preview. After
submission, the durable runner retains the prefix as stream evidence, not a
published answer. A local stop does not establish a remote outcome: inspect
and reconcile unknown attempts before sending another prompt, even on restart.

## Verification scope

From the repository root, using an environment with pytest and the source tree
on `PYTHONPATH`:

```powershell
python -m pytest tests/test_responses.py tests/test_streaming.py tests/test_streaming_turn.py -q -o pythonpath=src
```

The focused transport and provider adapter checks are:

```powershell
python -B -m pytest tests/test_responses.py -q -o pythonpath=src
python -B -m pytest tests/test_providers.py -q -o pythonpath=src
```

Response inspection tests capture GET methods, exact encoded targets and absent
request bodies over ephemeral loopback HTTP. They interrupt a real SSE stream,
reopen its durable state, inspect pending then completed evidence through the
unchanged provider adapter using a fresh client, and assert no resubmission or
local state changes. They also exercise terminal failure/cancellation, identity
mismatch, strict JSON admission, body bounds and invalid/interrupted HTTP framing.
An installed-wheel smoke test builds without network dependencies or build
isolation, installs only into a private temporary target, and inspects through
the adapter outside the checkout with source imports disabled. This deterministic
evidence does not establish live-service readback compatibility or availability.

The tests use an explicit provider simulation on real ephemeral loopback HTTP
sockets. They verify headers, payloads, status/error handling, no redirects or
retries, direct-body byte limits (with declared length, EOF framing and chunked
transfer), rejection of bare-LF chunk-size lines before data or zero-line trailers
arrive, invalid chunk-size spellings before chunk data arrives and of
encountered non-CRLF chunk-data separators before the next size line, strict
direct JSON decoding, recursive request-key rejection before any connection,
constructor endpoint rejection without HTTP construction, DNS/socket access or
submission, exact percent-escaped ASCII request targets over direct and streamed
loopback HTTP, IDNA/IPv6 construction compatibility and local diagnostic secrecy,
decoded scalar validation before envelope interpretation, exact Unicode and
provider-error evidence preservation, excessive nesting, incremental delivery,
interruption and socket release.
Trailer regressions cover EOF after the zero line and after nonempty trailers,
bare-LF lines and terminators with the peer held open, per-line acquisition
bounds, exact aggregate byte and field limits plus their first excess, the
12,000-short-field regression, completed direct and non-success HTTP reads held
open after an over-budget field, complete CRLF trailers with exact Unicode
results, bounded HTTP-error evidence and real SSE prefix retention and early
stopping. Loopback rejection cases independently assert socket release and one
POST. This deterministic loopback evidence makes no live-provider claim.
Streaming tests for bare-LF transfer size lines, invalid chunk tokens, corrupt
chunk-data separators and valid chunked Unicode events use the real SSE parser,
including success/error
reads held open without subsequent data or EOF, earlier-event preservation,
rejection of a later completion after framing failure, truncated separators,
incremental large chunks and accepted-terminal/early-close stopping.
Chunk-size matrices report each spelling and read path as a pytest subtest;
each scenario owns a fresh loopback peer and retains its protocol, cleanup,
request-count and diagnostic assertions.
Tests explicitly named `with_injected_parser` inject a small parser boundary
for their LF-delimited fixtures; those cases do not establish real parser
behavior. `tests/test_streaming_turn.py` also exercises the real client/parser
composition over loopback HTTP, including resource release without resubmission.
No live-provider conformance, billing, remote cancellation or tool-execution claim
is made by these tests.
