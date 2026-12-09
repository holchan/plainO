# Responses HTTP client

`plaino.responses.ResponsesClient(base_url, api_key=None, timeout=60)` submits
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
rejected. HTTPS uses the standard library's certificate verification. HTTP is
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
rewriting. Unsupported values and non-finite numbers fail before submission.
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
polling of queued responses. `failed`, `cancelled`, or a non-null top-level
`error` raises `ResponsesProviderError`.

All client errors inherit from `ResponsesError`:

| Error | Meaning and evidence |
| --- | --- |
| `ResponsesHTTPError` | Non-success status, including redirects. `status_code` and up to 64 KiB of raw `body` bytes are retained. |
| `ResponsesTransportError` | Connection failure, timeout or interrupted HTTP message. The remote turn may already have been accepted. |
| `ResponsesProtocolError` | Invalid media type, response shape/status, JSON, stream event or missing terminal event. |
| `ResponsesProviderError` | Provider-declared failure or cancellation. Original `response` and/or `event` are retained. |

Invalid local configuration/payloads raise `ValueError` or `TypeError` before
network I/O. Exceptions from `plaino.streaming.iter_sse` propagate unchanged.
Raw error evidence can contain sensitive provider content; inspect it deliberately
and do not log it indiscriminately. Generic exception messages do not interpolate
that evidence or the API key.

There are no automatic retries, even after rate limits or a lost acknowledgement.
An exception is not proof that a submitted model turn had no remote effect.
Reconcile against available provider evidence before deliberately resubmitting.

## Streaming and cancellation

Streams require `text/event-stream`. HTTP bytes are read incrementally and passed
to `plaino.streaming.iter_sse(chunks)`; UTF-8 decoding, SSE framing, frame limits
and `[DONE]` handling belong to that module. Each yielded object must have a
nonempty string `type`. Text, tool, usage and unfamiliar typed events retain
their original dictionaries and order. Nothing aggregates deltas or executes
tool calls.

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
There is no cross-thread cancellation of a blocking `next()` call; its socket
timeout bounds a stalled read. No provider cancellation endpoint is called.

## Verification scope

From the repository root, using an environment with pytest and the source tree
on `PYTHONPATH`:

```powershell
$env:PYTHONPATH = (Join-Path (Get-Location) 'src')
python -m pytest tests/test_responses.py -q
```

The tests use an explicit provider simulation on real ephemeral loopback HTTP
sockets. They verify headers, payloads, status/error handling, no redirects or
retries, incremental delivery, interruption and socket release. Streaming tests
inject a small parser boundary for their LF-delimited fixtures because the
separately owned `plaino.streaming` module is absent from this candidate's base.
They do not establish the real parser's decoding, framing, limits or integration.
Combined client/parser verification remains required after that prerequisite
is available. No live-provider conformance, billing, remote cancellation or
tool-execution claim is made by these tests.
