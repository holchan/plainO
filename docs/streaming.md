# Responses streaming

`plaino.streaming.iter_sse(chunks)` decodes an iterable of byte chunks from a
Responses API server-sent-events stream. It performs no network request and
requires no package beyond the Python standard library. Each yielded value is
the JSON object from one SSE `data` event. Objects, nested values, and delivery
order are preserved, including output text, function-call arguments, usage,
unknown event types, and provider `error` events. The caller owns transport,
turn lifecycle, and interpretation of those events.

The API is `iter_sse(chunks: Iterable[bytes], *, close_chunks: bool = False,
cancellation: CancellationToken | None = None, max_stream_bytes: int | None = None)
-> Iterator[dict]`.
The keyword-only ownership option requires an actual bool;
other values raise `TypeError("close_chunks must be a bool")` immediately,
before acquiring or advancing the input. Valid construction is lazy:
the caller advances the iterator to request events, and completed events are
yielded before later frames are examined. Transport chunk boundaries do not
change which completed events precede a later frame's failure. Payload
preservation means decoded JSON values using Python integers and binary64
floats; decimal precision beyond binary64 is not retained. Original wire bytes,
JSON whitespace and SSE metadata are not returned. Retain transport bytes
separately if original wire evidence is needed.

```python
from plaino.streaming import iter_sse

wire_chunks = [
    b'data: {"type":"response.output_text.delta","delta":"Hello"}\r\n\r\n',
    b'data: {"type":"response.completed","response":{"usage":{"output_tokens":1}}}\n\n',
]

for event in iter_sse(wire_chunks):
    if event["type"] == "response.output_text.delta":
        print(event["delta"], end="", flush=True)
```

By default, the parser borrows its input reader. Neither exhaustion, `[DONE]`,
failure nor closing the parser closes that reader. The caller keeps ownership
and may deliberately consume remaining chunks after `[DONE]` or parser closure.
Only unrequested chunks remain available; the parser may already have read
trailing bytes in the current chunk.

```python
# The caller owns the file, including cleanup after parsing stops at DONE.
with open("response.sse", "rb") as reader:
    events = list(iter_sse(reader))
    remaining_bytes = reader.read()
```

Pass `close_chunks=True` to delegate synchronous reader cleanup. On first
advancement, the parser acquires `iter(chunks)` exactly once. It calls only that
iterator's optional `close()` once before EOF or `[DONE]` exhaustion, a parsing
or input failure, or an already-started parser's `close()` returns. A separate
iterable's own `close()` is never called. An iterator without `close` is supported.
An unstarted parser acquires and closes nothing, even if its `close()` is called.
Construction never performs transport work or a provider request.

Pass a `plaino.cancellation.CancellationToken` as `cancellation` to stop local
consumption cooperatively. Other values except `None` raise
`TypeError("cancellation must be a CancellationToken or None")` immediately,
before input acquisition. Valid construction performs no checkpoint, input
acquisition, cleanup or I/O. Closing an unstarted parser still acquires nothing.
An already-requested token raises `CancellationRequested` on first advancement,
with its exact `reason` and `turn_id`, before `iter(chunks)`; no reader has been
acquired to clean up.

Checkpoints run before and immediately after each reader pull, between decoding
segments of at most 4096 bytes, and before delivering an event or accepting EOF
or `[DONE]`. They also run while consuming complete comment-only and empty
frames, so waiting for the next data event does not hide a cancellation request.
A request observed after a pull prevents delivery of that chunk's terminal
event. Earlier events remain delivered once and unchanged; the parser pulls no
later chunks and produces no synthetic terminal event. Checkpoints cannot
preempt a blocking `next(chunks)` or `json.loads` call; the transport owner must
provide any stronger interruption mechanism.

```python
from plaino.cancellation import CancellationRequested, CancellationToken

cancel = CancellationToken(turn_id="local-stream")
with open("response.sse", "rb") as reader:
    events = iter_sse(reader, cancellation=cancel)
    try:
        first = next(events)
        cancel.request("enough local output")
        next(events)
    except CancellationRequested as error:
        assert error.reason == "enough local output"
        assert error.turn_id == "local-stream"
    finally:
        events.close()
```

After acquisition, cancellation follows the same reader ownership rules as
parsing failure: `close_chunks=True` closes exactly the acquired reader once
before the exception escapes. With `False`, the caller can continue reading
unrequested chunks. A cleanup failure is the cause of the primary
`CancellationRequested`; deferred cleanup is rejected and never executed or
retried. The parser never calls `mark_stopped`, closes the token, records remote
quiescence, dispatches tools or changes turn/effect records. Local parsing stop
does not establish remote cancellation or turn completion.

```python
from contextlib import closing

reader = open("response.sse", "rb")
# Start parsing deliberately. Ensure an early break also closes the parser.
with closing(iter_sse(reader, close_chunks=True)) as events:
    for event in events:
        print(event)
        break
# A started parser has synchronously closed reader; local resources are reusable.
assert reader.closed
```

Cleanup failures propagate instead of reporting successful release. When parsing
or input and cleanup both fail, the parsing/input exception remains primary and
its `__cause__` holds the cleanup exception. When closing a suspended parser,
a cleanup failure propagates from `events.close()` as well.

The acquired reader's `close()` must finish synchronously. A host can assign a
`functools.partial` subclass whose `__call__` completes release before returning,
even if its stored target is async. What matters is the call bound to the
instance, not what the class exposes. No forwarding function is needed. The host
owns that bridge; plainO never runs an event loop or awaits cleanup. An ordinary
partial of an async function still defers release and is rejected.

Recognizably async or generator close callables are rejected with
`TypeError("SSE chunk reader close must complete synchronously")` without running
their bodies. Returned awaitables, generators and async generators are also
rejected rather than treated as evidence of release. A returned fresh native
coroutine is closed without executing its body to avoid an unawaited-coroutine
warning; other returned deferred objects remain caller-owned. The parser does
not retry failed cleanup. Reader ownership does not transfer response, provider
request or turn lifecycle management to this parser.

The parser accepts LF, CRLF and lone-CR line endings, and buffers UTF-8 sequences
split across chunks. SSE comment lines and fields other than `data` are ignored.
Multiple `data` lines in a frame are joined with a newline before JSON parsing.
A UTF-8 BOM at the beginning of the stream is ignored. A `[DONE]` data event
ends iteration and is not yielded; it indicates stream termination, not a
successful response. Events received before it remain yielded, and later chunks
are not requested. Trailing bytes in the chunk containing `[DONE]` are ignored,
including malformed UTF-8 or JSON.

A CR ending a blank line completes the frame immediately if both CR and CRLF
fit the frame and stream byte limits. For example, `data: {}\r\r` yields `{}`
without waiting for another read or for the connection to close. If reading
continues, a following LF counts toward the stream total but belongs to that
same delimiter, not the next frame. If the CR uses the last allowed byte of
either budget, the parser waits for the next byte or EOF: LF makes the frame
over budget before delivery, while any other byte or EOF confirms a lone CR.
A single CR after a data line does not supply the required blank line.

Use `iter_sse(chunks, max_stream_bytes=8_388_608)` to limit the parser to
8 MiB across the whole stream, including heartbeat bytes between events.
This is an opt-in parser limit. `ResponsesClient.stream` and the CLI use the
default `None`, which leaves the cumulative size unlimited. Supply a
positive integer. Other types (including booleans) raise `TypeError` and zero
or negative integers raise `ValueError` before the parser acquires input.

The allowance counts raw bytes once, including the initial BOM, ignored fields,
comments, empty frames, line endings and incomplete UTF-8 sequences. It never
resets between events. An exact fit through the blank line after `[DONE]`
succeeds even if the same chunk contains more bytes. The first excess byte
before termination raises `SSEStreamTooLargeError` (a `ValueError`) without
another reader pull. Earlier events remain available as partial evidence and
the usual cancellation and reader ownership rules apply. The reader controls
chunk sizes and may already have fetched more bytes than the parser consumes.
This limit provides no timeout for a blocked reader or repeated empty chunks.

With the [Responses HTTP client](responses.md#streaming-and-cancellation),
set `max_stream_bytes` and pass the parser's `cancellation` token as
`stream_cancellation` on the client. Each stream counts SSE body bytes after
HTTP transfer decoding, not HTTP headers, chunk sizes or chunk separators.
Ignored heartbeats, split UTF-8 bytes and SSE line endings all count. An
allowance ending exactly after the terminal event's blank line suffices:
the client stops there without parsing any buffered tail. One byte short
raises `SSEStreamTooLargeError` before that event can be delivered. These
checks operate inside a single event pull, independently of turn event limits.

Each frame is limited to `plaino.streaming.MAX_FRAME_BYTES` (1 MiB, including
comments, ignored fields, the initial BOM, and all line endings through the
blank-line delimiter). The limit counts UTF-8 bytes, resets after each frame,
and also applies to frames without data. Bytes buffered as an incomplete UTF-8
sequence count toward the limit as soon as they arrive, before the character
can be decoded. `SSEFrameTooLargeError` reports an over-limit frame before
another input chunk is requested, including when that next read would fail.
The parser retains
one bounded frame and small decoding segments; the caller owns chunk sizes and
any collection of yielded events.
`IncompleteSSEFrameError` reports EOF with an unterminated frame: a complete
event must end in a blank line. Invalid UTF-8, malformed or non-object JSON,
and non-byte chunks also raise `ValueError` or `TypeError` with messages that do
not include the event payload. Duplicate JSON object members are rejected at
every nesting level, including objects inside arrays. Member names are compared
after JSON escape decoding, so `"type"` and `"\u0074ype"` are duplicates. Even
identical repeated values are rejected; names in separate objects may recur.
The ambiguous event is never yielded or rewritten by keeping its last member;
the parser raises `ValueError("SSE data event is not valid JSON")` without
including member names or values. Through `ResponsesClient.stream`, earlier
text remains delivered and this error releases the HTTP transport without
retrying or accepting a terminal completion.

JSON nesting can exhaust the local Python JSON decoder even when the frame is
below `MAX_FRAME_BYTES`. A decoder `RecursionError` becomes the same fixed
`ValueError("SSE data event is not valid JSON")`, with displayed exception context
suppressed and no payload in the diagnostic. Earlier events remain delivered
once; the rejected event and later terminal events are not yielded, and later
chunks are not requested. Through `ResponsesClient.stream`, HTTP resources are
released without retry and partial text remains available. The parser does not
change interpreter recursion settings or add a nesting cap to decodable JSON;
the decoder's allowance depends on the local runtime, not a provider-wide limit.

Decoded JSON strings and object keys must contain only Unicode scalar values,
including inside nested objects and arrays. Escaped lone high or low surrogates
raise `ValueError("SSE data event contains a lone surrogate")` before the event
is yielded; the diagnostic and exception chain omit keys and values. Scalar
validation uses an iterative traversal, so it adds no recursion-depth limit
to objects already accepted by the JSON decoder. Valid
escaped surrogate pairs, such as `"\ud83c\udf0d"` (U+1F30D), decode to their
supplementary characters. Ordinary Unicode, combining characters, empty strings,
control escapes and literal backslash-u text remain accepted. Validation covers
the outer event JSON only: a function-call `arguments` string is not parsed as
a second JSON document, and its separate message-argument validator still owns
that boundary.

Nonstandard JSON constants (`NaN`, `Infinity`,
`-Infinity`) and numbers that overflow to a non-finite float (such as `1e309`
or `-1e309`) are rejected, including inside nested objects and arrays. Finite
floats, including the binary64 maximum, subnormal values and signed zero, are
accepted; underflow follows Python float rounding. Empty streams and complete
comment-only frames yield no events. EOF after a delimited event is accepted
without `[DONE]`; EOF inside
a UTF-8 sequence fails rather than replacing or discarding text.

On failure, earlier complete events remain delivered once and unchanged, the
faulty event is not yielded, and iteration stops without requesting more input
or fabricating a terminal completion. This also applies to decoded surrogate
failures after partial text delivery through `ResponsesClient.stream`: HTTP
resources are released without retry. Keep the partial result and let the
transport/turn owner decide recovery; this parser does not resume a failed
iterator or replay events. Provider error objects are yielded unchanged;
the parser does not convert them into Python exceptions or decide whether to
retry or finish a turn.

The parser does not reconnect, retry, classify response status, estimate usage,
accumulate text, or dispatch tools. A stream ending without `[DONE]` or a
terminal Responses event is not itself evidence of successful completion.

From the repository root with `src` on the import path, run:

```text
python -m pytest tests/test_streaming.py -q
```
