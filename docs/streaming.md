# Responses streaming

`plaino.streaming.iter_sse(chunks)` decodes an iterable of byte chunks from a
Responses API server-sent-events stream. It performs no network request and
requires no package beyond the Python standard library. Each yielded value is
the JSON object from one SSE `data` event. Objects, nested values, and delivery
order are preserved, including output text, function-call arguments, usage,
unknown event types, and provider `error` events. The caller owns transport,
turn lifecycle, and interpretation of those events.

The API is `iter_sse(chunks: Iterable[bytes]) -> Iterator[dict]`. It is lazy:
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

The parser accepts LF, CRLF and lone-CR line endings, and buffers UTF-8 sequences
split across chunks. SSE comment lines and fields other than `data` are ignored.
Multiple `data` lines in a frame are joined with a newline before JSON parsing.
A UTF-8 BOM at the beginning of the stream is ignored. A `[DONE]` data event
ends iteration and is not yielded; it indicates stream termination, not a
successful response. Events received before it remain yielded, and later chunks
are not requested. Trailing bytes in the chunk containing `[DONE]` are ignored,
including malformed UTF-8 or JSON. A lone CR is resolved on the next byte or
EOF so a split CRLF is counted as one line ending.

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
