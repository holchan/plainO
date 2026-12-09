from pathlib import Path
import json
import subprocess
import sys

import pytest

from plaino.streaming import (
    MAX_FRAME_BYTES,
    IncompleteSSEFrameError,
    SSEFrameTooLargeError,
    iter_sse,
)


def test_incremental_utf8_survives_splits_inside_multibyte_characters():
    chunks = (
        b'data: {"type":"response.output_text.delta","delta":"caf\xc3',
        b'\xa9 \xe2\x98',
        b'\x95"}\r',
        b'\n\r',
        b'\n',
    )

    assert list(iter_sse(chunks)) == [
        {"type": "response.output_text.delta", "delta": "café ☕"},
    ]


def test_comments_fields_multiline_data_and_crlf_and_lf_preserve_event_order():
    chunks = (
        b": keepalive\r\nevent: response.created\r\ndata: {\r\n",
        b'data: "type":"response.created"}\r\n\r\n',
        b'data: {"type":"response.function_call_arguments.delta","delta":"{\\"x\\":1}"}\n\n',
        b'data: {"type":"response.custom.telemetry","sequence_number":3,"opaque":{"n":0}}\n\n',
        b'data: {"type":"response.completed","response":{"usage":{"input_tokens":8,"output_tokens":2}}}\n\n',
    )

    assert list(iter_sse(chunks)) == [
        {"type": "response.created"},
        {"type": "response.function_call_arguments.delta", "delta": '{"x":1}'},
        {"type": "response.custom.telemetry", "sequence_number": 3, "opaque": {"n": 0}},
        {"type": "response.completed", "response": {"usage": {
            "input_tokens": 8, "output_tokens": 2,
        }}},
    ]


def test_provider_error_event_is_returned_as_an_event_without_rewriting_payload():
    error = {
        "type": "error",
        "code": "rate_limit_exceeded",
        "message": "Try again later",
        "param": None,
        "sequence_number": 42,
    }
    encoded = (
        b'data: {"type":"error","code":"rate_limit_exceeded",'
        b'"message":"Try again later","param":null,"sequence_number":42}\n\n'
    )

    assert list(iter_sse((encoded,))) == [error]


def test_large_valid_frame_is_delivered_without_a_small_line_limit():
    text_bytes = b"x" * (128 * 1024)
    wire_event = b'data: {"type":"response.output_text.delta","delta":"' + text_bytes + b'"}\n\n'

    events = list(iter_sse((wire_event[:17000], wire_event[17000:])))

    assert len(events) == 1
    assert events[0]["type"] == "response.output_text.delta"
    assert len(events[0]["delta"]) == 128 * 1024
    assert events[0]["delta"].encode("utf-8") == text_bytes


def test_frame_larger_than_the_documented_limit_fails_explicitly():
    oversized = b"data: " + (b"x" * MAX_FRAME_BYTES) + b"\n\n"

    with pytest.raises(SSEFrameTooLargeError, match="exceeds"):
        list(iter_sse((oversized,)))


def test_frame_exactly_at_the_documented_limit_is_accepted():
    prefix = b'data: {"type":"response.custom","padding":"'
    suffix = b'"}\n\n'
    padding_length = MAX_FRAME_BYTES - len(prefix) - len(suffix)
    frame = prefix + (b"p" * padding_length) + suffix

    events = list(iter_sse((frame,)))

    assert len(frame) == MAX_FRAME_BYTES
    assert events == [{"type": "response.custom", "padding": "p" * padding_length}]


def test_done_terminates_iteration_without_reading_later_chunks():
    later_chunks = []

    def chunks():
        yield b'data: {"type":"response.created"}\n\n'
        yield b"data: [DONE]\n\n"
        later_chunks.append(True)
        yield b'data: {"type":"response.completed"}\n\n'

    assert list(iter_sse(chunks())) == [{"type": "response.created"}]
    assert later_chunks == []


def test_complete_eof_after_event_delimiter_is_valid_and_incomplete_tails_fail():
    assert list(iter_sse((b'data: {"type":"response.created"}\n\n',))) == [
        {"type": "response.created"},
    ]
    for tail in (
        b'data: {"type":"response.created"}',
        b'data: {"type":"response.created"}\n',
        b": unfinished comment",
    ):
        with pytest.raises(IncompleteSSEFrameError, match="unterminated"):
            list(iter_sse((tail,)))


def test_malformed_utf8_json_and_non_object_payloads_are_rejected():
    with pytest.raises(ValueError, match="UTF-8"):
        list(iter_sse((b"data: \xff\n\n",)))
    with pytest.raises(ValueError, match="valid JSON"):
        list(iter_sse((b"data: {nope}\n\n",)))
    with pytest.raises(ValueError, match="JSON object"):
        list(iter_sse((b"data: [1,2]\n\n",)))


def test_utf8_bom_is_ignored_and_non_bytes_chunks_are_rejected():
    assert list(iter_sse((b'\xef\xbb\xbfdata: {"type":"response.created"}\n\n',))) == [
        {"type": "response.created"},
    ]
    with pytest.raises(TypeError, match="must be bytes"):
        list(iter_sse(("data: {}\n\n",)))


@pytest.mark.parametrize("ending", [b"\n\n", b"\r\n\r\n", b"\r\r"])
def test_valid_events_precede_later_utf8_failure_regardless_of_chunk_split(ending):
    wire = b'data: {"type":"response.created"}' + ending + b"data: \xff\n\n"

    for split in range(len(wire) + 1):
        events = iter_sse((wire[:split], b"", wire[split:]))
        assert next(events) == {"type": "response.created"}, split
        with pytest.raises(ValueError, match="UTF-8"):
            next(events)


@pytest.mark.parametrize("ending", [b"\n\n", b"\r\n\r\n", b"\r\r"])
def test_done_ignores_malformed_bytes_in_the_same_chunk(ending):
    wire = b"data: [DONE]" + ending + b"\xffdata: {not JSON}\n\n"

    for split in range(len(wire) + 1):
        assert list(iter_sse((wire[:split], wire[split:]))) == [], split


def test_every_byte_boundary_preserves_nested_values_and_transport_order():
    wire = (
        b'\xef\xbb\xbf: heartbeat\r\nevent: ignored\r\nid: 7\r\nretry: 50\r\n'
        b'data:{\r\ndata: "type":"response.output_text.delta",\r\n'
        b'data: "delta":"\xf0\x9f\x8c\x8d e\xcc\x81\\n", "opaque":[null,false,0,{"key":"  value  "}]}\r\n\r\n'
        b'data: {"type":"response.function_call_arguments.delta","delta":"{\\"x\\":1}"}\n\n'
        b'data: {"type":"response.completed","response":{"usage":{"output_tokens":2}}}\n\n'
        b'data: {"type":"error","code":"bad_request","message":"no","param":null}\r\r'
        b'data: [DONE]\n\n'
    )
    expected = [
        {"type": "response.output_text.delta", "delta": "\U0001f30d e\u0301\n",
         "opaque": [None, False, 0, {"key": "  value  "}]},
        {"type": "response.function_call_arguments.delta", "delta": '{"x":1}'},
        {"type": "response.completed", "response": {"usage": {"output_tokens": 2}}},
        {"type": "error", "code": "bad_request", "message": "no", "param": None},
    ]

    for split in range(len(wire) + 1):
        assert list(iter_sse((wire[:split], wire[split:]))) == expected, split
    assert list(iter_sse(bytes([byte]) for byte in wire)) == expected


def test_complete_event_is_available_before_requesting_another_chunk():
    requested = []

    def chunks():
        requested.append(1)
        yield b'data: {"delta":"first"}\n\n'
        requested.append(2)
        yield b'data: {"delta":"second"}\n\n'

    events = iter_sse(chunks())
    assert requested == []
    assert next(events) == {"delta": "first"}
    assert requested == [1]
    assert next(events) == {"delta": "second"}
    assert requested == [1, 2]
    with pytest.raises(StopIteration):
        next(events)


@pytest.mark.parametrize("tail", [
    b'data: {"delta":"unfinished"}',
    b'data: {"delta":"unfinished"}\n',
    b'data: [DONE]',
    b': unfinished comment',
    b'id: 1\n',
])
def test_incomplete_tail_is_reported_after_delivering_complete_events(tail):
    events = iter_sse((b'data: {"delta":"complete"}\n\n' + tail,))

    assert next(events) == {"delta": "complete"}
    with pytest.raises(IncompleteSSEFrameError, match="unterminated"):
        next(events)


def test_truncated_utf8_at_eof_is_not_silently_discarded():
    events = iter_sse((b'data: {"delta":"complete"}\n\ndata: "\xf0\x9f',))

    assert next(events) == {"delta": "complete"}
    with pytest.raises(ValueError, match="UTF-8"):
        next(events)


@pytest.mark.parametrize("constant", [b"NaN", b"Infinity", b"-Infinity"])
def test_nonstandard_json_constants_are_rejected(constant):
    with pytest.raises(ValueError, match="valid JSON"):
        list(iter_sse((b'data: {"usage":' + constant + b'}\n\n',)))


@pytest.mark.parametrize("number", [
    b"1e309", b"-1e309", b"1.7976931348623159e308",
    b"-1.7976931348623159e308",
])
@pytest.mark.parametrize("ending", [b"\n\n", b"\r\n\r\n", b"\r\r"])
def test_nested_float_overflow_fails_after_delivering_earlier_events(number, ending):
    wire = (
        b'data: {"type":"response.created"}' + ending
        + b'data: {"type":"response.custom.telemetry",'
        b'"opaque":{"measurements":[{"value":' + number + b'}]}}' + ending
    )

    for split in range(len(wire) + 1):
        events = iter_sse((wire[:split], wire[split:]))
        assert next(events) == {"type": "response.created"}, split
        with pytest.raises(ValueError, match="valid JSON"):
            next(events)


def test_finite_float_boundaries_preserve_values_and_support_strict_json():
    wire = (
        b'data: {"type":"response.custom.telemetry","opaque":{"measurements":['
        b'1.7976931348623157e308,-1.7976931348623157e308,'
        b'2.2250738585072014e-308,5e-324,-0.0,1.25]}}\n\n'
    )
    expected = {"type": "response.custom.telemetry", "opaque": {"measurements": [
        sys.float_info.max, -sys.float_info.max,
        sys.float_info.min, 5e-324, -0.0, 1.25,
    ]}}

    for chunks in ((wire,), (bytes([byte]) for byte in wire)):
        events = list(iter_sse(chunks))
        assert events == [expected]
        serialized = json.dumps(events[0], allow_nan=False)
        assert json.loads(serialized) == expected
        assert '-0.0' in serialized


def test_ignored_frames_and_empty_streams_yield_nothing():
    assert list(iter_sse(())) == []
    assert list(iter_sse((b"", b"\n\r\n: heartbeat\n\nevent: ping\nid: 2\n\n"))) == []


def test_frame_limit_counts_utf8_comments_and_crlf_delimiters_and_resets():
    prefix = b': comment\r\ndata: {"padding":"'
    suffix = b'"}\r\n\r\n'
    padding_bytes = MAX_FRAME_BYTES - len(prefix) - len(suffix)
    padding = (b"\xc3\xa9" * (padding_bytes // 2)) + b"p" * (padding_bytes % 2)
    frame = prefix + padding + suffix

    assert len(frame) == MAX_FRAME_BYTES
    assert list(iter_sse((frame + frame,))) == [
        {"padding": "\u00e9" * (padding_bytes // 2) + "p" * (padding_bytes % 2)},
    ] * 2
    with pytest.raises(SSEFrameTooLargeError, match="exceeds"):
        list(iter_sse((prefix + b"p" + padding + suffix,)))


def test_oversized_comment_is_rejected_before_requesting_more_input():
    def chunks():
        yield b":" + b"x" * MAX_FRAME_BYTES
        pytest.fail("the parser read beyond an oversized frame")

    with pytest.raises(SSEFrameTooLargeError, match="exceeds"):
        list(iter_sse(chunks()))


@pytest.mark.parametrize("prefix", [
    b"\xc2", b"\xe2", b"\xe2\x98", b"\xf0", b"\xf0\x9f", b"\xf0\x9f\x8c",
])
def test_oversized_pending_utf8_fails_before_transport_error_after_earlier_event(prefix):
    requested = []

    def chunks():
        yield b'data: {"delta":"complete"}\r\n\r\n' + b":" + b"x" * (MAX_FRAME_BYTES - 1)
        requested.append("prefix")
        yield prefix
        requested.append("transport error")
        raise OSError("transport disconnected")

    events = iter_sse(chunks())
    assert next(events) == {"delta": "complete"}
    assert requested == []
    with pytest.raises(SSEFrameTooLargeError, match="exceeds"):
        next(events)
    assert requested == ["prefix"]


@pytest.mark.parametrize("character", [b"\xc2\xa2", b"\xe2\x98\x95", b"\xf0\x9f\x8c\x8d"])
def test_pending_utf8_within_limit_completes_exact_size_comment_frame(character):
    frame_start = b":" + b"x" * (MAX_FRAME_BYTES - 1 - len(character) - 4)
    chunks = [frame_start]
    chunks.extend(bytes([byte]) for byte in character)
    chunks.extend([b"\r", b"\n", b"\r", b"\n", b'data: {"delta":"next"}\n\n'])

    assert len(frame_start) + len(character) + 4 == MAX_FRAME_BYTES
    assert list(iter_sse(chunks)) == [{"delta": "next"}]


def test_import_and_parsing_do_not_attempt_network_access():
    probe = """
import sys

def deny_network(event, args):
    if event.startswith("socket."):
        raise AssertionError("unexpected network access")

sys.addaudithook(deny_network)
sys.path.insert(0, sys.argv[1])
from plaino.streaming import iter_sse
assert list(iter_sse([b'data: {}\\n\\n'])) == [{}]
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", probe, str(Path(__file__).resolve().parents[1] / "src")],
        capture_output=True, text=True, timeout=15,
    )

    assert result.returncode == 0, result.stdout + result.stderr
