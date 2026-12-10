"""Real loopback HTTP simulations; streaming tests inject a small SSE boundary.

The injected parser covers only these LF-delimited fixtures. It is not evidence
for the separate parser's UTF-8, framing, bounds or provider-error behavior.
"""

import copy
import json
import socket
import sys
import threading
import traceback
import types
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from plaino.responses import (
    ResponsesClient,
    ResponsesHTTPError,
    ResponsesProtocolError,
    ResponsesProviderError,
    ResponsesTransportError,
)


PAYLOAD = {
    "model": "explicit-test-model",
    "input": [{"role": "user", "content": "Compare café labels."}],
    "instructions": "Use only the supplied labels.",
    "tools": [{"type": "function", "name": "read_labels", "parameters": {"type": "object"}}],
    "reasoning": {"effort": "low"},
}
RESULT = {
    "id": "resp_test", "object": "response", "status": "completed",
    "model": "observed-provider-model",
    "output": [{"type": "function_call", "call_id": "call_test", "name": "read_labels", "arguments": "{}"}],
    "usage": {"input_tokens": 19, "output_tokens": 7},
}


@contextmanager
def provider(respond):
    """A deliberately simulated provider over a real, ephemeral loopback socket."""
    requests = []
    errors = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_POST(self):
            requests.append({
                "path": self.path,
                "headers": self.headers,
                "body": self.rfile.read(int(self.headers["Content-Length"])),
            })
            try:
                respond(self)
            except (BrokenPipeError, ConnectionResetError):
                pass  # Expected when the client interrupts a simulated provider.
            except BaseException as error:
                errors.append(error)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)
        assert not thread.is_alive()
        assert not errors, errors


def reply(handler, body, *, status=200, media_type="application/json", headers=None):
    handler.send_response(status)
    handler.send_header("Content-Type", media_type)
    handler.send_header("Content-Length", str(len(body)))
    for name, value in (headers or {}).items():
        handler.send_header(name, value)
    handler.end_headers()
    handler.wfile.write(body)
    handler.wfile.flush()


def json_reply(value):
    return lambda handler: reply(handler, json.dumps(value).encode("utf-8"))


def frame(value):
    return b"data: " + json.dumps(value, ensure_ascii=False).encode("utf-8") + b"\n\n"


@pytest.fixture
def parser_boundary(monkeypatch):
    """Isolate HTTP streaming tests; real parser integration lives in streaming_turn tests."""
    observed = []

    def iter_sse(chunks):
        pending = b""
        for chunk in chunks:
            observed.append(chunk)
            pending += chunk
            while b"\n\n" in pending:
                data, pending = pending.split(b"\n\n", 1)
                assert data.startswith(b"data: ")
                if data == b"data: [DONE]":
                    return
                yield json.loads(data[6:])
        if pending:
            raise ValueError("Injected parser: incomplete fixture frame")

    monkeypatch.setitem(sys.modules, "plaino.streaming", types.SimpleNamespace(iter_sse=iter_sse))
    return observed


@pytest.mark.parametrize("suffix,path", [("", "/responses"), ("/v1/", "/v1/responses"), ("/v1/responses", "/v1/responses")])
def test_create_posts_explicit_inputs_and_preserves_provider_output(suffix, path):
    payload = copy.deepcopy(PAYLOAD)
    payload["stream"] = True
    original = copy.deepcopy(payload)
    with provider(json_reply(RESULT)) as (base, requests):
        result = ResponsesClient(base + suffix, api_key="fake-loopback-key").create(payload)
        assert result == RESULT
        assert len(requests) == 1
        request = requests[0]
        assert request["path"] == path
        assert request["headers"]["Authorization"] == "Bearer fake-loopback-key"
        assert request["headers"]["Content-Type"] == "application/json"
        assert request["headers"]["Accept"] == "application/json"
        assert json.loads(request["body"]) == {**original, "stream": False}
        assert payload == original


def test_no_implicit_credentials_history_or_tools(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "fake-environment-key")
    with provider(json_reply(RESULT)) as (base, requests):
        client = ResponsesClient(base)
        client.create({"model": "one", "input": "First"})
        client.create({"model": "two", "input": []})
        assert [json.loads(request["body"]) for request in requests] == [
            {"model": "one", "input": "First", "stream": False},
            {"model": "two", "input": [], "stream": False},
        ]
        assert all("Authorization" not in request["headers"] for request in requests)


@pytest.mark.parametrize("status", [400, 401, 429, 500, 503])
def test_http_errors_retain_status_and_body_without_logging_credentials(status, capsys, caplog):
    body = b'{"error":{"message":"fake-secret-echo","code":"test_provider_error"}}'
    with provider(lambda handler: reply(handler, body, status=status)) as (base, requests):
        with pytest.raises(ResponsesHTTPError) as caught:
            ResponsesClient(base, api_key="fake-secret-echo").create(PAYLOAD)
        assert caught.value.status_code == status
        assert caught.value.body == body
        assert "fake-secret-echo" not in str(caught.value)
        assert "fake-secret-echo" not in repr(caught.value)
        assert len(requests) == 1
    assert capsys.readouterr() == ("", "")
    assert caplog.text == ""


def test_redirect_is_rejected_without_following_or_resending_credentials():
    with provider(json_reply(RESULT)) as (other, other_requests):
        with provider(lambda handler: reply(handler, b"", status=307, headers={"Location": other + "/responses"})) as (base, requests):
            with pytest.raises(ResponsesHTTPError) as caught:
                ResponsesClient(base, api_key="fake-private-key").create(PAYLOAD)
            assert caught.value.status_code == 307
            assert len(requests) == 1
            assert other_requests == []


@pytest.mark.parametrize("body,media_type", [
    (b"not JSON", "application/json"),
    (b"[]", "application/json"),
    (b'{"id":"x","status":"completed","output":[],"usage":NaN}', "application/json"),
    (b"\xff", "application/json"),
    (b"{}", "text/html"),
])
def test_invalid_wire_response_is_visible_without_retry(body, media_type):
    with provider(lambda handler: reply(handler, body, media_type=media_type)) as (base, requests):
        with pytest.raises(ResponsesProtocolError):
            ResponsesClient(base).create(PAYLOAD)
        assert len(requests) == 1


DIRECT_BODY_LIMIT = 8 * 1024 * 1024


def padded_response(size):
    value = {**RESULT, "provider_extra": "caf\u00e9-fake-body-secret"}
    raw = json.dumps(value, ensure_ascii=False).encode("utf-8")
    padding = size - len(raw)
    value["provider_extra"] += "x" * padding
    return json.dumps(value, ensure_ascii=False).encode("utf-8"), value


def direct_headers(handler, framing, size):
    handler.send_response(200)
    handler.send_header("Content-Type", "application/json")
    if framing == "length":
        handler.send_header("Content-Length", str(size))
    elif framing == "chunked":
        handler.send_header("Transfer-Encoding", "chunked")
        # Transfer-Encoding takes precedence: the byte budget cannot trust this.
        handler.send_header("Content-Length", "1")
    handler.end_headers()


def write_direct_body(handler, framing, body, *, terminal=True):
    if framing == "chunked":
        handler.wfile.write(f"{len(body):x}\r\n".encode("ascii"))
        handler.wfile.write(body + b"\r\n")
        if terminal:
            handler.wfile.write(b"0\r\n\r\n")
    else:
        handler.wfile.write(body)
    handler.wfile.flush()


def observe_disconnect(handler, disconnected):
    handler.connection.settimeout(3)
    try:
        if handler.rfile.read(1) == b"":
            disconnected.set()
    except ConnectionResetError:
        disconnected.set()
    finally:
        handler.close_connection = True


@pytest.mark.parametrize("framing", ["length", "eof", "chunked"])
@pytest.mark.parametrize("size", [DIRECT_BODY_LIMIT - 1, DIRECT_BODY_LIMIT])
def test_direct_body_byte_budget_accepts_finite_json_through_limit(framing, size):
    body, expected = padded_response(size)
    assert len(body) == size

    def respond(handler):
        direct_headers(handler, framing, len(body))
        write_direct_body(handler, framing, body)
        if framing == "eof":
            handler.close_connection = True

    with provider(respond) as (base, requests):
        assert ResponsesClient(base).create(PAYLOAD) == expected
        assert len(requests) == 1


@pytest.mark.parametrize("framing", ["length", "eof", "chunked"])
def test_direct_body_overflow_fails_before_eof_and_releases_socket(framing, capsys, caplog):
    body, _ = padded_response(DIRECT_BODY_LIMIT + 1)
    disconnected = threading.Event()
    api_key = "fake-key-secret"

    def respond(handler):
        # Leave the body unfinished so rejection must happen while reading.
        direct_headers(handler, framing, len(body) + 4096)
        write_direct_body(handler, framing, body, terminal=False)
        observe_disconnect(handler, disconnected)

    with provider(respond) as (base, requests):
        with pytest.raises(ResponsesProtocolError, match="byte limit") as caught:
            ResponsesClient(base, api_key=api_key, timeout=2).create(PAYLOAD)
        assert disconnected.wait(3), "Overflow must release the HTTP socket before EOF"
        assert len(requests) == 1
    diagnostic = "".join(traceback.format_exception(caught.value))
    assert "fake-key-secret" not in diagnostic
    assert "fake-body-secret" not in diagnostic
    assert "fake-body-secret" not in repr(caught.value)
    assert capsys.readouterr() == ("", "")
    assert caplog.text == ""


@pytest.mark.parametrize("chunk_size", [b"-1", b"-10;fake-body-secret=1"])
@pytest.mark.parametrize("completed_prefix", [False, True])
def test_negative_chunk_size_is_rejected_before_body_read_and_releases_socket(
    chunk_size, completed_prefix, capsys, caplog,
):
    disconnected = threading.Event()
    api_key = "fake-key-secret"

    def respond(handler):
        direct_headers(handler, "chunked", 0)
        if completed_prefix:
            # Even a complete JSON value cannot be returned before HTTP framing ends.
            write_direct_body(handler, "chunked", json.dumps(RESULT).encode("utf-8"), terminal=False)
        handler.wfile.write(chunk_size + b"\r\n")
        handler.wfile.flush()
        # Supply neither chunk data nor EOF: a negative size must be rejected
        # before stdlib HTTPResponse can interpret it as an unbounded read(-1).
        observe_disconnect(handler, disconnected)

    with provider(respond) as (base, requests):
        with pytest.raises(ResponsesProtocolError, match="chunk") as caught:
            ResponsesClient(base, api_key=api_key, timeout=0.75).create(PAYLOAD)
        assert disconnected.wait(3), "Malformed framing must release the HTTP socket before EOF"
        assert len(requests) == 1
    diagnostic = "".join(traceback.format_exception(caught.value))
    assert "fake-key-secret" not in diagnostic
    assert "fake-body-secret" not in diagnostic
    assert "fake-body-secret" not in repr(caught.value)
    assert capsys.readouterr() == ("", "")
    assert caplog.text == ""


@pytest.mark.parametrize("members", [
    '"status":"queued","status":"completed"',
    '"provider_extra":{"fake-body-secret":1,"fake-body-secret":2}',
    '"provider_extra":[{"nested":{"a":1,"a":2}}]',
    r'"provider_extra":{"name":1,"na\u006de":2}',
    r'"provider_extra":{"\u0061":1,"a":2}',
    '"provider_extra":1e400',
    '"provider_extra":[{"value":-1e400}]',
    '"provider_extra":NaN',
    '"provider_extra":Infinity',
    '"provider_extra":-Infinity',
])
def test_ambiguous_direct_json_never_returns_completion_and_releases_socket(members, capsys, caplog):
    body = ('{"id":"resp_test","status":"completed","output":[], '
            '"diagnostic":"fake-body-secret",' + members + '}').encode("utf-8")
    disconnected = threading.Event()
    api_key = "fake-key-secret"

    def respond(handler):
        reply(handler, body)
        observe_disconnect(handler, disconnected)

    with provider(respond) as (base, requests):
        with pytest.raises(ResponsesProtocolError) as caught:
            ResponsesClient(base, api_key=api_key).create(PAYLOAD)
        assert disconnected.wait(3), "Rejected JSON must release the HTTP socket"
        assert len(requests) == 1
    diagnostic = "".join(traceback.format_exception(caught.value))
    assert "fake-key-secret" not in diagnostic
    assert "fake-body-secret" not in diagnostic
    assert "fake-body-secret" not in repr(caught.value)
    assert capsys.readouterr() == ("", "")
    assert caplog.text == ""


def test_direct_json_preserves_finite_numbers_and_distinct_provider_members():
    body = (r'{"id":"resp_test","status":"completed","output":[],'
            r'"provider_extra":{"a":1,"A":2,"caf\u00e9":3,'
            r'"values":[1.7976931348623157e308,-1e308,1e-300,0.0,12345678901234567890]}}')
    expected = {
        "id": "resp_test", "status": "completed", "output": [],
        "provider_extra": {"a": 1, "A": 2, "caf\u00e9": 3, "values": [
            1.7976931348623157e308, -1e308, 1e-300, 0.0, 12345678901234567890,
        ]},
    }
    with provider(lambda handler: reply(handler, body.encode("utf-8"))) as (base, requests):
        assert ResponsesClient(base).create(PAYLOAD) == expected
        assert len(requests) == 1


@pytest.mark.parametrize("change", [{"id": ""}, {"status": "invented"}, {"status": None}, {"output": {}}])
def test_invalid_response_shape_and_status_are_rejected(change):
    with provider(json_reply({**RESULT, **change})) as (base, requests):
        with pytest.raises(ResponsesProtocolError):
            ResponsesClient(base).create(PAYLOAD)
        assert len(requests) == 1


@pytest.mark.parametrize("status", ["failed", "cancelled"])
def test_provider_failure_preserves_raw_response(status):
    result = {**RESULT, "status": status, "error": {"code": "test_failure", "message": "Provider detail"}}
    with provider(json_reply(result)) as (base, requests):
        with pytest.raises(ResponsesProviderError) as caught:
            ResponsesClient(base).create(PAYLOAD)
        assert caught.value.response == result
        assert len(requests) == 1


@pytest.mark.parametrize("status", ["incomplete", "queued", "in_progress"])
def test_valid_noncompleted_status_is_preserved_for_caller(status):
    result = {**RESULT, "status": status, "incomplete_details": {"reason": "max_output_tokens"}}
    with provider(json_reply(result)) as (base, _):
        assert ResponsesClient(base).create(PAYLOAD) == result


@pytest.mark.parametrize("payload", [
    {}, {"input": "Hello"}, {"model": "", "input": "Hello"}, {"model": "x"},
    {"model": "x", "input": None}, {**PAYLOAD, "instructions": []},
    {**PAYLOAD, "tools": {}}, {**PAYLOAD, "tools": ["tool"]},
    {**PAYLOAD, "temperature": float("nan")}, {**PAYLOAD, "extra": object()},
])
def test_invalid_payload_does_not_submit_a_turn(payload):
    with provider(json_reply(RESULT)) as (base, requests):
        with pytest.raises(ValueError):
            ResponsesClient(base).create(payload)
        assert requests == []


@pytest.mark.parametrize("kwargs", [
    {"base_url": "file:///tmp/provider"}, {"base_url": "http://user:password@localhost"},
    {"base_url": "http://localhost/?key=private"}, {"base_url": "http://localhost/#fragment"},
    {"base_url": "http://localhost/\r\nInjected: yes"}, {"base_url": "http://localhost:bad"},
    {"api_key": "bad\r\nHeader: value"}, {"timeout": 0}, {"timeout": float("inf")},
])
def test_invalid_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        ResponsesClient(**{"base_url": "http://127.0.0.1:1", **kwargs})


def test_connection_refusal_is_a_transport_error():
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        with pytest.raises(ResponsesTransportError, match="unknown"):
            ResponsesClient(f"http://127.0.0.1:{reservation.getsockname()[1]}").create(PAYLOAD)


@pytest.mark.parametrize("body", [
    b'{"id":',
    b'{"id":"resp_test","status":"completed","output":[]}',
])
def test_lost_response_after_submission_is_not_retried(body):
    def interrupt(handler):
        handler.send_response(200)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", "500")
        handler.end_headers()
        handler.wfile.write(body)
        handler.wfile.flush()
        handler.connection.shutdown(socket.SHUT_RDWR)
        handler.close_connection = True

    with provider(interrupt) as (base, requests):
        with pytest.raises(ResponsesTransportError, match="unknown"):
            ResponsesClient(base).create(PAYLOAD)
        assert len(requests) == 1


def test_stream_preserves_order_tool_usage_and_unknown_events_with_injected_parser(parser_boundary):
    events = [
        {"type": "response.created", "response": {"id": "resp_test", "status": "in_progress"}},
        {"type": "response.output_text.delta", "delta": "café"},
        {"type": "response.function_call_arguments.delta", "item_id": "tool_test", "delta": "{}"},
        {"type": "future.provider.telemetry", "observed": 7},
        {"type": "response.completed", "response": RESULT},
    ]
    wire = b"".join(frame(event) for event in events) + b"data: [DONE]\n\n"
    payload = copy.deepcopy(PAYLOAD)
    with provider(lambda handler: reply(handler, wire, media_type="text/event-stream; charset=utf-8")) as (base, requests):
        assert list(ResponsesClient(base).stream(payload)) == events
        assert len(requests) == 1
        assert json.loads(requests[0]["body"]) == {**PAYLOAD, "stream": True}
        assert requests[0]["headers"]["Accept"] == "text/event-stream"
        assert b"".join(parser_boundary).startswith(b"".join(frame(event) for event in events))
        assert payload == PAYLOAD


def test_stream_is_lazy_and_close_before_iteration_does_not_send():
    with provider(json_reply(RESULT)) as (base, requests):
        events = ResponsesClient(base).stream(PAYLOAD)
        assert requests == []
        events.close()
        assert requests == []


def test_stream_yields_before_eof_and_close_releases_socket_with_injected_parser(parser_boundary):
    disconnected = threading.Event()
    first = {"type": "response.output_text.delta", "delta": "First chunk"}

    def hold_stream(handler):
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.end_headers()
        handler.wfile.write(frame(first))
        handler.wfile.flush()
        handler.connection.settimeout(3)
        if handler.rfile.read(1) == b"":
            disconnected.set()
        handler.close_connection = True

    with provider(hold_stream) as (base, requests):
        events = ResponsesClient(base).stream(PAYLOAD)
        assert next(events) == first
        events.close()
        assert disconnected.wait(3), "Closing the iterator must close its HTTP socket"
        assert list(events) == []
        assert len(requests) == 1


def test_timeout_after_stream_submission_is_not_retried_with_injected_parser(parser_boundary):
    release = threading.Event()

    def stall(handler):
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.end_headers()
        handler.wfile.flush()
        release.wait(3)
        handler.close_connection = True

    with provider(stall) as (base, requests):
        try:
            with pytest.raises(ResponsesTransportError, match="unknown"):
                list(ResponsesClient(base, timeout=0.1).stream(PAYLOAD))
            assert len(requests) == 1
        finally:
            release.set()


@pytest.mark.parametrize("wire,exception", [
    (b"data: [DONE]\n\n", ResponsesProtocolError),
    (frame({"type": "response.output_text.delta", "delta": "Partial"}), ResponsesProtocolError),
    (frame({"unexpected": True}), ResponsesProtocolError),
    (b"data: {", ValueError),
    (frame({"type": "response.completed", "response": {**RESULT, "status": "incomplete"}}), ResponsesProtocolError),
])
def test_unfinished_or_invalid_stream_is_visible_with_injected_parser(parser_boundary, wire, exception):
    with provider(lambda handler: reply(handler, wire, media_type="text/event-stream")) as (base, requests):
        with pytest.raises(exception):
            list(ResponsesClient(base).stream(PAYLOAD))
        assert len(requests) == 1


@pytest.mark.parametrize("kind", ["error", "response.failed", "response.cancelled"])
def test_stream_provider_errors_preserve_event_with_injected_parser(parser_boundary, kind):
    event = {"type": kind, "error": {"message": "Provider detail"}}
    with provider(lambda handler: reply(handler, frame(event), media_type="text/event-stream")) as (base, requests):
        with pytest.raises(ResponsesProviderError) as caught:
            list(ResponsesClient(base).stream(PAYLOAD))
        assert caught.value.event == event
        assert "Provider detail" not in str(caught.value)
        assert len(requests) == 1


def test_stream_incomplete_is_preserved_with_injected_parser(parser_boundary):
    event = {"type": "response.incomplete", "response": {**RESULT, "status": "incomplete"}}
    with provider(lambda handler: reply(handler, frame(event), media_type="text/event-stream")) as (base, _):
        assert list(ResponsesClient(base).stream(PAYLOAD)) == [event]


@pytest.mark.parametrize("status,media_type,error", [
    (429, "application/json", ResponsesHTTPError),
    (200, "application/json", ResponsesProtocolError),
])
def test_stream_validates_http_boundary_before_parser(parser_boundary, status, media_type, error):
    with provider(lambda handler: reply(handler, b"{}", status=status, media_type=media_type)) as (base, requests):
        with pytest.raises(error):
            list(ResponsesClient(base).stream(PAYLOAD))
        assert parser_boundary == []
        assert len(requests) == 1
