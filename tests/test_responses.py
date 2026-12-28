"""Real loopback HTTP simulations with real and explicitly injected SSE parsers.

The injected parser covers only its LF-delimited fixtures. It is not evidence
for the separate parser's UTF-8, framing, bounds or provider-error behavior.
"""

import copy
import http.client
import io
import json
from pathlib import Path
import socket
import sqlite3
import subprocess
import sys
import threading
import traceback
import types
from contextlib import closing, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import product

import pytest

from plaino.cancellation import CancellationRequested, CancellationToken
from plaino.responses import (
    MAX_TRAILER_BYTES,
    MAX_TRAILER_FIELDS,
    _ResponsesHTTPResponse,
    ResponsesClient,
    ResponsesHTTPError,
    ResponsesProtocolError,
    ResponsesProviderError,
    ResponsesTransportError,
)
from plaino.streaming import SSEStreamTooLargeError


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
def provider(respond, *, traffic=None):
    """A deliberately simulated provider over a real, ephemeral loopback socket."""
    requests = []
    errors = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def setup(self):
            if traffic is not None:
                traffic["connections"] += 1
            super().setup()

        def log_message(self, *args):
            pass

        def do_POST(self):
            if traffic is not None:
                traffic["posts"] += 1
            self.handle_request()

        def do_GET(self):
            self.handle_request()

        def handle_request(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            if traffic is not None:
                traffic["bodies"].append(body)
            requests.append({
                "method": self.command,
                "path": self.path,
                "request_line": self.raw_requestline,
                "headers": self.headers,
                "body": body,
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


@pytest.mark.parametrize("suffix", ["", "/v1/", "/v1/responses/"])
@pytest.mark.parametrize("identity,segment", [
    ("resp_known", "resp_known"),
    ("resp/a?b#c%2F \u00e9\U0001f680", "resp%2Fa%3Fb%23c%252F%20%C3%A9%F0%9F%9A%80"),
    ("..", "%2E%2E"),
])
def test_retrieve_gets_one_encoded_identity_without_submission(suffix, identity, segment):
    expected = {**RESULT, "id": identity}
    disconnected = threading.Event()

    def respond(handler):
        json_reply(expected)(handler)
        observe_disconnect(handler, disconnected)

    with provider(respond) as (base, requests):
        client = ResponsesClient(base + suffix, api_key="fake-inspection-key", timeout=3)
        assert requests == []
        assert client.retrieve(identity) == expected
        assert disconnected.wait(3)
        request, = requests
        collection = "/responses" if not suffix else "/v1/responses"
        assert request["method"] == "GET"
        assert request["path"] == collection + "/" + segment
        assert request["request_line"] == f"GET {collection}/{segment} HTTP/1.1\r\n".encode("ascii")
        assert request["headers"]["Authorization"] == "Bearer fake-inspection-key"
        assert request["headers"]["Accept"] == "application/json"
        assert "Content-Length" not in request["headers"]
        assert "Transfer-Encoding" not in request["headers"]
        assert "Content-Type" not in request["headers"]
        assert request["body"] == b""


@pytest.mark.parametrize("identity", [None, 7, True, b"resp_known", [], "", " \t\n", "resp_\ud800", "\udfff"])
def test_retrieve_invalid_identity_rejects_before_connection(identity, endpoint_transport_guard):
    client = ResponsesClient("https://provider.example/v1")
    with pytest.raises(ValueError, match="response_id must be a nonblank Unicode scalar string"):
        client.retrieve(identity)
    assert endpoint_transport_guard == {
        "connections": 0, "dns": 0, "sockets": 0, "posts": 0, "bodies": [],
    }


@pytest.mark.parametrize("status", ["queued", "in_progress", "incomplete", "failed", "cancelled"])
def test_retrieve_preserves_noncompleted_status_evidence(status):
    expected = {**RESULT, "status": status, "output": [], "error": None,
                "provider_detail": {"literal": "caf\u00e9", "reason": "retained"}}
    with provider(json_reply(expected)) as (base, requests):
        assert ResponsesClient(base).retrieve("resp_test") == expected
        request, = requests
        assert request["method"] == "GET"
        assert "Authorization" not in request["headers"]


def test_interrupted_stream_inspection_preserves_durable_unknown_until_caller_reconciles(tmp_path):
    from plaino.governing_state import GoverningStore
    from plaino.grant_store import GrantStore
    from plaino.providers import ProviderCapabilities, ResponsesProvider
    from plaino.store import TurnStore
    from plaino.streaming_store import DurableStreamingTurnError, DurableStreamingTurnRunner
    from plaino.tool_permissions import PermissionProposal, grant_permission

    created = {"type": "response.created", "response": {"id": "resp_known", "status": "in_progress"}}
    delta = {"type": "response.output_text.delta", "item_id": "msg-1", "output_index": 0,
             "content_index": 0, "delta": "Partial evidence"}
    partial = frame(created) + frame(delta)
    pending = {**RESULT, "id": "resp_known", "status": "in_progress", "output": []}
    completed = {**RESULT, "id": "resp_known", "output": [
        {"type": "message", "role": "assistant", "status": "completed", "content": [
            {"type": "output_text", "text": "Exact recovered caf\u00e9 answer."}]}]}
    observations = iter((pending, completed))

    def interrupted_or_readback(handler):
        if handler.command == "POST":
            # Announce more bytes than arrive, retaining the ID and prefix.
            handler.send_response(200)
            handler.send_header("Content-Type", "text/event-stream")
            handler.send_header("Content-Length", str(len(partial) + 100))
            handler.end_headers()
            handler.wfile.write(partial)
            handler.wfile.flush()
            handler.close_connection = True
        else:
            json_reply(next(observations))(handler)

    state, governing, grants = (tmp_path / name for name in ("turns.sqlite", "governing.sqlite", "grants.sqlite"))
    rules = GoverningStore(governing)
    assert rules.load("project").revision == 0
    permissions = GrantStore(grants)
    permissions.create(grant_permission(
        PermissionProposal("s", "send_message", "external"), source="user",
        user_event_id="user-1", grant_id="grant-1", now=100, expires_at=200))

    def persisted():
        snapshots = []
        for path in (state, governing, grants):
            with closing(sqlite3.connect(path)) as db, db:
                snapshots.append(tuple(db.iterdump()))
        return snapshots

    with provider(interrupted_or_readback) as (base, requests):
        with TurnStore(state) as store:
            store.create_session("s")
            runner = DurableStreamingTurnRunner(ResponsesClient(base, timeout=3), store)
            with pytest.raises(DurableStreamingTurnError):
                runner.run("s", "Recover this answer", model="explicit-model")
            retained = runner.recover("s")
            assert retained[0]["status"] == "needs_reconciliation"
            evidence = next(e["tool_call"]["arguments"]["observation"]
                            for e in retained[0]["effects"] if e["tool_call"]["type"] == "stream_evidence")
            assert evidence["response_id"] == "resp_known"
            assert evidence["raw_evidence"] == [created, delta]
            assert any(e["status"] == "unknown" for e in retained[0]["effects"])
            assert store.messages("s") == []
        before = persisted()
        client = ResponsesClient(base, timeout=3)  # Deliberately fresh after interruption.
        adapter = ResponsesProvider(client, capabilities=ProviderCapabilities(outcome_inspection=True),
                                    inspect=client.retrieve)
        assert len(requests) == 1
        first = adapter.inspect_response("resp_known")
        assert first == pending and first["status"] == "in_progress"
        assert [r["method"] for r in requests] == ["POST", "GET"]
        assert persisted() == before
        assert adapter.inspect_response("resp_known") == completed
        assert first == pending  # Later observation does not rewrite earlier evidence.
        assert persisted() == before
        with TurnStore(state) as store:
            runner = DurableStreamingTurnRunner(client, store)
            assert runner.recover("s") == retained
            assert store.messages("s") == []
            with pytest.raises(DurableStreamingTurnError, match="needs_reconciliation"):
                runner.run("s", "Do not replay")
        assert [r["method"] for r in requests] == ["POST", "GET", "GET"]
        assert [r["path"] for r in requests] == ["/responses", "/responses/resp_known", "/responses/resp_known"]


@pytest.mark.parametrize("body,media_type,error", [
    (json.dumps({**RESULT, "id": "resp_other"}).encode(), "application/json", ResponsesProtocolError),
    (b'{"error":{"message":"fake-provider-secret"}}', "application/json", ResponsesProviderError),
    (json.dumps({**RESULT, "status": "failed", "error": {"code": "failed"}}).encode(),
     "application/json", ResponsesProviderError),
    (b"not JSON", "application/json", ResponsesProtocolError),
    (b"\xff", "application/json", ResponsesProtocolError),
    (b"[]", "application/json", ResponsesProtocolError),
    (b'{"id":"resp_test","status":"completed","output":[],"x":1,"x":2}',
     "application/json", ResponsesProtocolError),
    (b'{"id":"resp_test","status":"completed","output":[],"x":1e400}',
     "application/json", ResponsesProtocolError),
    (b'{"id":"resp_test","status":"completed","output":[],"x":NaN}',
     "application/json", ResponsesProtocolError),
    (b'{"id":"resp_test","status":"cancelled","output":[],"x":"\\ud800"}',
     "application/json", ResponsesProtocolError),
    (b'{"id":"resp_test","status":"unknown","output":[]}', "application/json", ResponsesProtocolError),
    (b'{"id":"resp_test","status":"failed","output":null}', "application/json", ResponsesProtocolError),
    (b"{}", "text/html", ResponsesProtocolError),
])
def test_retrieve_invalid_response_releases_socket_without_partial_observation(body, media_type, error):
    disconnected = threading.Event()

    def respond(handler):
        reply(handler, body, media_type=media_type)
        observe_disconnect(handler, disconnected)

    with provider(respond) as (base, requests):
        result = None
        with pytest.raises(error) as caught:
            result = ResponsesClient(base, timeout=3).retrieve("resp_test")
        assert result is None
        if error is ResponsesProviderError:
            assert caught.value.response == json.loads(body)
        assert disconnected.wait(3)
        assert [r["method"] for r in requests] == ["GET"]


@pytest.mark.parametrize("status", [404, 410, 429, 503, 307])
def test_retrieve_http_error_does_not_retry_or_follow_redirect(status):
    body = b'{"error":{"message":"Unavailable response"}}'
    disconnected = threading.Event()
    with provider(json_reply(RESULT)) as (other, other_requests):
        def respond(handler):
            reply(handler, body, status=status, headers={"Location": other + "/responses"})
            observe_disconnect(handler, disconnected)

        with provider(respond) as (base, requests):
            with pytest.raises(ResponsesHTTPError) as caught:
                ResponsesClient(base, api_key="fake-key", timeout=3).retrieve("resp_test")
            assert (caught.value.status_code, caught.value.body) == (status, body)
            assert disconnected.wait(3)
            assert [r["method"] for r in requests] == ["GET"]
            assert other_requests == []


@pytest.mark.parametrize("framing", ["length", "chunked", "eof"])
def test_retrieve_accepts_exact_body_budget_and_rejects_overflow_before_eof(framing):
    exact, expected = padded_response(DIRECT_BODY_LIMIT)
    overflowing, _ = padded_response(DIRECT_BODY_LIMIT + 1)
    for body, overflow in ((exact, False), (overflowing, True)):
        disconnected = threading.Event()

        def respond(handler):
            direct_headers(handler, framing, len(body) + (100 if overflow else 0))
            write_direct_body(handler, framing, body, terminal=not overflow)
            if framing == "eof" and not overflow:
                handler.close_connection = True
            else:
                observe_disconnect(handler, disconnected)

        with provider(respond) as (base, requests):
            client = ResponsesClient(base, timeout=3)
            if overflow:
                with pytest.raises(ResponsesProtocolError, match="byte limit"):
                    client.retrieve("resp_test")
            else:
                assert client.retrieve("resp_test") == expected
            if framing != "eof" or overflow:
                assert disconnected.wait(3)
            assert [r["method"] for r in requests] == ["GET"]


def test_retrieve_rejects_consumed_invalid_or_interrupted_framing(subtests):
    body = json.dumps(RESULT).encode()
    chunk = f"{len(body):x}\r\n".encode() + body
    cases = [
        ("length", body, len(body) + 1, ResponsesTransportError),
        ("chunked", chunk + b"\r\n", None, ResponsesTransportError),
        ("chunked", chunk + b"\r\n0\r\n", None, ResponsesTransportError),
        ("chunked", chunk + b"\r\n0\r\nX: value\n", None, ResponsesProtocolError),
        ("chunked", chunk + b"\r\n0\n", None, ResponsesProtocolError),
        ("chunked", chunk + b"XX", None, ResponsesProtocolError),
        ("chunked", b"+0\r\n", None, ResponsesProtocolError),
        ("chunked", chunk + b"\r\n0\r\n" + b"X: a\r\n" * 101, None, ResponsesProtocolError),
    ]
    for framing, wire, size, error in cases:
        with subtests.test(framing=framing, wire=wire[-40:]):
            disconnected = threading.Event()

            def respond(handler):
                direct_headers(handler, framing, size)
                handler.wfile.write(wire)
                handler.wfile.flush()
                if error is ResponsesTransportError:
                    handler.close_connection = True
                else:
                    # Invalid complete framing must fail without a later EOF.
                    observe_disconnect(handler, disconnected)

            with provider(respond) as (base, requests):
                with pytest.raises(error):
                    ResponsesClient(base, timeout=3).retrieve("resp_test")
                if error is ResponsesProtocolError:
                    assert disconnected.wait(3)
                assert [r["method"] for r in requests] == ["GET"]


def test_installed_wheel_inspects_known_outcome_outside_checkout(tmp_path):
    root = Path(__file__).resolve().parents[1]
    wheels, target = tmp_path / "wheels", tmp_path / "installed"

    def run(*args):
        result = subprocess.run([sys.executable, "-B", *map(str, args)], cwd=tmp_path,
                                capture_output=True, text=True, encoding="utf-8", timeout=120)
        assert result.returncode == 0, result.stdout + result.stderr
        return result.stdout

    run("-m", "pip", "wheel", "--no-cache-dir", "--no-index", "--no-deps", "--no-build-isolation",
        "--wheel-dir", wheels, root)
    wheel, = wheels.glob("*.whl")
    run("-m", "pip", "install", "--no-cache-dir", "--no-index", "--no-deps", "--target", target, wheel)
    probe = r'''
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import plaino.responses as responses
from plaino.providers import ProviderCapabilities, ResponsesProvider
assert Path(responses.__file__).resolve().is_relative_to(Path(sys.argv[1]))
assert not Path.cwd().is_relative_to(Path(sys.argv[3]))
client = responses.ResponsesClient(sys.argv[2], api_key="fake-wheel-key", timeout=3)
provider = ResponsesProvider(client, capabilities=ProviderCapabilities(outcome_inspection=True),
                             inspect=client.retrieve)
print(json.dumps(provider.inspect_response("resp_test")))
'''
    with provider(json_reply(RESULT)) as (base, requests):
        assert json.loads(run("-I", "-S", "-c", probe, target, base, root)) == RESULT
        request, = requests
        assert request["method"] == "GET"
        assert request["path"] == "/responses/resp_test"
        assert request["body"] == b""
        assert request["headers"]["Authorization"] == "Bearer fake-wheel-key"


def test_installed_cli_stops_at_http_stream_budget(tmp_path):
    root = Path(__file__).resolve().parents[1]
    wheels, target = tmp_path / "wheels", tmp_path / "installed"
    pip = [sys.executable, "-B", "-m", "pip"]
    flags = ["--no-cache-dir", "--no-index", "--no-deps"]
    subprocess.run([*pip, "wheel", *flags, "--no-build-isolation", "--wheel-dir", wheels, root],
                   cwd=tmp_path, check=True, timeout=120)
    wheel, = wheels.glob("*.whl")
    subprocess.run([*pip, "install", *flags, "--target", target, wheel],
                   cwd=tmp_path, check=True, timeout=120)
    state = tmp_path / "budget.sqlite"
    delta = {"type": "response.output_text.delta", "item_id": "msg-1", "output_index": 0,
             "content_index": 0, "delta": "Hold"}
    stream_sent = threading.Event()
    disconnected = threading.Event()

    def hold_open(handler):
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.end_headers()
        handler.wfile.write(frame(delta) + b": heartbeat\r\n\r\n" * 50)
        stream_sent.set()
        observe_disconnect(handler, disconnected)

    probe = r'''
import os, sys
from functools import partial
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from plaino import cli
from plaino.responses import ResponsesClient
from plaino.session import TurnRunner
from plaino.store import TurnStore
from plaino.tools import ToolRegistry
assert Path(cli.__file__).resolve().is_relative_to(Path(sys.argv[1]))
os.environ["PLAINO_TEST_KEY"] = "fake-budget-key"

def components(state):
    assert state
    return partial(ResponsesClient, max_stream_bytes=512), ToolRegistry, TurnRunner, TurnStore

code = cli.main(["--model", "local-test", "--base-url", sys.argv[2], "--timeout", "10",
                 "--api-key-env", "PLAINO_TEST_KEY", "--durable-stream", "--state", sys.argv[3],
                 sys.argv[4]], components=components)
sys.stdin.read()
raise SystemExit(code)
'''

    def invoke(prompt):
        command = [sys.executable, "-I", "-S", "-B", "-W", "error", "-c", probe,
                   target, base + "/budget/v1", state, prompt]
        with subprocess.Popen(command, cwd=tmp_path, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True, encoding="utf-8") as process:
            sent = stream_sent.wait(15)
            released = disconnected.wait(5) and process.poll() is None
            try:
                stdout, stderr = process.communicate(input="", timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.communicate()
                raise
            sys.stdout.write(stdout)
            sys.stderr.write(stderr)
            assert process.returncode == 1, stderr
            assert sent, "peer must send the over-budget stream before checking socket release"
            assert released, "peer must observe socket release before the CLI process exits"
            return stdout, stderr

    def retained():
        with closing(sqlite3.connect(state)) as database:
            assert database.execute("SELECT count(*) FROM messages").fetchone() == (0,)
            return [(json.loads(call), result) for call, result in database.execute(
                "SELECT tool_call_json, result_json FROM effects ORDER BY rowid")]

    with provider(hold_open) as (base, requests):
        stdout, stderr = invoke("Start")
        assert stdout == "Hold"
        assert "displayed text is partial" in stderr
        effects = retained()
        assert sorted(call["type"] for call, result in effects if result is None) == [
            "model_request", "stream_publication"]
        observation, = [call["arguments"]["observation"] for call, result in effects
                        if call["type"] == "stream_evidence" and result is not None]
        assert observation["status"] == "failed"
        assert observation["raw_evidence"] == [delta]
        assert observation["terminal_status"] is None
        stdout, stderr = invoke("Continue")
        assert stdout == "" and "retained outcomes require inspection; no work sent" in stderr
        assert retained() == effects
        request, = requests
        assert (request["method"], request["path"]) == ("POST", "/budget/v1/responses")
        assert json.loads(request["body"])["stream"] is True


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
    except (ConnectionResetError, ConnectionAbortedError):
        # Windows may report an abort when close leaves provider bytes unread.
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


@pytest.mark.parametrize("body", [
    br'{"id":"private-value-\ud800","status":"completed","output":[]}',
    br'{"id":"private-value-\udfff","status":"completed","output":[]}',
    br'{"id":"r","status":"completed","output":[{"type":"message","content":[{"type":"output_text","text":"private-value-\udbff"}]}]}',
    br'{"id":"r","status":"completed","output":[{"type":"message","content":[{"type":"output_text","text":"private-value-\udc00"}]}]}',
    br'{"id":"r","status":"incomplete","output":[],"private-extension":{"nested":{"value":"private-value-\ud800"}}}',
    br'{"id":"r","status":"queued","output":[],"private-extension":[[null,{"nested":["private-value-\udfff"]}]]}',
    br'{"id":"r","status":"in_progress","output":[],"private-key-\ud800":0}',
    br'{"id":"r","status":"completed","output":[],"private-extension":[{"private-key-\udfff":"private-value"}]}',
    br'{"id":"r","status":"completed","output":[],"private-extension":"private-value-\ud800\udbff"}',
    br'{"id":"r","status":"completed","output":[],"private-extension":"private-value-\udc00\udfff"}',
    br'{"id":"r","status":"completed","output":[],"private-extension":"private-value-\udc00\ud800"}',
    br'{"id":"r","status":"completed","output":[],"private-extension":"private-value-\ud83d\ude80\ud800"}',
    br'{"id":"r","status":"completed","output":[],"private-extension":"private-value-\ud800\ud83d\ude80"}',
    br'{"id":"r","status":"completed","output":[],"private-extension":"private-value-\ud800\u0061"}',
    br'{"id":"r","status":"failed","output":[],"private-extension":{"nested":"private-value-\ud800"}}',
    br'{"id":"r","status":"cancelled","output":[],"error":{"message":"private-value-\udfff"}}',
    br'{"error":{"private-key-\ud800":"private-value"}}',
    br'{"error":{"message":"private-value-\ud800"}}',
    br'{"id":"r","status":"private-value-\ud800","output":[]}',
    br'["private-value-\udfff"]',
], ids=[
    "id-high", "id-low", "text-high", "text-low", "nested-extension",
    "nested-array", "root-key", "nested-key", "high-high", "low-low",
    "low-high", "pair-high", "high-pair", "high-scalar", "failed-extension",
    "cancelled-error", "error-key-before-envelope", "error-value-before-envelope",
    "status-before-envelope", "nonobject-before-envelope",
])
def test_direct_lone_surrogates_reject_before_envelope_without_disclosure(
    body, capsys, caplog,
):
    disconnected = threading.Event()
    api_key = "fake-private-credential"
    published = []

    def respond(handler):
        reply(handler, body)
        observe_disconnect(handler, disconnected)

    with provider(respond) as (base, requests):
        with pytest.raises(ResponsesProtocolError) as caught:
            published.append(ResponsesClient(base, api_key=api_key).create(PAYLOAD))
        assert str(caught.value) == "Expected a UTF-8 JSON response"
        assert disconnected.wait(3), "Rejected strings must release the HTTP socket"
        assert len(requests) == 1
    assert published == []
    diagnostic = "".join(traceback.format_exception(caught.value)) + repr(caught.value)
    for private in (body.decode("ascii"), "private-value", "private-extension",
                    "private-key", api_key):
        assert private not in diagnostic
    assert capsys.readouterr() == ("", "")
    assert caplog.text == ""


@pytest.mark.parametrize("outcome", [
    "completed", "incomplete", "queued", "in_progress", "failed", "cancelled", "error",
])
def test_direct_scalar_strings_preserve_exact_meanings_and_provider_evidence(outcome):
    status = "completed" if outcome == "error" else outcome
    body = (br'{"id":"resp_\ud83d\ude80","status":"' + status.encode("ascii") +
            br'","output":[{"type":"message","content":[{"type":"output_text",'
            br'"text":"\ud83d\ude80\ud834\udd1e"}]},{"type":"function_call",'
            br'"arguments":"{\"unparsed\":\"\\ud800\"}"}],'
            br'"private-extension":{"\ud834\udd1e":["","e\u0301","\\ud800",'
            br'"\u0000\b\f\n\r\t","' + b'caf\xc3\xa9 \xe9\x9b\xaa' + br'"]},'
            br'"error":' + (br'{"message":"\ud83d\ude80"}' if outcome == "error" else b'null') + b'}')
    expected = {
        "id": "resp_\U0001f680", "status": status,
        "output": [
            {"type": "message", "content": [{"type": "output_text", "text": "\U0001f680\U0001d11e"}]},
            {"type": "function_call", "arguments": r'{"unparsed":"\ud800"}'},
        ],
        "private-extension": {"\U0001d11e": ["", "e\u0301", r"\ud800", "\x00\b\f\n\r\t", "caf\u00e9 \u96ea"]},
        "error": {"message": "\U0001f680"} if outcome == "error" else None,
    }
    with provider(lambda handler: reply(handler, body)) as (base, requests):
        client = ResponsesClient(base)
        if outcome in ("failed", "cancelled", "error"):
            with pytest.raises(ResponsesProviderError) as caught:
                client.create(PAYLOAD)
            assert caught.value.response == expected
        else:
            assert client.create(PAYLOAD) == expected
        assert len(requests) == 1


def test_deep_direct_json_fails_through_protocol_boundary_and_releases_socket(capsys, caplog):
    # The C JSON parser's stack limit can differ from Python's recursion limit.
    # Stay well inside the byte budget while exceeding either nesting limit.
    depth = 100_000
    body = (b'{"id":"r","status":"completed","output":[],"private-extension":' +
            b'[' * depth + b'"private-value"' + b']' * depth + b'}')
    disconnected = threading.Event()
    api_key = "fake-private-credential"

    def respond(handler):
        reply(handler, body)
        observe_disconnect(handler, disconnected)

    with provider(respond) as (base, requests):
        with pytest.raises(ResponsesProtocolError) as caught:
            ResponsesClient(base, api_key=api_key).create(PAYLOAD)
        assert str(caught.value) == "Expected a UTF-8 JSON response"
        assert disconnected.wait(3), "Excessive nesting must release the HTTP socket"
        assert len(requests) == 1
    diagnostic = "".join(traceback.format_exception(caught.value))
    for private in ("RecursionError", "private-extension", "private-value", api_key):
        assert private not in diagnostic
    assert capsys.readouterr() == ("", "")
    assert caplog.text == ""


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


@pytest.mark.parametrize("stream", [False, True], ids=["create", "stream"])
@pytest.mark.parametrize("key,collision", [
    (7349281, False), (True, False), (7349281.625, False), (None, False),
    (1, True),
], ids=["integer", "bool", "finite-float", "null", "coercion-collision"])
@pytest.mark.parametrize("location", ["root", "extension", "input", "schema", "arguments", "tuple"])
def test_nonstring_request_keys_reject_before_http_without_disclosure(
    stream, key, collision, location, capsys, caplog,
):
    payload = copy.deepcopy(PAYLOAD)
    payload["input"][0]["content"] = "private-input-content"
    rejected = {key: {"private-nested-marker": "private-object-content"}}
    if collision:
        rejected["1"] = "distinct-string-member"
    if location == "root":
        payload.update(rejected)
    elif location == "extension":
        payload["future_extension"] = {"nested": [rejected]}
    elif location == "input":
        payload["input"][0]["content"] = [{"extension": rejected}]
    elif location == "schema":
        payload["tools"][0]["parameters"]["properties"] = rejected
    elif location == "arguments":
        payload["input"].append({"type": "function_call", "arguments": rejected})
    else:
        payload["future_extension"] = ("accepted-sequence", {"nested": rejected})
    original = copy.deepcopy(payload)
    traffic = {"connections": 0, "posts": 0, "bodies": []}
    published = []
    terminal = {"type": "response.completed", "response": RESULT}
    respond = (lambda handler: reply(handler, frame(terminal), media_type="text/event-stream")) if stream else json_reply(RESULT)
    with provider(respond, traffic=traffic) as (base, requests):
        client = ResponsesClient(base, api_key="fake-private-credential")
        if stream:
            unstarted = client.stream(payload)
            unstarted.close()
            assert traffic == {"connections": 0, "posts": 0, "bodies": []}
            events = client.stream(payload)
        with pytest.raises(ValueError) as caught:
            if stream:
                published.append(next(events))
            else:
                published.append(client.create(payload))
        if stream:
            assert list(events) == []
        assert payload == original
    assert requests == []
    assert traffic == {"connections": 0, "posts": 0, "bodies": []}
    assert published == []
    diagnostic = "".join(traceback.format_exception(caught.value))
    # Format all chained messages without source lines that themselves contain
    # literals such as True, False or None unrelated to the rejected key.
    messages = "".join(traceback.format_exception(caught.value, limit=0))
    assert str(key) not in messages
    for private in ("private-nested-marker", "private-object-content",
                    "private-input-content", "fake-private-credential"):
        assert private not in diagnostic
    assert capsys.readouterr() == ("", "")
    assert caplog.text == ""


@pytest.mark.parametrize("stream", [False, True], ids=["create", "stream"])
def test_string_request_keys_and_shared_objects_remain_exact(stream):
    members = {"1": "integer-name", "true": "bool-name", "null": "null-name",
               "": "empty-name", "caf\u00e9": "unicode-name", "\u96ea": "snow-name"}
    payload = copy.deepcopy(PAYLOAD)
    payload["stream"] = not stream
    # Sharing is valid; only ancestor cycles are invalid. Tuples remain accepted.
    payload["future_extension"] = [members, {"reused": members}, tuple([members])]
    payload["input"].append({"arguments": dict(members)})
    payload["tools"][0]["parameters"]["properties"] = dict(members)
    original = copy.deepcopy(payload)
    expected = copy.deepcopy(original)
    expected["stream"] = stream
    expected["future_extension"][2] = [dict(members)]
    terminal = {"type": "response.completed", "response": RESULT}
    respond = (lambda handler: reply(handler, frame(terminal), media_type="text/event-stream")) if stream else json_reply(RESULT)
    with provider(respond) as (base, requests):
        client = ResponsesClient(base)
        if stream:
            assert list(client.stream(payload)) == [terminal]
        else:
            assert client.create(payload) == RESULT
        assert len(requests) == 1
        # Pair lists retain duplicate names if a serializer introduces any.
        assert json.loads(requests[0]["body"], object_pairs_hook=list) == json.loads(
            json.dumps(expected), object_pairs_hook=list,
        )
    assert payload == original
    assert payload["future_extension"][0] is members
    assert payload["future_extension"][1]["reused"] is members
    assert payload["future_extension"][2][0] is members


@pytest.mark.parametrize("stream", [False, True], ids=["create", "stream"])
@pytest.mark.parametrize("invalid", ["nan", "infinity", "unicode", "unsupported", "dict-cycle", "list-cycle"])
def test_request_value_failure_boundaries_remain_presubmission(stream, invalid, capsys, caplog):
    payload = copy.deepcopy(PAYLOAD)
    values = ["private-value-marker"]
    if invalid == "dict-cycle":
        values.append(payload)
    elif invalid == "list-cycle":
        values.append(values)
    else:
        values.append({"nan": float("nan"), "infinity": float("inf"),
                       "unicode": "\ud800", "unsupported": object()}[invalid])
    payload["extension"] = values
    with provider(json_reply(RESULT)) as (base, requests):
        client = ResponsesClient(base, api_key="fake-private-credential")
        with pytest.raises(ValueError) as caught:
            if stream:
                next(client.stream(payload))
            else:
                client.create(payload)
        assert requests == []
    assert payload["extension"] is values
    assert values[0] == "private-value-marker"
    if invalid == "dict-cycle":
        assert values[1] is payload
    elif invalid == "list-cycle":
        assert values[1] is values
    diagnostic = "".join(traceback.format_exception(caught.value))
    assert "RecursionError" not in diagnostic
    assert "private-value-marker" not in diagnostic
    assert "fake-private-credential" not in diagnostic
    assert capsys.readouterr() == ("", "")
    assert caplog.text == ""


@pytest.mark.parametrize("kwargs", [
    {"base_url": "file:///tmp/provider"}, {"base_url": "http://user:password@localhost"},
    {"base_url": "http://localhost/?key=private"}, {"base_url": "http://localhost/#fragment"},
    {"base_url": "http://localhost/\r\nInjected: yes"}, {"base_url": "http://localhost:bad"},
    {"api_key": "bad\r\nHeader: value"}, {"timeout": 0}, {"timeout": float("inf")},
])
def test_invalid_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        ResponsesClient(**{"base_url": "http://127.0.0.1:1", **kwargs})


@pytest.fixture
def endpoint_transport_guard(monkeypatch):
    """Observe HTTP construction/submission; forbid all DNS and socket access."""
    traffic = {"connections": 0, "dns": 0, "sockets": 0, "posts": 0, "bodies": []}
    initialize = http.client.HTTPConnection.__init__

    def connection_init(self, *args, **kwargs):
        traffic["connections"] += 1
        initialize(self, *args, **kwargs)

    def request(self, method, url, body=None, headers=None, **kwargs):
        if method == "POST":
            traffic["posts"] += 1
        traffic["bodies"].append(body)
        raise AssertionError("Unexpected HTTP submission")

    def forbid(boundary):
        def access(*args, **kwargs):
            traffic[boundary] += 1
            raise AssertionError("Unexpected network access")
        return access

    monkeypatch.setattr(http.client.HTTPConnection, "__init__", connection_init)
    monkeypatch.setattr(http.client.HTTPConnection, "request", request)
    for name in ("getaddrinfo", "gethostbyname", "gethostbyname_ex"):
        monkeypatch.setattr(socket, name, forbid("dns"))
    for name in ("socket", "create_connection"):
        monkeypatch.setattr(socket, name, forbid("sockets"))
    return traffic


@pytest.mark.parametrize("handling_exception", [False, True], ids=["normal", "caller-exception"])
@pytest.mark.parametrize("base_url", [
    pytest.param("http://fake-private-endpoint.invalid/private-path-\u00e9", id="raw-two-byte-path"),
    pytest.param("https://fake-private-endpoint.invalid/private-path-\U0001f680", id="raw-supplementary-path"),
    *[
        pytest.param(url, id=f"{location}-{name}")
        for name, text in [
            ("high-start", "\ud800"), ("high-end", "\udbff"),
            ("low-start", "\udc00"), ("low-end", "\udfff"),
            ("adjacent-pair", "\ud83d\ude80"), ("high-high", "\ud800\ud800"),
            ("low-low", "\udc00\udc00"), ("low-high", "\udc00\ud800"),
        ]
        for location, url in [
            ("host", f"http://fake-private-endpoint{text}.invalid/private-path"),
            ("path", f"https://fake-private-endpoint.invalid/private-path-{text}"),
        ]
    ],
    *[
        pytest.param(url, id=f"{location}-control-{code:02x}")
        for code in [*range(33), 127]
        for location, url in [
            ("host", f"https://fake-private-endpoint{chr(code)}.invalid/private-path"),
            ("path", f"http://fake-private-endpoint.invalid/private-path-{chr(code)}"),
        ]
    ],
    pytest.param("http://fake-private-endpoint.\u200d.invalid/private-path", id="idna-empty-label"),
    pytest.param("https://fake-private-endpoint.\ue000.invalid/private-path", id="idna-prohibited"),
    pytest.param("http://fake-private-endpoint." + "\u00e9" * 64 + ".invalid/private-path", id="idna-long-label"),
])
def test_unusable_endpoint_rejects_before_transport_without_disclosure(
    base_url, handling_exception, endpoint_transport_guard, capsys, caplog,
):
    assert_endpoint_rejection(
        base_url, "base_url must be an absolute HTTP(S) URL", handling_exception,
        endpoint_transport_guard, capsys, caplog,
    )


def assert_endpoint_rejection(base_url, message, handling_exception, traffic, capsys, caplog):
    api_key = "fake-private-credential"
    caller_detail = "fake-private-caller-detail"
    returned = []

    def construct():
        if handling_exception:
            try:
                raise RuntimeError(caller_detail)
            except RuntimeError:
                return ResponsesClient(base_url, api_key=api_key)
        return ResponsesClient(base_url, api_key=api_key)

    with pytest.raises(ValueError) as caught:
        returned.append(construct())
    assert type(caught.value) is ValueError
    assert str(caught.value) == message
    assert returned == []
    assert traffic == {"connections": 0, "dns": 0, "sockets": 0, "posts": 0, "bodies": []}
    diagnostic = str(caught.value) + repr(caught.value) + "".join(traceback.format_exception(caught.value))
    stdout, stderr = capsys.readouterr()
    for private in (base_url, "fake-private-endpoint", "private-path", api_key, caller_detail):
        assert private not in diagnostic + stdout + stderr + caplog.text
    assert (stdout, stderr) == ("", "")
    assert caplog.text == ""


@pytest.mark.parametrize("handling_exception", [False, True], ids=["normal", "caller-exception"])
@pytest.mark.parametrize("base_url,semantic_error", [
    ("file://fake-private-endpoint/private-path", True),
    ("http://fake-private-credential@fake-private-endpoint.invalid/private-path", True),
    ("http://fake-private-endpoint.invalid/private-path?fake-private-credential", True),
    ("http://fake-private-endpoint.invalid/private-path#fake-private-credential", True),
    ("http://fake-private-endpoint.invalid:private-path", False),
    ("http://fake-private-endpoint.invalid:65536/private-path", False),
    ("http://[fake-private-endpoint/private-path", False),
    ("http://fake-private-endpoint\uff0f.invalid/private-path", False),
])
def test_existing_endpoint_rejections_keep_categories_without_disclosure(
    base_url, semantic_error, handling_exception, endpoint_transport_guard, capsys, caplog,
):
    message = ("base_url must be HTTP(S), without credentials, query or fragment" if semantic_error
               else "base_url must be an absolute HTTP(S) URL")
    assert_endpoint_rejection(
        base_url, message, handling_exception, endpoint_transport_guard, capsys, caplog,
    )


@pytest.mark.parametrize("base_url", [
    "http://127.0.0.1:8080/v1", "https://[::1]:8443/v1/",
    "https://b\u00fccher.invalid/v1", "http://\u4f8b\u3048.\u30c6\u30b9\u30c8/v1",
    "http://" + "a" * 64 + ".invalid/v1",
])
def test_endpoint_construction_keeps_ip_idna_and_ascii_host_compatibility(base_url, endpoint_transport_guard):
    assert isinstance(ResponsesClient(base_url), ResponsesClient)
    assert endpoint_transport_guard == {"connections": 0, "dns": 0, "sockets": 0, "posts": 0, "bodies": []}


@pytest.mark.parametrize("stream", [False, True], ids=["create", "stream"])
@pytest.mark.parametrize("suffix,target", [
    ("", b"/responses"), ("/v1///", b"/v1/responses"),
    ("/v1/responses/", b"/v1/responses"),
    ("/caf%C3%A9/%F0%9F%9A%80/space%20here/percent%25/", b"/caf%C3%A9/%F0%9F%9A%80/space%20here/percent%25/responses"),
    ("/caf%c3%a9/%f0%9f%9a%80/%20/%25/responses", b"/caf%c3%a9/%f0%9f%9a%80/%20/%25/responses"),
])
def test_valid_endpoint_targets_reach_peer_exactly_and_release_resources(stream, suffix, target):
    disconnected = threading.Event()
    first = {"type": "response.output_text.delta", "delta": "caf\u00e9 \U0001f680"}
    terminal = {"type": "response.completed", "response": RESULT}
    payload = copy.deepcopy(PAYLOAD)
    original = copy.deepcopy(payload)

    def respond(handler):
        if stream:
            reply(handler, frame(first) + frame(terminal), media_type="text/event-stream")
        else:
            reply(handler, json.dumps(RESULT).encode("utf-8"))
        observe_disconnect(handler, disconnected)

    with provider(respond) as (base, requests):
        client = ResponsesClient(base + suffix)
        unstarted = client.stream(payload)
        unstarted.close()
        assert requests == []
        if stream:
            events = client.stream(payload)
            assert requests == []
            assert list(events) == [first, terminal]
            assert list(events) == []
        else:
            assert client.create(payload) == RESULT
        assert disconnected.wait(3), "Each invocation must release the peer socket"
        assert len(requests) == 1
        assert requests[0]["request_line"] == b"POST " + target + b" HTTP/1.1\r\n"
        assert requests[0]["path"].encode("ascii") == target
        assert json.loads(requests[0]["body"]) == {**original, "stream": stream}
        assert int(requests[0]["headers"]["Content-Length"]) == len(requests[0]["body"])
        assert requests[0]["headers"]["Accept"] == ("text/event-stream" if stream else "application/json")
    assert payload == original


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


def test_stream_controls_validate_without_opening_http(endpoint_transport_guard):
    class Integer(int):
        pass

    base = "http://127.0.0.1"
    for invalid in (False, True, "512", 1.0, Integer(1)):
        with pytest.raises(TypeError, match="max_stream_bytes"):
            ResponsesClient(base, max_stream_bytes=invalid)
    for invalid in (-1, 0):
        with pytest.raises(ValueError, match="max_stream_bytes"):
            ResponsesClient(base, max_stream_bytes=invalid)
    with pytest.raises(TypeError, match="stream_cancellation"):
        ResponsesClient(base, stream_cancellation=threading.Event())
    with pytest.raises(TypeError):
        ResponsesClient(base, None, 3, 512)
    token = CancellationToken(turn_id="local-turn")
    client = ResponsesClient(base, stream_cancellation=token)
    events = client.stream(PAYLOAD)
    token.request("stop before submission")
    client.stream(PAYLOAD).close()
    for stream in (events, client.stream(PAYLOAD)):
        with pytest.raises(CancellationRequested) as caught:
            next(stream)
        assert (caught.value.reason, caught.value.turn_id) == ("stop before submission", "local-turn")
    assert endpoint_transport_guard == {"connections": 0, "dns": 0, "sockets": 0, "posts": 0, "bodies": []}


def test_stream_controls_do_not_restrict_create_or_retrieve():
    token = CancellationToken()
    token.request()
    with provider(json_reply(RESULT)) as (base, requests):
        client = ResponsesClient(base, max_stream_bytes=1, stream_cancellation=token)
        assert client.create(PAYLOAD) == client.retrieve(RESULT["id"]) == RESULT
        assert [request["method"] for request in requests] == ["POST", "GET"]
        assert json.loads(requests[0]["body"]) == {**PAYLOAD, "stream": False}


def test_http_stream_budget_counts_only_consumed_sse_bytes(monkeypatch):
    delta = {"type": "response.output_text.delta", "delta": "caf\u00e9"}
    terminal = {"type": "response.completed", "response": RESULT}
    wire = b": heartbeat\r\n\r\n" * 40 + frame(delta) + frame(terminal).replace(b"\n", b"\r\n")
    split = wire.index(b"\xc3") + 1
    disconnected = threading.Event()
    closed = []
    close = _ResponsesHTTPResponse.close

    def record_close(response):
        closed.append(response)
        close(response)

    def respond(handler):
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.send_header("Transfer-Encoding", "chunked")
        handler.end_headers()
        write_direct_body(handler, "chunked", wire[:split], terminal=False)
        write_direct_body(handler, "chunked", wire[split:] + b"data: invalid\n\n", terminal=False)
        observe_disconnect(handler, disconnected)

    monkeypatch.setattr(_ResponsesHTTPResponse, "close", record_close)
    with provider(respond) as (base, requests):
        client = ResponsesClient(base, timeout=3, max_stream_bytes=len(wire),
                                 stream_cancellation=CancellationToken())
        for selected in (client, client, ResponsesClient(base, timeout=3)):
            assert list(selected.stream(PAYLOAD)) == [delta, terminal]
            assert disconnected.wait(3)
            disconnected.clear()
        short = ResponsesClient(base, timeout=3, max_stream_bytes=len(wire) - 1)
        events = short.stream(PAYLOAD)
        assert next(events) == delta
        with pytest.raises(SSEStreamTooLargeError):
            next(events)
        assert disconnected.wait(3)
        events.close()
        assert list(events) == []
        assert len(closed) == len(set(closed)) == len(requests) == 4
        assert all(response.closed for response in closed)
        assert all(json.loads(request["body"]) == {**PAYLOAD, "stream": True} for request in requests)


def test_stream_is_lazy_and_close_before_iteration_does_not_send():
    with provider(json_reply(RESULT)) as (base, requests):
        events = ResponsesClient(base).stream(PAYLOAD)
        assert requests == []
        events.close()
        assert requests == []


def assert_separator_diagnostic(error, capsys, caplog):
    assert type(error) is ResponsesProtocolError
    assert str(error) == "Invalid HTTP chunk-data separator"
    diagnostic = str(error) + repr(error) + "".join(traceback.format_exception(error))
    stdout, stderr = capsys.readouterr()
    for marker in ("fake-credential-marker", "fake-body-marker", "fake-adjacent-marker"):
        assert marker not in diagnostic + stdout + stderr + caplog.text
    assert (stdout, stderr) == ("", "")
    assert caplog.text == ""


@pytest.mark.parametrize("separator", [b"XX", b"\n\n", b"\rX"])
@pytest.mark.parametrize("operation,status", [("create", 200), ("create", 429), ("stream", 429)])
def test_malformed_separator_rejects_completed_direct_or_http_error_body(
    separator, operation, status, capsys, caplog,
):
    disconnected = threading.Event()
    body = b'{"id":"resp_test","status":"completed","output":[],"detail":"fake-body-marker"}'

    def respond(handler):
        handler.send_response(status)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Transfer-Encoding", "chunked")
        handler.end_headers()
        handler.wfile.write(
            f"{len(body):x};private=fake-adjacent-marker\r\n".encode("ascii")
            + body + separator + b"0;private=fake-adjacent-marker\r\n\r\n"
        )
        handler.wfile.flush()
        observe_disconnect(handler, disconnected)

    with provider(respond) as (base, requests):
        client = ResponsesClient(base, api_key="fake-credential-marker")
        with pytest.raises(ResponsesProtocolError) as caught:
            if operation == "stream":
                list(client.stream(PAYLOAD))
            else:
                client.create(PAYLOAD)
        assert disconnected.wait(3), "Reject framing and release the HTTP socket"
        assert len(requests) == 1
        assert json.loads(requests[0]["body"])["stream"] == (operation == "stream")
    assert_separator_diagnostic(caught.value, capsys, caplog)


@pytest.mark.parametrize("separator", [b"XX", b"\n\n", b"\rX"])
@pytest.mark.parametrize("first_kind", ["delta", "unknown"])
def test_stream_malformed_separator_retains_first_event_and_rejects_later_terminal(
    separator, first_kind, capsys, caplog,
):
    disconnected = threading.Event()
    # Wire fixtures and expected dictionaries are independent; use real iter_sse.
    if first_kind == "delta":
        first_wire = (
            'data: {"type":"response.output_text.delta","response_id":"resp_test",'
            '"item_id":"msg_test","output_index":0,"content_index":0,"delta":"caf\u00e9 \U0001f680"}\n\n'
        ).encode("utf-8")
        first = {"type": "response.output_text.delta", "response_id": "resp_test",
                 "item_id": "msg_test", "output_index": 0, "content_index": 0, "delta": "caf\u00e9 \U0001f680"}
    else:
        first_wire = b'data: {"type":"future.provider.telemetry","response_id":"resp_test","observed":7}\n\n'
        first = {"type": "future.provider.telemetry", "response_id": "resp_test", "observed": 7}
    terminal_wire = (
        'data: {"type":"response.completed","response":{"id":"resp_test",'
        '"status":"completed","output":[{"id":"msg_test","type":"message",'
        '"role":"assistant","status":"completed","content":[{"type":"output_text",'
        '"text":"caf\u00e9 \U0001f680","annotations":[]}]}],"detail":"fake-body-marker"}}\n\n'
    ).encode("utf-8")

    def respond(handler):
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.send_header("Transfer-Encoding", "chunked")
        handler.end_headers()
        handler.wfile.write(
            f"{len(first_wire):x};private=fake-adjacent-marker\r\n".encode("ascii")
            + first_wire + separator
            + f"{len(terminal_wire):x};private=fake-adjacent-marker\r\n".encode("ascii")
            + terminal_wire + b"\r\n0\r\n\r\n"
        )
        handler.wfile.flush()
        observe_disconnect(handler, disconnected)

    yielded = []
    with provider(respond) as (base, requests):
        events = ResponsesClient(base, api_key="fake-credential-marker").stream(PAYLOAD)
        with pytest.raises(ResponsesProtocolError) as caught:
            for event in events:
                yielded.append(event)
        assert yielded == [first]
        assert all(event["type"] != "response.completed" for event in yielded)
        assert list(events) == []
        assert disconnected.wait(3)
        assert len(requests) == 1
    assert_separator_diagnostic(caught.value, capsys, caplog)


@pytest.mark.parametrize("operation,status", [
    ("create", 200), ("create", 429), ("stream", 200), ("stream", 429),
])
def test_malformed_separator_rejects_before_next_size_or_eof(
    operation, status, capsys, caplog,
):
    disconnected = threading.Event()
    release = threading.Event()
    first = {"type": "future.provider.telemetry", "response_id": "resp_test", "observed": 7}
    body = (frame(first) if operation == "stream" and status == 200 else
            b'{"id":"resp_test","status":"completed","output":[],"detail":"fake-body-marker"}')

    def respond(handler):
        handler.send_response(status)
        handler.send_header("Content-Type", "text/event-stream" if status == 200 and operation == "stream" else "application/json")
        handler.send_header("Transfer-Encoding", "chunked")
        handler.end_headers()
        handler.wfile.write(
            f"{len(body):x};private=fake-adjacent-marker\r\n".encode("ascii") + body + b"XX"
        )
        handler.wfile.flush()
        # Withhold the next size line AND EOF until rejection and peer release.
        try:
            observe_disconnect(handler, disconnected)
        finally:
            release.wait(3)

    yielded = []
    with provider(respond) as (base, requests):
        try:
            client = ResponsesClient(base, api_key="fake-credential-marker", timeout=0.75)
            with pytest.raises(ResponsesProtocolError) as caught:
                if operation == "stream":
                    for event in client.stream(PAYLOAD):
                        yielded.append(event)
                else:
                    client.create(PAYLOAD)
            assert not release.is_set()
            assert disconnected.wait(3), "Reject the separator and release before any next size or EOF"
            assert yielded == ([first] if operation == "stream" and status == 200 else [])
            assert len(requests) == 1
        finally:
            release.set()
    assert_separator_diagnostic(caught.value, capsys, caplog)


@pytest.mark.parametrize("separator", [b"", b"\r", b"X"])
@pytest.mark.parametrize("operation,status", [
    ("create", 200), ("create", 429), ("stream", 200), ("stream", 429),
])
def test_truncated_chunk_separator_remains_transport_failure(separator, operation, status):
    first = {"type": "future.provider.telemetry", "response_id": "resp_test", "observed": 7}
    body = frame(first) if operation == "stream" and status == 200 else json.dumps(RESULT).encode("utf-8")

    def respond(handler):
        handler.send_response(status)
        handler.send_header("Content-Type", "text/event-stream" if operation == "stream" and status == 200 else "application/json")
        handler.send_header("Transfer-Encoding", "chunked")
        handler.end_headers()
        handler.wfile.write(f"{len(body):x}\r\n".encode("ascii") + body + separator)
        handler.wfile.flush()
        handler.close_connection = True

    yielded = []
    with provider(respond) as (base, requests):
        client = ResponsesClient(base)
        with pytest.raises(ResponsesTransportError, match="unknown"):
            if operation == "stream":
                for event in client.stream(PAYLOAD):
                    yielded.append(event)
            else:
                client.create(PAYLOAD)
        assert yielded == ([first] if operation == "stream" and status == 200 else [])
        assert len(requests) == 1


@pytest.mark.parametrize("status", ["completed", "incomplete", "close"])
@pytest.mark.parametrize("unfinished_chunk", [False, True])
def test_chunked_stream_stops_without_consuming_unused_separator(status, unfinished_chunk):
    disconnected = threading.Event()
    release = threading.Event()
    first = {"type": "future.provider.telemetry", "response_id": "resp_test", "observed": 7}
    terminal = {"type": "response." + status, "response": {"id": "resp_test", "status": status, "output": []}}
    body = frame(first) + (frame(terminal) if status != "close" else b"")

    def respond(handler):
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.send_header("Transfer-Encoding", "chunked")
        handler.end_headers()
        # A partial large chunk must deliver events incrementally; an exhausted
        # chunk must not validate unused framing after a terminal or early close.
        size = len(body) + (16 * 1024 * 1024 if unfinished_chunk else 0)
        handler.wfile.write(f"{size:x};extension=valid\r\n".encode("ascii") + body)
        if not unfinished_chunk:
            handler.wfile.write(b"XX-1\r\n")
        handler.wfile.flush()
        try:
            observe_disconnect(handler, disconnected)
        finally:
            release.wait(3)

    with provider(respond) as (base, requests):
        try:
            events = ResponsesClient(base, timeout=0.75).stream(PAYLOAD)
            assert next(events) == first
            if status == "close":
                events.close()
            else:
                assert next(events) == terminal
            assert list(events) == []
            assert disconnected.wait(3)
            assert not release.is_set()
            assert len(requests) == 1
        finally:
            release.set()


@pytest.mark.parametrize("trailers", [b"\r\n", b"X: y\r\nOther: value\r\n\r\n"])
@pytest.mark.parametrize("zero", [b"0\r\n", b"0;last=yes\r\n"])
def test_direct_chunk_extensions_preserve_unicode_result(trailers, zero):
    disconnected = threading.Event()
    expected = {"id": "resp_test", "status": "completed", "output": [], "detail": "caf\u00e9 \U0001f680"}
    body = '{"id":"resp_test","status":"completed","output":[],"detail":"caf\u00e9 \U0001f680"}'.encode("utf-8")
    split = body.index("\U0001f680".encode("utf-8")) + 1

    def respond(handler):
        direct_headers(handler, "chunked", 0)
        for part in (body[:split], body[split:]):
            handler.wfile.write(f'{len(part):x};name="valid extension"\r\n'.encode("ascii") + part + b"\r\n")
        handler.wfile.write(zero + trailers)
        handler.wfile.flush()
        observe_disconnect(handler, disconnected)

    with provider(respond) as (base, requests):
        assert ResponsesClient(base).create(PAYLOAD) == expected
        assert disconnected.wait(3)
        assert len(requests) == 1


PERMISSIVE_CHUNK_TOKENS = [
    b"+2", b"0_2", b" 2", b"2 ", b"\t2", b"2\t", b"2\v", b"2\f",
    b"2 ;private=fake-extension-marker", b"2\t;private=fake-extension-marker",
    b"+0", b"0_0",
]
INVALID_CHUNK_TOKENS = PERMISSIVE_CHUNK_TOKENS + [b"0x2", b"", b"g", b"\xa02"]
CHUNK_READ_PATHS = [("create", 200), ("create", 429), ("stream", 200), ("stream", 429)]


def assert_chunk_line_ending_diagnostic(error, capsys, caplog):
    assert type(error) is ResponsesProtocolError
    assert str(error) == "Invalid HTTP chunk-size line ending"
    assert error.args == ("Invalid HTTP chunk-size line ending",)
    diagnostic = str(error) + repr(error) + "".join(traceback.format_exception(error))
    stdout, stderr = capsys.readouterr()
    for marker in ("fake-credential-marker", "fake-body-marker", "fake-extension-marker"):
        assert marker not in diagnostic + stdout + stderr + caplog.text
    assert (stdout, stderr) == ("", "")
    assert caplog.text == ""


@pytest.mark.parametrize("zero", [False, True], ids=["positive", "zero"])
@pytest.mark.parametrize("extension", [b"", b";private=fake-extension-marker"])
def test_bare_lf_chunk_size_never_returns_otherwise_valid_direct_completion(
    zero, extension, capsys, caplog,
):
    disconnected = threading.Event()
    body = b'{"id":"r","status":"completed","output":[]}'
    payload = copy.deepcopy(PAYLOAD)
    original = copy.deepcopy(payload)

    def respond(handler):
        direct_headers(handler, "chunked", 0)
        if zero:
            wire = f"{len(body):x}\r\n".encode("ascii") + body + b"\r\n"
            wire += b"0" + extension + b"\n\r\n"
        else:
            wire = f"{len(body):x}".encode("ascii") + extension + b"\n"
            wire += body + b"\r\n0\r\n\r\n"
        handler.wfile.write(wire)
        handler.wfile.flush()
        observe_disconnect(handler, disconnected)

    published = []
    with provider(respond) as (base, requests):
        client = ResponsesClient(base, api_key="fake-credential-marker")
        with pytest.raises(ResponsesProtocolError) as caught:
            published.append(client.create(payload))
        assert published == []
        assert disconnected.wait(3), "Malformed size lines must release the HTTP socket"
        assert len(requests) == 1
        assert json.loads(requests[0]["body"]) == {**original, "stream": False}
        assert payload == original
    assert_chunk_line_ending_diagnostic(caught.value, capsys, caplog)


@pytest.mark.parametrize("operation,status", CHUNK_READ_PATHS)
@pytest.mark.parametrize("token", [b"2", b"0", b"+2", b"-1", b"nothex"])
@pytest.mark.parametrize("extension", [b"", b";private=fake-extension-marker"])
def test_bare_lf_size_rejects_before_data_trailers_or_eof(
    operation, status, token, extension, capsys, caplog,
):
    disconnected = threading.Event()
    release = threading.Event()
    payload = copy.deepcopy(PAYLOAD)
    original = copy.deepcopy(payload)

    def respond(handler):
        handler.send_response(status)
        handler.send_header("Content-Type", "text/event-stream" if operation == "stream" and status == 200 else "application/json")
        handler.send_header("Transfer-Encoding", "chunked")
        handler.end_headers()
        # A complete JSON/error body stays below both read budgets, so reads
        # must encounter the bad line even when the preceding data is valid.
        if operation != "stream" or status != 200:
            write_direct_body(handler, "chunked", b'{"id":"r","status":"completed","output":[],"detail":"fake-body-marker"}', terminal=False)
        handler.wfile.write(token + extension + b"\n")
        handler.wfile.flush()
        # Withhold data, trailers (including the zero-line blank line) and EOF
        # until the caller observes the fixed failure AND the peer sees release.
        try:
            observe_disconnect(handler, disconnected)
        finally:
            release.wait(3)

    published = []
    with provider(respond) as (base, requests):
        try:
            client = ResponsesClient(base, api_key="fake-credential-marker", timeout=0.75)
            with pytest.raises(ResponsesProtocolError) as caught:
                if operation == "stream":
                    for event in client.stream(payload):
                        published.append(event)
                else:
                    published.append(client.create(payload))
            assert disconnected.wait(3), "Reject and release before data, trailers or EOF"
            assert not release.is_set()
            assert published == []
            assert len(requests) == 1
            assert json.loads(requests[0]["body"]) == {**original, "stream": operation == "stream"}
            assert payload == original
        finally:
            release.set()
    assert_chunk_line_ending_diagnostic(caught.value, capsys, caplog)


@pytest.mark.parametrize("zero", [False, True], ids=["positive", "zero"])
@pytest.mark.parametrize("withhold_body", [False, True], ids=["available", "withheld"])
@pytest.mark.parametrize("extension", [b"", b";private=fake-extension-marker"])
def test_stream_bare_lf_size_retains_prefix_and_rejects_chunk_data(
    zero, withhold_body, extension, capsys, caplog,
):
    disconnected = threading.Event()
    release = threading.Event()
    # Specify wire and expected evidence independently; use the real iter_sse.
    created_wire = b'data: {"type":"response.created","response":{"id":"r","status":"in_progress","output":[]}}\n\n'
    delta_wire = 'data: {"type":"response.output_text.delta","delta":"caf\u00e9 \U0001f680"}\n\n'.encode("utf-8")
    prefix = [
        {"type": "response.created", "response": {"id": "r", "status": "in_progress", "output": []}},
        {"type": "response.output_text.delta", "delta": "caf\u00e9 \U0001f680"},
    ]
    original_prefix = copy.deepcopy(prefix)
    rejected_wire = (
        b'data: {"type":"response.output_text.delta","delta":"fake-body-marker"}\n\n'
        b'data: {"type":"response.completed","response":{"id":"r","status":"completed","output":[]}}\n\n'
    )
    payload = copy.deepcopy(PAYLOAD)
    original = copy.deepcopy(payload)

    def respond(handler):
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.send_header("Transfer-Encoding", "chunked")
        handler.end_headers()
        wire = b""
        for part in (created_wire, delta_wire):
            wire += f"{len(part):x}\r\n".encode("ascii") + part + b"\r\n"
        wire += (b"0" if zero else f"{len(rejected_wire):x}".encode("ascii")) + extension + b"\n"
        if not withhold_body:
            wire += b"\r\n" if zero else rejected_wire + b"\r\n0\r\n\r\n"
        handler.wfile.write(wire)
        handler.wfile.flush()
        try:
            observe_disconnect(handler, disconnected)
        finally:
            release.wait(3)

    yielded = []
    with provider(respond) as (base, requests):
        try:
            events = ResponsesClient(base, api_key="fake-credential-marker", timeout=0.75).stream(payload)
            # Caller-owned earlier events remain available after the failure.
            yielded.extend((next(events), next(events)))
            assert yielded == prefix
            earlier = tuple(yielded)
            with pytest.raises(ResponsesProtocolError) as caught:
                for event in events:
                    yielded.append(event)
            assert yielded == original_prefix
            assert all(actual is retained for actual, retained in zip(yielded, earlier))
            assert list(events) == []
            assert disconnected.wait(3)
            assert not release.is_set()
            assert len(requests) == 1
            assert json.loads(requests[0]["body"]) == {**original, "stream": True}
            assert payload == original
        finally:
            release.set()
    assert_chunk_line_ending_diagnostic(caught.value, capsys, caplog)


@pytest.mark.parametrize("stop", ["completed", "incomplete", "close"])
@pytest.mark.parametrize("zero", [False, True], ids=["positive", "zero"])
def test_stream_stops_before_unused_bare_lf_size_line(stop, zero):
    disconnected = threading.Event()
    release = threading.Event()
    first = {"type": "response.output_text.delta", "delta": "earlier evidence"}
    terminal = {"type": "response." + stop, "response": {"id": "r", "status": stop, "output": []}}
    body = frame(first) + (frame(terminal) if stop != "close" else b"")

    def respond(handler):
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.send_header("Transfer-Encoding", "chunked")
        handler.end_headers()
        wire = f"{len(body):x}\r\n".encode("ascii") + body + b"\r\n"
        handler.wfile.write(wire + (b"0\n" if zero else b"2\n"))
        handler.wfile.flush()
        try:
            observe_disconnect(handler, disconnected)
        finally:
            release.wait(3)

    with provider(respond) as (base, requests):
        try:
            events = ResponsesClient(base, timeout=0.75).stream(PAYLOAD)
            assert next(events) == first
            if stop == "close":
                events.close()
            else:
                assert next(events) == terminal
            assert list(events) == []
            assert disconnected.wait(3)
            assert not release.is_set()
            assert len(requests) == 1
        finally:
            release.set()


@pytest.mark.parametrize("ending", [b"\n", b"\r\n", b"\r"], ids=["lf", "crlf", "cr"])
def test_valid_http_chunks_keep_sse_line_endings_and_unicode(ending):
    disconnected = threading.Event()
    delta = 'data: {"type":"response.output_text.delta","delta":"caf\u00e9 \U0001f680"}'.encode("utf-8")
    terminal = b'data: {"type":"response.completed","response":{"id":"r","status":"completed","output":[]}}'
    # The comment also resolves the last lone CR without requiring HTTP EOF.
    body = delta + ending * 2 + terminal + ending * 2 + b":unused" + ending

    def respond(handler):
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.send_header("Transfer-Encoding", "chunked")
        handler.end_headers()
        # Send the finite fixture in one write: accepting the terminal can close
        # the socket before a later write of the HTTP terminator completes.
        handler.wfile.write(f"{len(body):x}\r\n".encode("ascii") + body + b"\r\n0\r\n\r\n")
        handler.wfile.flush()
        observe_disconnect(handler, disconnected)

    with provider(respond) as (base, requests):
        assert list(ResponsesClient(base).stream(PAYLOAD)) == [
            {"type": "response.output_text.delta", "delta": "caf\u00e9 \U0001f680"},
            {"type": "response.completed", "response": {"id": "r", "status": "completed", "output": []}},
        ]
        assert disconnected.wait(3)
        assert len(requests) == 1


def assert_chunk_token_diagnostic(error, capsys, caplog):
    assert type(error) is ResponsesProtocolError
    assert str(error) == "Invalid HTTP chunk size token"
    diagnostic = str(error) + repr(error) + "".join(traceback.format_exception(error))
    stdout, stderr = capsys.readouterr()
    for marker in ("fake-credential-marker", "fake-body-marker", "fake-extension-marker"):
        assert marker not in diagnostic + stdout + stderr + caplog.text
    assert (stdout, stderr) == ("", "")
    assert caplog.text == ""


def test_invalid_chunk_token_rejects_before_body_next_size_or_eof(subtests, capsys, caplog):
    for (operation, status), token in product(CHUNK_READ_PATHS, INVALID_CHUNK_TOKENS):
        with subtests.test(operation=operation, status=status, token=token):
            disconnected = threading.Event()
            release = threading.Event()

            def respond(handler):
                handler.send_response(status)
                handler.send_header("Content-Type", "text/event-stream" if operation == "stream" and status == 200 else "application/json")
                handler.send_header("Transfer-Encoding", "chunked")
                handler.end_headers()
                handler.wfile.write(token + b";private=fake-extension-marker\r\n")
                handler.wfile.flush()
                # The peer must observe release before supplying data, another size or EOF.
                try:
                    observe_disconnect(handler, disconnected)
                finally:
                    release.wait(3)

            yielded = []
            with provider(respond) as (base, requests):
                try:
                    client = ResponsesClient(base, api_key="fake-credential-marker", timeout=0.75)
                    with pytest.raises(ResponsesProtocolError) as caught:
                        if operation == "stream":
                            for event in client.stream(PAYLOAD):
                                yielded.append(event)
                        else:
                            client.create(PAYLOAD)
                    assert not release.is_set()
                    assert disconnected.wait(3), "Reject the token and release before body data or EOF"
                    assert yielded == []
                    assert len(requests) == 1  # One POST, no retry.
                    assert json.loads(requests[0]["body"])["stream"] == (operation == "stream")
                finally:
                    release.set()
            assert_chunk_token_diagnostic(caught.value, capsys, caplog)


def test_invalid_chunk_token_never_returns_otherwise_valid_direct_completion(subtests, capsys, caplog):
    for token in PERMISSIVE_CHUNK_TOKENS:
        with subtests.test(token=token):
            disconnected = threading.Event()
            api_key = "fake-credential-marker"
            body = b'{"id":"resp_test","status":"completed","output":[],"detail":"fake-body-marker"}'
            # Pin the permissive conversion responsible for the bug. In particular, +2
            # and 0_2 frame exactly two bytes, followed by valid chunks of the remainder.
            size = int(token.split(b";", 1)[0], 16)
            assert size in (0, 2)

            def respond(handler):
                direct_headers(handler, "chunked", 0)
                if size == 0:
                    wire = f"{len(body):x}\r\n".encode("ascii") + body + b"\r\n"
                    wire += token + b";private=fake-extension-marker\r\n\r\n"
                else:
                    wire = token + b";private=fake-extension-marker\r\n" + body[:2] + b"\r\n"
                    wire += f"{len(body) - 2:x}\r\n".encode("ascii") + body[2:] + b"\r\n0\r\n\r\n"
                # One write avoids racing later writes against the required early close.
                handler.wfile.write(wire)
                handler.wfile.flush()
                observe_disconnect(handler, disconnected)

            with provider(respond) as (base, requests):
                client = ResponsesClient(base, api_key=api_key, timeout=0.75)
                with pytest.raises(ResponsesProtocolError) as caught:
                    client.create(PAYLOAD)
                assert disconnected.wait(3)
                assert len(requests) == 1
            assert_chunk_token_diagnostic(caught.value, capsys, caplog)


def test_stream_invalid_chunk_token_retains_prefix_and_rejects_terminal(subtests, capsys, caplog):
    tokens = (b"+2", b"0_2", b"2 ;private=fake-extension-marker", b"+0", b"0_0")
    for withhold_body, token in product((False, True), tokens):
        with subtests.test(withhold_body=withhold_body, token=token):
            disconnected = threading.Event()
            release = threading.Event()
            created_wire = b'data: {"type":"response.created","response":{"id":"resp_test","status":"in_progress","output":[]}}\n\n'
            delta_wire = 'data: {"type":"response.output_text.delta","delta":"caf\u00e9 \U0001f680","output_index":0}\n\n'.encode("utf-8")
            prefix = [
                {"type": "response.created", "response": {"id": "resp_test", "status": "in_progress", "output": []}},
                {"type": "response.output_text.delta", "delta": "caf\u00e9 \U0001f680", "output_index": 0},
            ]
            terminal_wire = (
                b'data: {"type":"response.completed","response":{"id":"resp_test",'
                b'"status":"completed","output":[],"detail":"fake-body-marker"}}\n\n'
            )

            def respond(handler):
                handler.send_response(200)
                handler.send_header("Content-Type", "text/event-stream")
                handler.send_header("Transfer-Encoding", "chunked")
                handler.end_headers()
                wire = b""
                for part in (created_wire, delta_wire):
                    wire += f"{len(part):x}\r\n".encode("ascii") + part + b"\r\n"
                wire += token + b";private=fake-extension-marker\r\n"
                if not withhold_body:
                    if token in (b"+0", b"0_0"):
                        wire += b"\r\n" + terminal_wire
                    else:
                        wire += terminal_wire[:2] + b"\r\n"
                        wire += f"{len(terminal_wire) - 2:x}\r\n".encode("ascii") + terminal_wire[2:] + b"\r\n0\r\n\r\n"
                handler.wfile.write(wire)
                handler.wfile.flush()
                try:
                    observe_disconnect(handler, disconnected)
                finally:
                    release.wait(3)

            yielded = []
            with provider(respond) as (base, requests):
                try:
                    events = ResponsesClient(base, api_key="fake-credential-marker", timeout=0.75).stream(PAYLOAD)
                    with pytest.raises(ResponsesProtocolError) as caught:
                        for event in events:
                            yielded.append(event)
                    assert yielded == prefix
                    assert list(events) == []
                    assert disconnected.wait(3)
                    assert not release.is_set()
                    assert len(requests) == 1
                finally:
                    release.set()
            assert_chunk_token_diagnostic(caught.value, capsys, caplog)


def test_mixed_case_chunk_tokens_leading_zeroes_and_extensions_remain_valid(subtests):
    for operation, status in CHUNK_READ_PATHS:
        with subtests.test(operation=operation, status=status):
            expected = {"id": "resp_test", "status": "completed", "output": [], "detail": "caf\u00e9 \U0001f680" + "x" * 400}
            terminal = {"type": "response.completed", "response": expected}
            body = frame(terminal) if operation == "stream" and status == 200 else json.dumps(expected, ensure_ascii=False).encode("utf-8")
            assert len(body) > 0xAB

            def respond(handler):
                handler.send_response(status)
                handler.send_header("Content-Type", "text/event-stream" if operation == "stream" and status == 200 else "application/json")
                handler.send_header("Transfer-Encoding", "chunked")
                handler.end_headers()
                # CRLF remains valid when its bytes span socket writes.
                handler.wfile.write(b'000aB;name="valid extension"\r')
                handler.wfile.flush()
                handler.wfile.write(
                    b'\n' + body[:0xAB] + b"\r\n"
                    + f"000{len(body) - 0xAB:X};rest=yes\r\n".encode("ascii") + body[0xAB:]
                    + b"\r\n0000;last=yes\r\n\r\n"
                )
                handler.wfile.flush()

            with provider(respond) as (base, requests):
                client = ResponsesClient(base)
                if status != 200:
                    with pytest.raises(ResponsesHTTPError) as caught:
                        if operation == "stream":
                            list(client.stream(PAYLOAD))
                        else:
                            client.create(PAYLOAD)
                    assert caught.value.status_code == status
                    assert caught.value.body == body
                elif operation == "stream":
                    assert list(client.stream(PAYLOAD)) == [terminal]
                else:
                    assert client.create(PAYLOAD) == expected
                assert len(requests) == 1


def test_chunk_size_line_truncation_and_acquisition_bound_remain_transport_failures(subtests):
    size_lines = [
        ("eof", b""), ("no-newline", b"2"), ("partial-crlf", b"2\r"),
        ("partial-invalid-token", b"+2"), ("overlong", b"0" * 65537),
    ]
    for (operation, status), (case, size_line) in product(CHUNK_READ_PATHS, size_lines):
        with subtests.test(operation=operation, status=status, case=case):
            def respond(handler):
                handler.send_response(status)
                handler.send_header("Content-Type", "text/event-stream" if operation == "stream" and status == 200 else "application/json")
                handler.send_header("Transfer-Encoding", "chunked")
                handler.end_headers()
                handler.wfile.write(size_line)
                handler.wfile.flush()
                handler.close_connection = True

            with provider(respond) as (base, requests):
                client = ResponsesClient(base)
                with pytest.raises(ResponsesTransportError, match="unknown"):
                    if operation == "stream":
                        list(client.stream(PAYLOAD))
                    else:
                        client.create(PAYLOAD)
                assert len(requests) == 1


def test_repeated_short_trailers_exceed_section_budget():
    trailers = io.BytesIO(b"X: a\r\n" * 12000 + b"\r\n")
    assert len(trailers.getvalue()) == 72002
    with pytest.raises(ResponsesProtocolError):
        _ResponsesHTTPResponse._read_and_discard_trailer(types.SimpleNamespace(fp=trailers))


def test_trailer_section_accepts_exact_aggregate_limits_and_rejects_first_excess():
    long_line = b"X: " + b"a" * 64935 + b"\r\n"
    exact = long_line + b"X: a\r\n" * 99 + b"\r\n"
    assert len(exact) == MAX_TRAILER_BYTES == 65536
    exact_reader = io.BytesIO(exact)
    _ResponsesHTTPResponse._read_and_discard_trailer(types.SimpleNamespace(fp=exact_reader))
    assert exact_reader.tell() == len(exact)
    assert MAX_TRAILER_FIELDS == 100

    over_bytes = io.BytesIO(b"X: " + b"a" * 65529 + b"\r\nX: a\r\nTAIL")
    with pytest.raises(ResponsesProtocolError, match="byte limit"):
        _ResponsesHTTPResponse._read_and_discard_trailer(types.SimpleNamespace(fp=over_bytes))
    assert over_bytes.tell() == 65534 + 6
    assert over_bytes.read() == b"TAIL"

    over_fields = io.BytesIO(b"X: a\r\n" * 101 + b"TAIL")
    with pytest.raises(ResponsesProtocolError, match="field limit"):
        _ResponsesHTTPResponse._read_and_discard_trailer(types.SimpleNamespace(fp=over_fields))
    assert over_fields.tell() == 6 * 101
    assert over_fields.read() == b"TAIL"


@pytest.mark.parametrize("status", [200, 429])
def test_excessive_short_trailers_reject_direct_and_http_error_reads(status):
    disconnected = threading.Event()
    release = threading.Event()
    body = (b'{"id":"resp_test","status":"completed","output":[]}' if status == 200
            else b"provider error evidence")
    over_budget = b"X: a\r\n" * (MAX_TRAILER_FIELDS + 1)

    def respond(handler):
        handler.send_response(status)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Transfer-Encoding", "chunked")
        handler.end_headers()
        handler.wfile.write(f"{len(body):x}\r\n".encode("ascii") + body + b"\r\n0\r\n" + over_budget)
        handler.wfile.flush()
        try:
            observe_disconnect(handler, disconnected)
        finally:
            release.wait(3)

    with provider(respond) as (base, requests):
        try:
            client = ResponsesClient(base, timeout=0.75)
            with pytest.raises(ResponsesProtocolError, match="field limit"):
                client.create(PAYLOAD)
            assert disconnected.wait(3), "Reject the first excess field without waiting for EOF"
            assert not release.is_set()
            assert len(requests) == 1
        finally:
            release.set()


def assert_trailer_diagnostic(error, capsys, caplog):
    if type(error) is ResponsesProtocolError:
        assert error.args == ("Invalid HTTP trailer line ending",)
    else:
        assert type(error) is ResponsesTransportError
        assert error.args == ("Responses connection interrupted; remote outcome may be unknown",)
    diagnostic = str(error) + repr(error) + "".join(traceback.format_exception(error))
    stdout, stderr = capsys.readouterr()
    for marker in ("fake-credential-marker", "fake-body-marker", "fake-trailer-marker"):
        assert marker not in diagnostic + stdout + stderr + caplog.text
    assert (stdout, stderr, caplog.text) == ("", "", "")


@pytest.mark.parametrize("trailers", [
    b"", b"X: y\r\n", b"X: fake-trailer-marker", b"X: fake-trailer-marker\r",
])
@pytest.mark.parametrize("operation,status", CHUNK_READ_PATHS)
def test_unfinished_trailers_never_return_completed_direct_response(
    trailers, operation, status, capsys, caplog,
):
    disconnected = threading.Event()
    first = {"type": "future.provider.telemetry", "response_id": "resp_test", "observed": 7}
    body = (frame(first) if operation == "stream" and status == 200 else
            b'{"id":"resp_test","status":"completed","output":[],"detail":"fake-body-marker"}')

    def respond(handler):
        handler.send_response(status)
        handler.send_header("Content-Type", "text/event-stream" if operation == "stream" and status == 200 else "application/json")
        handler.send_header("Transfer-Encoding", "chunked")
        handler.end_headers()
        write_direct_body(handler, "chunked", body, terminal=False)
        handler.wfile.write(b"0\r\n" + trailers)
        handler.wfile.flush()
        # EOF in the response direction, while keeping the read direction open
        # to independently observe the client's socket release.
        handler.connection.shutdown(socket.SHUT_WR)
        observe_disconnect(handler, disconnected)

    yielded = []
    with provider(respond) as (base, requests):
        client = ResponsesClient(base, api_key="fake-credential-marker")
        with pytest.raises(ResponsesTransportError) as caught:
            if operation == "stream":
                events = client.stream(PAYLOAD)
                for event in events:
                    yielded.append(event)
            else:
                client.create(PAYLOAD)
        assert yielded == ([first] if operation == "stream" and status == 200 else [])
        if operation == "stream" and status == 200:
            assert list(events) == []
        assert disconnected.wait(3)
        assert len(requests) == 1
    assert_trailer_diagnostic(caught.value, capsys, caplog)


@pytest.mark.parametrize("trailers", [
    b"\n", b"X: fake-trailer-marker\n", b"X: y\r\n\n",
    b"X: fake-trailer-marker\n\r\n",
    pytest.param(b"X: " + b"a" * 65534, id="overlong"),
])
@pytest.mark.parametrize("operation,status", CHUNK_READ_PATHS)
def test_invalid_trailers_reject_before_subsequent_framing_or_eof(
    trailers, operation, status, capsys, caplog,
):
    disconnected = threading.Event()
    release = threading.Event()
    first = {"type": "future.provider.telemetry", "response_id": "resp_test", "observed": 7}
    body = (frame(first) if operation == "stream" and status == 200 else
            b'{"id":"resp_test","status":"completed","output":[],"detail":"fake-body-marker"}')

    def respond(handler):
        handler.send_response(status)
        handler.send_header("Content-Type", "text/event-stream" if operation == "stream" and status == 200 else "application/json")
        handler.send_header("Transfer-Encoding", "chunked")
        handler.end_headers()
        write_direct_body(handler, "chunked", body, terminal=False)
        handler.wfile.write(b"0;private=fake-trailer-marker\r\n" + trailers)
        handler.wfile.flush()
        # Keep the peer open until rejection and independent socket release.
        try:
            observe_disconnect(handler, disconnected)
        finally:
            release.wait(3)

    yielded = []
    expected_error = ResponsesTransportError if len(trailers) > 65536 else ResponsesProtocolError
    with provider(respond) as (base, requests):
        try:
            client = ResponsesClient(base, api_key="fake-credential-marker", timeout=0.75)
            with pytest.raises(expected_error) as caught:
                if operation == "stream":
                    events = client.stream(PAYLOAD)
                    for event in events:
                        yielded.append(event)
                else:
                    client.create(PAYLOAD)
            assert yielded == ([first] if operation == "stream" and status == 200 else [])
            if operation == "stream" and status == 200:
                assert list(events) == []
            if expected_error is ResponsesTransportError:
                # A timeout also maps to TransportError; it would not prove the
                # acquisition bound rejected the line while the peer stayed open.
                assert isinstance(caught.value.__context__, http.client.LineTooLong)
            assert disconnected.wait(3), "Reject trailers without waiting for EOF"
            assert not release.is_set()
            assert len(requests) == 1
        finally:
            release.set()
    assert_trailer_diagnostic(caught.value, capsys, caplog)


@pytest.mark.parametrize("trailers", [b"\r\n", b"X: y\r\n\r\n"])
@pytest.mark.parametrize("operation", ["create", "stream"])
def test_complete_http_error_trailers_preserve_status_and_body(trailers, operation):
    disconnected = threading.Event()
    body = "provider evidence: caf\u00e9 \U0001f680".encode("utf-8")

    def respond(handler):
        handler.send_response(429)
        handler.send_header("Transfer-Encoding", "chunked")
        handler.end_headers()
        write_direct_body(handler, "chunked", body, terminal=False)
        handler.wfile.write(b"0;last=yes\r\n" + trailers)
        handler.wfile.flush()
        observe_disconnect(handler, disconnected)

    with provider(respond) as (base, requests):
        client = ResponsesClient(base)
        with pytest.raises(ResponsesHTTPError) as caught:
            if operation == "stream":
                list(client.stream(PAYLOAD))
            else:
                client.create(PAYLOAD)
        assert caught.value.status_code == 429
        assert caught.value.body == body
        assert disconnected.wait(3)
        assert len(requests) == 1


@pytest.mark.parametrize("trailers", [b"", b"X: fake-trailer-marker\n"])
@pytest.mark.parametrize("size", [65536, 65537])
@pytest.mark.parametrize("operation", ["create", "stream"])
def test_http_error_evidence_cap_leaves_unused_trailers_unexamined(trailers, size, operation):
    disconnected = threading.Event()
    release = threading.Event()
    body = b"x" * size

    def respond(handler):
        handler.send_response(429)
        handler.send_header("Transfer-Encoding", "chunked")
        handler.end_headers()
        handler.wfile.write(f"{len(body):x}\r\n".encode("ascii") + body + b"\r\n0\r\n" + trailers)
        handler.wfile.flush()
        try:
            observe_disconnect(handler, disconnected)
        finally:
            release.wait(3)

    with provider(respond) as (base, requests):
        try:
            client = ResponsesClient(base, timeout=0.75)
            with pytest.raises(ResponsesHTTPError) as caught:
                if operation == "stream":
                    list(client.stream(PAYLOAD))
                else:
                    client.create(PAYLOAD)
            assert caught.value.status_code == 429
            assert caught.value.body == b"x" * 65536
            assert disconnected.wait(3)
            assert not release.is_set()
            assert len(requests) == 1
        finally:
            release.set()


@pytest.mark.parametrize("trailers", [b"", b"X: y\r\n", b"\n", b"X: y\n\r\n"])
@pytest.mark.parametrize("status", ["completed", "incomplete", "close"])
def test_stream_stops_before_unused_trailers(status, trailers):
    disconnected = threading.Event()
    release = threading.Event()
    first = {"type": "future.provider.telemetry", "response_id": "resp_test", "observed": 7}
    terminal = {"type": "response." + status, "response": {"id": "resp_test", "status": status, "output": []}}
    body = frame(first) + (frame(terminal) if status != "close" else b"")

    def respond(handler):
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.send_header("Transfer-Encoding", "chunked")
        handler.end_headers()
        handler.wfile.write(f"{len(body):x}\r\n".encode("ascii") + body + b"\r\n0\r\n" + trailers)
        handler.wfile.flush()
        try:
            observe_disconnect(handler, disconnected)
        finally:
            release.wait(3)

    with provider(respond) as (base, requests):
        try:
            events = ResponsesClient(base, timeout=0.75).stream(PAYLOAD)
            assert next(events) == first
            if status == "close":
                events.close()
            else:
                assert next(events) == terminal
            assert list(events) == []
            assert disconnected.wait(3)
            assert not release.is_set()
            assert len(requests) == 1
        finally:
            release.set()


def assert_negative_chunk_diagnostic(error, capsys, caplog):
    assert str(error) == "Invalid negative HTTP chunk size"
    diagnostic = "".join(traceback.format_exception(error)) + repr(error)
    for marker in ("fake-credential-marker", "fake-body-marker", "fake-extension-marker"):
        assert marker not in diagnostic
    assert capsys.readouterr() == ("", "")
    assert caplog.text == ""


@pytest.mark.parametrize("chunk_size", [b"-1", b"-a;fake-extension-marker=fake-body-marker"])
@pytest.mark.parametrize("operation,status", [("stream", 200), ("stream", 429), ("create", 429)])
def test_negative_chunk_rejects_without_data_or_eof_for_success_and_error_reads(
    chunk_size, operation, status, capsys, caplog,
):
    disconnected = threading.Event()
    release = threading.Event()
    api_key = "fake-credential-marker"

    def respond(handler):
        handler.send_response(status)
        handler.send_header("Content-Type", "text/event-stream" if status == 200 else "application/json")
        handler.send_header("Transfer-Encoding", "chunked")
        handler.end_headers()
        handler.wfile.write(chunk_size + b"\r\n")
        handler.wfile.flush()
        # No chunk data or server EOF until the test releases this handler.
        try:
            observe_disconnect(handler, disconnected)
        finally:
            release.wait(3)

    yielded = []
    with provider(respond) as (base, requests):
        try:
            client = ResponsesClient(base, api_key=api_key, timeout=0.75)
            with pytest.raises(ResponsesProtocolError) as caught:
                if operation == "stream":
                    for event in client.stream(PAYLOAD):
                        yielded.append(event)
                else:
                    client.create(PAYLOAD)
            # A socket timeout is a ResponsesTransportError, not this fixed
            # protocol failure. The peer still withholds body data and EOF.
            assert not release.is_set()
            assert disconnected.wait(3), "Reject the size and release the socket before EOF"
            assert yielded == []
            assert len(requests) == 1
            assert json.loads(requests[0]["body"])["stream"] == (operation == "stream")
        finally:
            release.set()
    assert_negative_chunk_diagnostic(caught.value, capsys, caplog)


@pytest.mark.parametrize("chunk_size", [b"-1", b"-a;fake-extension-marker=1"])
@pytest.mark.parametrize("prefix", [False, True])
def test_stream_negative_chunk_never_yields_its_terminal_event(
    chunk_size, prefix, capsys, caplog,
):
    disconnected = threading.Event()
    api_key = "fake-credential-marker"
    # Specify the wire and expected event independently; use the real iter_sse.
    first_wire = 'data: {"type":"response.output_text.delta","delta":"caf\u00e9 \U0001f680","output_index":0}\n\n'.encode("utf-8")
    first = {"type": "response.output_text.delta", "delta": "caf\u00e9 \U0001f680", "output_index": 0}
    terminal_wire = (
        b'data: {"type":"response.completed","response":{"id":"fake-body-marker",'
        b'"status":"completed","output":[],"detail":"fake-credential-marker"}}\n\n'
    )

    def respond(handler):
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.send_header("Transfer-Encoding", "chunked")
        handler.end_headers()
        if prefix:
            write_direct_body(handler, "chunked", first_wire, terminal=False)
        handler.wfile.write(chunk_size + b"\r\n" + terminal_wire + b"\r\n0\r\n\r\n")
        handler.wfile.flush()
        observe_disconnect(handler, disconnected)

    yielded = []
    with provider(respond) as (base, requests):
        events = ResponsesClient(base, api_key=api_key, timeout=0.75).stream(PAYLOAD)
        with pytest.raises(ResponsesProtocolError) as caught:
            for event in events:
                yielded.append(event)
        assert yielded == ([first] if prefix else [])
        assert all(event["type"] != "response.completed" for event in yielded)
        assert list(events) == []
        assert disconnected.wait(3), "Malformed framing must release the HTTP socket"
        assert len(requests) == 1
    assert_negative_chunk_diagnostic(caught.value, capsys, caplog)


@pytest.mark.parametrize("status", ["completed", "incomplete"])
@pytest.mark.parametrize("unused_size", [b"-1", b"+2", b"0_0"])
def test_positive_chunked_stream_preserves_unicode_and_stops_at_terminal(status, unused_size):
    disconnected = threading.Event()
    first = {"type": "response.output_text.delta", "delta": "caf\u00e9 \U0001f680"}
    terminal = {"type": "response." + status, "response": {**RESULT, "status": status}}

    def respond(handler):
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.send_header("Transfer-Encoding", "chunked")
        handler.end_headers()
        wire = frame(first)
        split = wire.index("\U0001f680".encode("utf-8")) + 1
        write_direct_body(handler, "chunked", wire[:split], terminal=False)
        write_direct_body(handler, "chunked", wire[split:], terminal=False)
        # Accepted terminal events stop consumption before this chunk is read.
        terminal_wire = frame(terminal)
        handler.wfile.write(
            f"{len(terminal_wire):x}\r\n".encode("ascii") + terminal_wire + b"\r\n" + unused_size + b"\r\n"
        )
        handler.wfile.flush()
        observe_disconnect(handler, disconnected)

    with provider(respond) as (base, requests):
        assert list(ResponsesClient(base).stream(PAYLOAD)) == [first, terminal]
        assert disconnected.wait(3)
        assert len(requests) == 1


@pytest.mark.parametrize("stream", [False, True], ids=["create", "stream"])
@pytest.mark.parametrize("size", [37, 65536 + 19])
def test_positive_chunked_http_errors_preserve_bounded_body_evidence(stream, size):
    body = b'{"error":"simulated provider detail"}' + b" " * (size - 37)
    assert len(body) == size

    def respond(handler):
        handler.send_response(429)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Transfer-Encoding", "chunked")
        handler.end_headers()
        write_direct_body(handler, "chunked", body)

    with provider(respond) as (base, requests):
        client = ResponsesClient(base)
        with pytest.raises(ResponsesHTTPError) as caught:
            if stream:
                list(client.stream(PAYLOAD))
            else:
                client.create(PAYLOAD)
        assert caught.value.status_code == 429
        assert caught.value.body == body[:65536]
        assert len(requests) == 1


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
