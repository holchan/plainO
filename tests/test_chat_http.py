"""Native chat wire behavior and installed host reentry on real loopback sockets."""

from contextlib import closing, contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import socket
import ssl
import sqlite3
import subprocess
import sys
from threading import Thread

import pytest

from plaino.chat_http import ChatCompletionsHTTPClient
from plaino.responses import ResponsesProtocolError, ResponsesTransportError


TOKEN = "synthetic-native-test-key"
LIMIT = 8 * 1024 * 1024
REQUEST = {"model": "native", "stream": False, "messages": [{"role": "user", "content": "Question"}]}
HINTS = b"HTTP/1.1 103 Early Hints\r\nLink: </help>; rel=preload\r\n\r\n"
LEGAL_EXTENSIONS = [
    pytest.param((b';stage="done"', b';finished=true'), id="token-and-quoted"),
    pytest.param((b"", b';stage="quote\\\"slash\\\\end"'), id="escaped-quote-backslash"),
    pytest.param((b' \t; stage="done" \t; flag \t; trace \t= \tvalue', b" \t;finished=true"), id="bws"),
    pytest.param((b"", b';stage="a\\\tb"'), id="escaped-htab"),
    pytest.param((b' \t;stage="a\\\tb" \t; flag', b' \t;stage="a\\\tb"'), id="combined"),
]


@contextmanager
def endpoint(respond, *, tls=None, graceful=True):
    requests = []
    errors = []

    class Server(HTTPServer):
        def get_request(self):
            connection, address = super().get_request()
            try:
                return (tls.wrap_socket(connection, server_side=True) if tls else connection), address
            except BaseException:
                connection.close()
                raise

        def handle_error(self, request, client_address):
            errors.append(sys.exception())

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            raw = self.rfile.read(int(self.headers["Content-Length"]))
            requests.append((self.command, self.path, self.headers, raw))
            self.connection.sendall(respond(json.loads(raw.decode("utf-8")), len(requests)))
            if tls:
                if graceful:
                    self.connection.setblocking(False)
                    try:
                        self.connection.unwrap().close()
                    except ssl.SSLWantReadError:
                        self.connection.close()
                else:
                    self.connection.shutdown(socket.SHUT_WR)

        def do_GET(self):
            requests.append((self.command, self.path, self.headers, b""))
            self.send_error(405)

    with Server(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, args=(0.02,))
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", requests
        finally:
            server.shutdown()
            thread.join()
    if errors:
        raise errors[0]


def http_reply(body, *, status=200, media="application/json", framing=None, version="1.1"):
    if framing is None:
        framing = f"Content-Length: {len(body)}"
    return (f"HTTP/{version} {status} Test\r\nContent-Type: {media}\r\n"
            f"{framing}\r\nConnection: close\r\n\r\n").encode("ascii") + body


def chunked_reply(body, *, version="1.1", status=200, coding="chunked"):
    chunks = f"{len(body):x}\r\n".encode() + body + b"\r\n0\r\n\r\n"
    return http_reply(chunks, status=status, version=version, framing=f"Transfer-Encoding: {coding}")


def invalid_status_reply(status, body):
    if status == 202:
        return http_reply(body, status=status, framing=f"Location: /jobs/1\r\nContent-Length: {len(body)}")
    if status == 204:
        return chunked_reply(body, status=status)
    return http_reply(body, status=status)


def extended_reply(body, extensions):
    size_extension, final_extension = extensions
    chunks = (f"{len(body):x}".encode() + size_extension + b"\r\n" + body
              + b"\r\n0" + final_extension + b"\r\nX-Notice: arrived\r\n\r\n")
    return http_reply(chunks, framing="Transfer-Encoding: chunked")


def check_post(record, expected, *, path="/v1/chat/completions", token=TOKEN):
    method, target, headers, raw = record
    assert (method, target) == ("POST", path)
    assert headers.get_all("Content-Type") == ["application/json"]
    assert headers.get_all("Accept") == ["application/json"]
    assert headers.get_all("Content-Length") == [str(len(raw))]
    assert headers.get_all("Authorization", []) == ([] if token is None else ["Bearer " + token])
    assert TOKEN.encode() not in raw
    decoded = json.loads(raw.decode("utf-8"))
    assert decoded == expected and decoded["stream"] is False


def test_configuration_and_request_rejection_do_not_connect():
    with socket.create_server(("127.0.0.1", 0)) as listener:
        url = f"http://127.0.0.1:{listener.getsockname()[1]}"
        client = ChatCompletionsHTTPClient(url, timeout=0.2)
        ChatCompletionsHTTPClient("https://[::1]/v1/")
        for prefix in (None, "", "http:///v1", "ftp://host", "http://host:0", "http://host:70000",
                       "http://[bad", "http://host:", "http://user:pass@host", url + "?", url + "#",
                       url + "/v1?key=" + TOKEN, url + "/v1#frag", url + "/a b", url + "/\n",
                       url + "/\ud800", url + "/é", url + "\\v1", url + "/bad%", url + "/bad|"):
            with pytest.raises(ValueError) as invalid:
                ChatCompletionsHTTPClient(prefix)
            assert TOKEN not in str(invalid.value)
        for key in (False, "", "bad key", "\ré", "key\n", "\x7f"):
            with pytest.raises(ValueError):
                ChatCompletionsHTTPClient(url, key)
        for timeout in (None, True, 0, -1, "1", float("nan"), float("inf"), 10**500):
            with pytest.raises(ValueError):
                ChatCompletionsHTTPClient(url, timeout=timeout)
        cycle = []
        cycle.append(cycle)
        invalid_requests = [None, [], {"model": "m", "messages": []}, {"model": "m", "stream": False},
                            {"messages": [], "stream": False}, {**REQUEST, "tools": []},
                            {**REQUEST, "messages": cycle}, {**REQUEST, "messages": "prompt"},
                            {**REQUEST, "model": " "}, {**REQUEST, "model": "x" * LIMIT},
                            {**REQUEST, "messages": [{"role": "tool", "content": "result"}]}]
        invalid_requests.extend({**REQUEST, "stream": flag} for flag in (True, 0, None, "false"))
        for bad in (float("inf"), float("nan"), "\udfff", {1: "bad"}, ["text"],
                    [{"type": "input_text", "text": "Q"}], [{"type": "text", "text": 1}]):
            invalid_requests.append({**REQUEST, "messages": [{"role": "user", "content": bad}]})
        for request in invalid_requests:
            with pytest.raises(ValueError):
                client.create(request)
        listener.setblocking(False)
        with pytest.raises(BlockingIOError):
            listener.accept()


@pytest.mark.parametrize("extensions", [None, *LEGAL_EXTENSIONS])
def test_ordered_text_parts_and_detached_chunked_object(extensions):
    request = {"model": "módèle", "stream": False, "messages": [
        {"role": "system", "content": "café"}, {"role": "developer", "content": "v2"},
        {"role": "assistant", "content": "earlier"},
        {"role": "user", "content": [{"type": "text", "text": "一"}, {"type": "text", "text": "二"}]},
    ]}
    original = json.dumps(request, ensure_ascii=False)
    reply = {"id": "native-1", "extension": {"tags": ["árvore", None], "weight": 0.5}}
    data = json.dumps(reply, ensure_ascii=False).encode()
    chunks = f"{len(data):x}\r\n".encode() + data + b"\r\n0\r\nX-End: yes\r\n\r\n"
    wire = http_reply(chunks, framing="Transfer-Encoding: chunked", media="Application/test+json; charset=utf-8")
    if extensions is not None:
        wire = extended_reply(data, extensions)
    with endpoint(lambda request, count: wire) as (base, requests):
        client = ChatCompletionsHTTPClient(base + "/gateway/v2/", timeout=3)
        first = client.create(request)
        assert first == reply
        first["extension"]["tags"].clear()
        assert client.create(request) == reply
    assert json.dumps(request, ensure_ascii=False) == original
    assert len(requests) == 2
    for record in requests:
        check_post(record, request, path="/gateway/v2/chat/completions", token=None)
        assert "一".encode() in record[3]


def test_exact_byte_limits_and_overflow():
    message = {"role": "user", "content": ""}
    request = {**REQUEST, "messages": [message]}
    message["content"] = "a" * (LIMIT - len(json.dumps(request)))
    body = '{"text":"é"}'.encode().ljust(LIMIT)
    with endpoint(lambda request, count: http_reply(body + b" " * (count - 1))) as (base, requests):
        client = ChatCompletionsHTTPClient(base + "/v1", TOKEN, timeout=5)
        assert client.create(request) == {"text": "é"}
        check_post(requests[0], request)
        message["content"] += "a"
        with pytest.raises(ValueError):
            client.create(request)
        with pytest.raises(ResponsesProtocolError):
            client.create(REQUEST)
    assert len(requests) == 2
    check_post(requests[1], REQUEST)


def test_reject_invalid_wire_replies_without_followup_or_receipt():
    private = json.dumps({"error": TOKEN}).encode()
    replies = [http_reply(body) for body in (
        b'[]', b'{', b'{"key":"\xff"}', b'{"key":"\\ud800"}', b'{"\\udfff":1}',
        b'{"inner":{"key":1,"key":2}}', b'{"key":NaN}', b'{"key":Infinity}', b'{"key":1e9999}',
    )]
    replies.extend([
        http_reply(private, status=307, framing=f"Location: /elsewhere\r\nContent-Length: {len(private)}"),
        http_reply(private, status=503), http_reply(private, media="text/plain"),
        http_reply(b"{}", framing="Content-Encoding: gzip\r\nContent-Length: 2"),
        http_reply(b"{}", framing="Content-Length: 3"),
        http_reply(b"{}", framing="Content-Length: -1"),
        http_reply(b"{}", framing="Content-Length: 2\r\nContent-Length: 3"),
        http_reply(b"2\r\n{}\r\n0\r\n\r\n", framing="Content-Length: 2\r\nTransfer-Encoding: chunked"),
        http_reply(b"2\r\n{}\r\n0\r\n", framing="Transfer-Encoding: chunked"),
        http_reply(b"2\r\n{}xx0\r\n\r\n", framing="Transfer-Encoding: chunked"),
        chunked_reply(private, version="1.0"),
        chunked_reply(private, version="1.0", coding="chunked "),
        chunked_reply(private, coding="chunked \r\nTransfer-Encoding: chunked"),
        chunked_reply(private, coding="gzip, chunked "),
        chunked_reply(private, coding="chunked\v"),
        http_reply(private, framing="Content-Encoding: identity\t\r\nContent-Encoding: identity"),
        http_reply(private, framing="Content-Encoding: gzip\t"),
        http_reply(private, status="2_00"), chunked_reply(private, version="1.x"),
        HINTS, HINTS + http_reply(private, status="2_00"),
        b"HTTP/1.1 101 Switching Protocols\r\n\r\n" + http_reply(private),
        b"HTTP/1.1 103 Early Hints\r\nContent-Length: 0\r\n\r\n" + http_reply(private),
        b"broken status " + TOKEN.encode() + b"\r\n",
    ])
    replies.extend(http_reply(b"2\r\n{}\r\n" + terminator, framing="Transfer-Encoding: chunked")
                   for terminator in (
        b"0\r\nHTTP/1.1 503 Unavailable\r\nContent-Length: 0\r\n\r\n",
        b"0\r\n4\r\nmore\r\n0\r\n\r\n", b"0\r\ntruncated-field\r\n\r\n",
        b'0;stage="unfinished\r\n\r\n', b'0;stage=done\rHTTP/1.1 503 Unavailable\r\n\r\n',
        b"0 \t\r\n\r\n", b"0;flag \t\r\n\r\n", b'0;stage="done" \t\r\n\r\n',
    ))
    replies.extend(extended_reply(b"{}", (b"", extension)) for extension in (
        b';stage="a\\\x01b"', b';stage="a\\\x1fb"', b';stage="a\\\x7fb"', b';stage="\x7f"',
    ))
    with endpoint(lambda request, count: replies[count - 1]) as (base, requests):
        client = ChatCompletionsHTTPClient(base + "/v1", TOKEN, timeout=3)
        for number in range(1, len(replies) + 1):
            with pytest.raises((ResponsesProtocolError, ResponsesTransportError)) as failure:
                client.create(REQUEST)
            assert not hasattr(failure.value, "response") and not hasattr(failure.value, "body")
            assert TOKEN not in repr(failure.value) and failure.value.__context__ is None
            assert len(requests) == number
            check_post(requests[-1], REQUEST)


def test_informational_limits_on_one_connection():
    final = http_reply(b'{"id":"final"}')
    prefix = b"HTTP/1.1 103 Early Hints\r\nX-Hint: "
    exact = prefix + b"a" * (65536 - len(prefix) - 4) + b"\r\n\r\n"
    replies = [b"HTTP/1.1 100 Continue\r\n\r\n" + HINTS * 6 + exact + final,
               HINTS * 9 + final, exact[:-4] + b"a\r\n\r\n" + final,
               prefix + b"ok\r\n" + b"Link: </help>\r\n" * 100 + b"\r\n" + final]
    with endpoint(lambda request, count: replies[count - 1]) as (base, requests):
        client = ChatCompletionsHTTPClient(base + "/v1", timeout=3)
        assert client.create(REQUEST) == {"id": "final"}
        for count in range(2, len(replies) + 1):
            with pytest.raises(ResponsesProtocolError):
                client.create(REQUEST)
            assert len(requests) == count


@pytest.mark.parametrize("graceful", [True, False])
def test_https_connection_requires_orderly_tls_eof(tmp_path, monkeypatch, graceful):
    key = tmp_path / "key.pem"
    certificate = tmp_path / "certificate.pem"
    openssl = Path(r"C:\Program Files\Git\mingw64\bin\openssl.exe")
    subprocess.run([
        str(openssl), "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-sha256",
        "-days", "1", "-subj", "/CN=127.0.0.1",
        "-addext", "subjectAltName=IP:127.0.0.1", "-keyout", str(key), "-out", str(certificate),
    ], check=True, capture_output=True, timeout=20)
    monkeypatch.setenv("SSL_CERT_FILE", str(certificate))
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(certificate, key)
    body = json.dumps({"id": "chat-1"}).encode()
    wire = http_reply(body, framing=f"Connection: close\r\nContent-Length: {len(body)}")
    wire = wire.replace(f"Content-Length: {len(body)}\r\n".encode(), b"")
    with endpoint(lambda request, count: wire, tls=context, graceful=graceful) as (base, requests):
        client = ChatCompletionsHTTPClient(base.replace("http:", "https:") + "/v1", timeout=3)
        if graceful:
            assert client.create(REQUEST) == {"id": "chat-1"}
        else:
            with pytest.raises(ResponsesTransportError):
                client.create(REQUEST)
    assert len(requests) == 1


@pytest.mark.parametrize("status", [202, 204, 205, 206])
def test_incomplete_status_has_no_receipt(status):
    wire = invalid_status_reply(status, json.dumps({"private": TOKEN}).encode())
    with endpoint(lambda request, number: wire) as (base, requests):
        client = ChatCompletionsHTTPClient(base + "/v1", TOKEN, timeout=3)
        with pytest.raises(ResponsesProtocolError, match=f"HTTP {status}") as failure:
            client.create(REQUEST)
    assert not hasattr(failure.value, "response") and not hasattr(failure.value, "body")
    assert TOKEN not in repr(failure.value) and failure.value.__context__ is None
    accepted, = requests
    check_post(accepted, REQUEST)


@pytest.fixture(scope="module")
def installed(tmp_path_factory):
    root = Path(__file__).resolve().parents[1]
    work = tmp_path_factory.mktemp("native-wheel")
    target = work / "installed"
    assert not work.resolve().is_relative_to(root)

    def pip(command, *args):
        subprocess.run([sys.executable, "-I", "-B", "-m", "pip", command, "--no-cache-dir",
                        "--no-index", "--no-deps", "--quiet", *args], cwd=work, check=True, timeout=120)

    pip("wheel", "--no-build-isolation", "--wheel-dir", work, root)
    wheel, = work.glob("*.whl")
    pip("install", "--target", target, wheel)
    return target


HOST = '''
import sys
from pathlib import Path
target = Path(sys.argv.pop(1)).resolve()
sys.path.insert(0, str(target))
from plaino import chat_http, cli
from plaino.chat_completions import ChatCompletionsProvider
from plaino.providers import ProviderCapabilities
from plaino.session import TurnRunner
from plaino.store import TurnStore
from plaino.tools import ToolRegistry

for module in (chat_http, cli):
    assert Path(module.__file__).resolve().is_relative_to(target)

def provider(base_url, api_key, timeout):
    return ChatCompletionsProvider(
        chat_http.ChatCompletionsHTTPClient(base_url, api_key, timeout),
        capabilities=ProviderCapabilities(message_roles={"developer", "user", "assistant"}, instructions=True),
        instruction_role="developer",
    )

def components(state_enabled):
    return provider, ToolRegistry, TurnRunner, TurnStore if state_enabled else None

raise SystemExit(cli.main(components=components))
'''


def run_host(installed, database, base, instructions, prompt):
    result = subprocess.run([
        sys.executable, "-I", "-S", "-B", "-W", "error", "-c", HOST, installed,
        "--model", "native", "--base-url", base + "/v1", "--timeout", "3",
        "--api-key-env", "NATIVE_TEST_KEY", "--state", database.name, "--session-id", "notes",
        "--instructions", instructions, prompt,
    ], cwd=database.parent, env={**os.environ, "NATIVE_TEST_KEY": TOKEN}, timeout=30,
        capture_output=True, text=True, encoding="utf-8")
    assert TOKEN not in result.stdout + result.stderr
    sys.stdout.write(result.stdout)
    sys.stderr.write(result.stderr)
    assert database.is_file()
    with closing(sqlite3.connect(database)) as connection:
        assert all(TOKEN not in line for line in connection.iterdump())
    return result


def answer(request, number):
    rule, = [item["content"] for item in request["messages"] if item["role"] == "developer"]
    text = "Current: " + rule.removeprefix("Use ")
    return {"id": f"chat-{number}", "model": request["model"], "received": len(request["messages"]),
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": text}}]}


@pytest.mark.parametrize("frame", [
    http_reply,
    *[pytest.param(lambda body, extensions=case.values[0]: extended_reply(body, extensions), id=case.id)
      for case in LEGAL_EXTENSIONS],
    pytest.param(lambda body: http_reply(body, version="1.0"), id="length-10"),
    chunked_reply,
    pytest.param(lambda body: HINTS + http_reply(body), id="hints"),
    pytest.param(lambda body: chunked_reply(body, coding="chunked "), id="chunked-space"),
    pytest.param(lambda body: http_reply(body, framing=f"Content-Encoding: identity\r\nContent-Length: {len(body)}"),
                 id="identity"),
    pytest.param(lambda body: http_reply(body, framing=f"Content-Encoding: identity\t\r\nContent-Length: {len(body)}"),
                 id="identity-tab"),
    pytest.param(lambda body: HINTS + chunked_reply(body, coding="\tChunked \r\nContent-Encoding: identity\t"),
                 id="hints-padded-codings"),
])
def test_native_chat_http_cli_reentry(tmp_path, installed, frame):
    database = tmp_path / "native.sqlite"

    def respond(request, number):
        body = json.dumps(answer(request, number)).encode()
        return frame(body)

    with endpoint(respond) as (base, requests):
        first = run_host(installed, database, base, "Use Python 3.13", "Which Python?")
        assert (first.returncode, first.stdout, first.stderr) == (0, "Current: Python 3.13\n", "")
        with closing(sqlite3.connect(database)) as connection:
            assert connection.execute("SELECT count(*) FROM messages").fetchone() == (1,)
            assert connection.execute(
                "SELECT json_extract(response_json, '$.responses[0].provider_evidence.id') FROM turns"
            ).fetchall() == [("chat-1",)]
        second = run_host(installed, database, base, "Use Python 3.14", "And now?")
        assert (second.returncode, second.stdout, second.stderr) == (0, "Current: Python 3.14\n", "")
    initial, reopened = requests
    question = {"role": "user", "content": "Which Python?"}
    check_post(initial, {"model": "native", "stream": False, "messages": [
        {"role": "developer", "content": "Use Python 3.13"}, question,
    ]})
    expected = {"model": "native", "stream": False, "messages": [
        {"role": "developer", "content": "Use Python 3.14"}, question,
        {"role": "assistant", "content": "Current: Python 3.13"}, {"role": "user", "content": "And now?"},
    ]}
    check_post(reopened, expected)
    with closing(sqlite3.connect(database)) as connection:
        rows = connection.execute("SELECT response_json FROM turns WHERE session_id='notes' ORDER BY rowid").fetchall()
        assert len(rows) == 2 and all(row[0] is not None for row in rows)
        evidence = json.loads(rows[-1][0])["responses"][0]["provider_evidence"]
        assert evidence["id"] == "chat-2" and evidence == answer(expected, 2)
        receipts = connection.execute("SELECT role, content FROM messages ORDER BY message_id").fetchall()
        assert [role for role, content in receipts] == ["assistant", "assistant"]
        assert [json.loads(content)["messages"] for role, content in receipts] == [
            [question, {"role": "assistant", "content": "Current: Python 3.13"}],
            [{"role": "user", "content": "And now?"}, {"role": "assistant", "content": "Current: Python 3.14"}],
        ]
        assert connection.execute("SELECT count(*) FROM effects WHERE result_json IS NULL").fetchone() == (0,)


def test_native_chat_drop_fences_reopened_cli(tmp_path, installed):
    def drop_body(request, number):
        data = json.dumps(answer(request, number)).encode()
        return http_reply(b"", framing=f"Content-Length: {len(data)}")

    check_reopened_fence(installed, tmp_path / "lost-native.sqlite", drop_body)


@pytest.mark.parametrize("frame", [
    *[pytest.param(lambda body, status=status: invalid_status_reply(status, body), id=f"status-{status}")
      for status in (202, 204, 205)],
    pytest.param(lambda body: chunked_reply(body, version="1.0"), id="chunked-10"),
    pytest.param(lambda body: http_reply(body, status="2_00"), id="bad-status"),
    pytest.param(lambda body: chunked_reply(body, version="1.x"), id="bad-version"),
    pytest.param(lambda body: HINTS + invalid_status_reply(202, body), id="hints-pending"),
    pytest.param(lambda body: HINTS + http_reply(body)[:-1], id="hints-truncated"),
    pytest.param(lambda body: extended_reply(body, (b"", b';stage="\x7f"')), id="raw-del-extension"),
    pytest.param(lambda body: extended_reply(body, (b"", b';stage="a\\\x01b"')), id="escaped-control"),
    pytest.param(lambda body: extended_reply(body, (b"", b';stage="unfinished')), id="unfinished-extension"),
    pytest.param(lambda body: extended_reply(body, (b"", b" \t")), id="missing-extension-delimiter"),
    pytest.param(lambda body: http_reply(
        f"{len(body):x}\r\n".encode() + body + b"\r\n0\r\nHTTP/1.1 503 Unavailable\r\n\r\n",
        framing="Transfer-Encoding: chunked"), id="malformed-trailer"),
])
def test_invalid_final_fences_reopened_cli(tmp_path, installed, frame):
    def respond(request, number):
        return frame(json.dumps(answer(request, number)).encode())

    check_reopened_fence(installed, tmp_path / "invalid-final.sqlite", respond)


def check_reopened_fence(installed, database, respond):
    original_effect_id = None
    with endpoint(respond) as (base, requests):
        for prompt in ("Which Python?", "Try a new question"):
            failed = run_host(installed, database, base, "Use Python 3.13", prompt)
            assert failed.returncode == 1 and failed.stdout == ""
            assert "No automatic retry." in failed.stderr and "Traceback" not in failed.stderr
            assert len(requests) == 1
            with closing(sqlite3.connect(database)) as connection:
                assert connection.execute("SELECT count(*) FROM messages").fetchone() == (0,)
                assert connection.execute("SELECT response_json FROM turns").fetchall() == [(None,)]
                assert connection.execute(
                    "SELECT json_extract(tool_call_json, '$.type'), result_json FROM effects"
                ).fetchall() == [("model_request", None)]
                effect_id, = connection.execute("SELECT effect_id FROM effects").fetchone()
                if original_effect_id is None:
                    original_effect_id = effect_id
                assert effect_id == original_effect_id
    accepted, = requests
    check_post(accepted, {"model": "native", "stream": False, "messages": [
        {"role": "developer", "content": "Use Python 3.13"}, {"role": "user", "content": "Which Python?"},
    ]})
