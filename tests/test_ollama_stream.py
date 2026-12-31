"""Loopback protocol and saved-turn composition tests for OllamaChatStream."""

from contextlib import closing, contextmanager, nullcontext
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import socket
import sqlite3
import subprocess
import sys
import threading

import pytest

from plaino.ollama_stream import OllamaChatStream
from plaino.providers import ProviderCapabilities, UnsupportedCapability
from plaino.responses import ResponsesHTTPError, ResponsesProtocolError
from plaino.session import prepare_conversation_history
from plaino.store import TurnStore
from plaino.streaming_store import DurableStreamingTurnError, DurableStreamingTurnRunner
from plaino.streaming_turn import StreamingTurn, StreamingTurnLimits


def line(record):
    return json.dumps(record, ensure_ascii=False).encode() + b"\n"


@contextmanager
def peer(*chunks, status=200, drop=False, wire_requests=None, chunked=True,
         first_separator=b"\r\n", extension=b"", disconnected=None, sent_chunks=None):
    """Keep server errors fatal except disconnects after sending a damaged separator."""
    requests = []
    errors = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            wire = self.rfile.read(int(self.headers["Content-Length"]))
            request = json.loads(wire)
            if wire_requests is not None:
                wire_requests.append(wire)
            requests.append((self.path, request, self.headers.get("Authorization")))
            if self.path == "/responses":
                reply = {"id": "seed", "status": "completed", "output": [{
                    "id": "seed-message", "type": "message", "role": "assistant",
                    "status": "completed", "content": [{"type": "output_text", "text": "saved"}],
                }]}
                self.send_response(200)
                streaming = request.get("stream") is True
                self.send_header("Content-Type", "text/event-stream" if streaming else "application/json")
                self.end_headers()
                if streaming:
                    for event in (
                        {"type": "response.output_text.delta", "item_id": "seed-message",
                         "output_index": 0, "content_index": 0, "delta": "saved"},
                        {"type": "response.completed", "response": reply},
                    ):
                        self.wfile.write(b"data: " + line(event) + b"\n")
                else:
                    self.wfile.write(line(reply))
                return
            self.send_response(status)
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            if status == 307:
                self.send_header("Location", "/redirect")
            if not chunked:
                body = b"".join(chunks)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            malformed_sent = False
            try:
                for index, chunk in enumerate(chunks):
                    separator = first_separator if index == 0 else b"\r\n"
                    self.wfile.write(b"%x" % len(chunk) + extension + b"\r\n" + chunk + separator)
                    malformed_sent = malformed_sent or separator != b"\r\n"
                    if sent_chunks is not None:
                        sent_chunks.append(chunk)
                if not drop:
                    self.wfile.write(b"0\r\n\r\n")
            except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
                if not malformed_sent:
                    raise
                if disconnected is not None:
                    disconnected.append(True)
                return
            if disconnected is not None:
                self.connection.settimeout(5)
                try:
                    disconnected.append(self.connection.recv(1) == b"")
                except ConnectionResetError:
                    disconnected.append(True)

        def log_message(self, *args):
            pass

    class Server(HTTPServer):
        def handle_error(self, request, client_address):
            errors.append(sys.exception())

    with Server(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.02,))
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", requests
        finally:
            server.shutdown()
            thread.join(5)
            assert not thread.is_alive() and not errors, errors


def done(text, *, model="local-test", **fields):
    return {"model": model, "message": {"role": "assistant", "content": text},
            "done": True, **fields}


def test_request_validation_has_no_io_and_rejects_unsupported_shapes():
    with peer(line(done("unused"))) as (endpoint, requests):
        adapter = OllamaChatStream(endpoint)
        assert adapter.capabilities == ProviderCapabilities(
            message_roles={"user", "system", "assistant"}, streaming=True, instructions=True, usage=True,
        )
        request = {"model": "m", "instructions": "system", "input": [
            {"role": "user", "content": "first"}, {"role": "assistant", "content": "prior"},
        ], "stream": True}
        assert adapter.validate_request(request) == request
        adapter.stream(request).close()
        for extra in ({"tools": []}, {"tools": [{"type": "function"}]}, {"previous_response_id": "remote"},
                      {"input": [{"role": "developer", "content": "x"}]}, {"stream": False}):
            with pytest.raises(UnsupportedCapability):
                list(adapter.stream({"model": "m", "input": "x", **extra}))
        for content in ([], {}, ("text",), ["text"], [{"type": "input_text"}],
                        [{"type": "output_text", "text": "x"}],
                        [{"type": "input_text", "text": 1}],
                        [{"type": "input_text", "text": "x", "extra": True}],
                        [{"type": "input_text", "text": "valid"}, {"type": "input_image", "text": "x"}]):
            payload = {"model": "m", "input": [{"role": "user", "content": content}]}
            for admit in (adapter.validate_request, adapter.stream):
                with pytest.raises(UnsupportedCapability, match="content_type"):
                    admit(payload)
        assert requests == []


def test_fragmented_ndjson_preserves_native_usage_and_completes():
    first = line(done("continued ", done=False))
    last = line(done("answer", prompt_eval_count=17, eval_count=4))
    with peer(first[:5], first[5:] + last[:7], last[7:]) as (endpoint, requests):
        adapter = OllamaChatStream(endpoint + "/api/chat")
        events = list(adapter.stream({"model": "selected", "instructions": "current", "input": [
            {"role": "user", "content": "old"}, {"role": "assistant", "content": "saved"},
            {"role": "user", "content": "new"},
        ]}))
        assert requests == [("/api/chat", {"model": "selected", "messages": [
            {"role": "system", "content": "current"}, {"role": "user", "content": "old"},
            {"role": "assistant", "content": "saved"}, {"role": "user", "content": "new"},
        ], "stream": True}, None)]
        assert [event.get("delta") for event in events[:-1]] == ["continued ", "answer"]
        assert events[-1]["type"] == "response.completed"
        assert events[-1]["response"]["output"][0]["content"][0]["text"] == "continued answer"
        assert events[-1]["response"]["model"] == "local-test"
        assert events[-1]["response"]["usage"] == {"input_tokens": 17, "output_tokens": 4}
        assert events[-1]["provider_evidence"] == done("answer", prompt_eval_count=17, eval_count=4)


def test_limits_count_wire_bytes_including_newlines_and_fragmented_utf8():
    prompt = "\u00e9"
    payload = {"model": "m", "input": prompt}
    request = '{"model":"m","messages":[{"role":"user","content":"\u00e9"}],"stream":true}'.encode()
    first = line(done(prompt, done=False))
    last = line(done("", eval_count=0))
    cut = first.index(prompt.encode()) + 1
    limits = dict(max_request_bytes=len(request), max_line_bytes=max(len(first), len(last)),
                  max_response_bytes=len(first + last))
    with peer(first[:cut], first[cut:] + last) as (endpoint, requests):
        result = StreamingTurn(OllamaChatStream(endpoint, **limits), payload).run()
        assert result.status == "completed" and result.raw_evidence[0]["delta"] == prompt
        assert result.usage == {"input_tokens": None, "output_tokens": 0, "cached_tokens": None}
        with pytest.raises(ValueError, match="byte limit"):
            OllamaChatStream(endpoint, max_request_bytes=len(request) - 1).stream(payload)
        for key in ("max_response_bytes", "max_line_bytes"):
            adapter = OllamaChatStream(endpoint, **{key: limits[key] - 1})
            with pytest.raises(ResponsesProtocolError, match="byte limit"):
                list(adapter.stream(payload))
        assert len(requests) == 3


def test_invalid_configuration_and_redirect_do_not_send_elsewhere():
    for endpoint in ("", "file:///api/chat", "http://user:key@localhost", "http://localhost/other",
                     "http://localhost:0", "http://localhost?query", "http://localhost#fragment"):
        with pytest.raises(ValueError):
            OllamaChatStream(endpoint)
    with peer(line(done("ignored")), status=307) as (endpoint, requests):
        for key, value in (("timeout", float("inf")), ("timeout", float("nan")), ("timeout", -1),
                           ("max_request_bytes", True), ("max_line_bytes", 0), ("max_response_bytes", 0.5)):
            with pytest.raises(ValueError):
                OllamaChatStream(endpoint, **{key: value})
        with pytest.raises(ResponsesHTTPError) as caught:
            list(OllamaChatStream(endpoint).stream({"model": "m", "input": "x"}))
        assert caught.value.status_code == 307
        assert [request[0] for request in requests] == ["/api/chat"]


@pytest.mark.parametrize("tail", [
    b'', b'\xff\n', b'{"done":NaN}\n', b'{"done":false,"done":true}\n',
    line(done("\n"))[:-1], line(done("bad", done=1)), line(done("bad", model="changed")),
    line(done("bad", eval_count=True)), line(done("bad", done_reason="unknown")),
    line(done("bad", message={"role": "assistant", "content": "bad", "tool_calls": [{}]})),
    line(done("bad", message={"role": "user", "content": "bad"})),
])
def test_unfinished_or_invalid_completion_keeps_only_admitted_preview(tail):
    first = done("earlier", done=False)
    with peer(line(first) + tail) as (endpoint, requests):
        result = StreamingTurn(OllamaChatStream(endpoint), {"model": "m", "input": "x"}).run()
        assert result.status == "failed" and result.terminal_status is None
        assert [event["provider_evidence"] for event in result.raw_evidence] == [first]
        assert len(requests) == 1


@pytest.mark.parametrize("failure", ["output_callback_failure", "stream exceeds event budget"])
def test_interrupted_terminal_preview_keeps_native_evidence(tmp_path, failure):
    record = done("Only fragment.", model="local:v2", done_reason="stop", prompt_eval_count=57, eval_count=3)
    path = tmp_path / "chat.sqlite"
    previews = []

    def display(output):
        if output.event_type == "response.output_text.delta":
            previews.append(output.event.text)
            if failure == "output_callback_failure":
                raise BrokenPipeError

    limits = StreamingTurnLimits(max_events=1) if failure == "stream exceeds event budget" else None
    with peer(line(record)) as (endpoint, requests):
        client = OllamaChatStream(endpoint, timeout=5)
        with TurnStore(path) as store:
            store.create_session("chat")
            runner = DurableStreamingTurnRunner(client, store, limits=limits)
            with pytest.raises(DurableStreamingTurnError) as caught:
                runner.run("chat", "new", model="alias", on_output=display)
            assert caught.value.code == "stream_unknown" and not caught.value.evidence_write_failed
            assert previews == ["Only fragment."]
        with TurnStore(path) as store:
            runner = DurableStreamingTurnRunner(client, store)
            turn, = runner.recover("chat")
            assert turn["status"] == "needs_reconciliation" and turn["response"] is None
            assert not store.messages("chat")
            with pytest.raises(DurableStreamingTurnError) as retry:
                runner.run("chat", "retry", model="alias")
            assert retry.value.code == "needs_reconciliation"
        assert [request[0] for request in requests] == ["/api/chat"]
    effects = {effect["tool_call"]["type"]: effect for effect in turn["effects"]}
    assert effects["model_request"]["status"] == effects["stream_publication"]["status"] == "unknown"
    observation = effects["stream_evidence"]["tool_call"]["arguments"]["observation"]
    assert observation["error"] == failure and observation["terminal_status"] is None
    delta, = observation["raw_evidence"]
    assert delta["type"] == "response.output_text.delta" and delta["provider_evidence"] == record


def test_native_length_stop_is_not_success():
    record = done("short", done_reason="length")
    with peer(line(record)) as (endpoint, requests):
        result = StreamingTurn(OllamaChatStream(endpoint), {"model": "m", "input": "x"}).run()
        assert result.status == result.terminal_status == "incomplete"
        assert result.raw_evidence[-1]["provider_evidence"] == record
        assert len(requests) == 1


@pytest.mark.parametrize('record', [
    done('', done=False), done('', done_reason='stop'),
    {'model': 'local-test', 'done': True, 'done_reason': 'length'},
    done('', model='', done_reason='length'),
    done('', done_reason='length', message={'role': 'user', 'content': ''}),
    done('', done_reason='length', prompt_eval_count=-1),
    done('', done_reason='length', eval_count=True),
    done('', done_reason='length', eval_count=0.5),
])
def test_invalid_textless_terminal_cannot_become_incomplete(record):
    with peer(line(record)) as (endpoint, requests):
        result = StreamingTurn(OllamaChatStream(endpoint), {'model': 'm', 'input': 'x'}).run()
        assert result.status == 'failed' and result.terminal_status is None
        assert not any(event['type'] == 'response.incomplete' for event in result.raw_evidence)
        assert len(requests) == 1


def test_damaged_textless_length_record_cannot_become_evidence():
    wire = line(done('', done_reason='length', prompt_eval_count=17, eval_count=0))
    with peer(wire[:20], wire[20:], first_separator=b'XX') as (endpoint, requests):
        result = StreamingTurn(OllamaChatStream(endpoint), {'model': 'm', 'input': 'x'}).run()
        assert result.status == 'failed' and result.terminal_status is None
        assert result.raw_evidence == () and len(requests) == 1


@pytest.mark.parametrize('separator, fail_first_chunk, error, expected_disconnect', [
    pytest.param(b'XX', False, ConnectionAbortedError(10053, 'client disconnected'), True,
                 id='abort-after-rejection'),
    pytest.param(b'XX', False, ConnectionResetError('client disconnected'), True,
                 id='reset-after-rejection'),
    pytest.param(b'XX', False, BrokenPipeError('client disconnected'), True,
                 id='broken-pipe-after-rejection'),
    pytest.param(b'XX', True, ConnectionAbortedError(10053, 'client disconnected'), False,
                 id='abort-before-damage-is-fatal'),
    pytest.param(b'\r\n', True, ConnectionAbortedError(10053, 'client disconnected'), False,
                 id='abort-without-damage-is-fatal'),
    pytest.param(b'XX', False, RuntimeError('unexpected server failure'), False,
                 id='unexpected-error-after-rejection-is-fatal'),
])
def test_peer_distinguishes_rejected_stream_disconnects_from_server_failures(
        monkeypatch, separator, fail_first_chunk, error, expected_disconnect):
    wire = line(done('', done_reason='length', prompt_eval_count=17, eval_count=0))
    first, remaining = wire[:20], wire[20:]
    failed_frame = (b'%x' % len(first) + b'\r\n' + first + separator if fail_first_chunk
                    else b'%x' % len(remaining) + b'\r\n' + remaining + b'\r\n')
    client_finished = threading.Event()
    failures = []
    sendall = socket.socket.sendall

    def fail_write(connection, body, flags=0):
        if body == failed_frame:
            if not fail_first_chunk:
                assert client_finished.wait(5), 'Client did not reject the damaged separator'
            failures.append(error)
            raise error
        return sendall(connection, body, flags)

    monkeypatch.setattr(socket.socket, 'sendall', fail_write)
    outcome = (nullcontext() if expected_disconnect else
               pytest.raises(AssertionError, match=type(error).__name__))
    disconnected = []
    with outcome:
        with peer(first, remaining, first_separator=separator,
                  disconnected=disconnected) as (endpoint, requests):
            try:
                result = StreamingTurn(OllamaChatStream(endpoint, timeout=5),
                                       {'model': 'm', 'input': 'x'}).run()
                assert result.status == 'failed' and result.terminal_status is None
                assert result.raw_evidence == () and len(requests) == 1
            finally:
                client_finished.set()
    assert failures == [error]
    assert disconnected == ([True] if expected_disconnect else [])


@pytest.fixture(scope="module")
def installed(tmp_path_factory):
    folder = tmp_path_factory.mktemp("ollama-wheel")
    target = folder / "installed"
    root = Path(__file__).resolve().parents[1]
    for operation, args in (
        ("wheel", ["--no-build-isolation", "--wheel-dir", folder, root]),
        ("install", ["--target", target, "--find-links", folder, "plaino"]),
    ):
        subprocess.run([sys.executable, "-B", "-m", "pip", operation, "--no-index", "--no-deps",
                        "--no-cache-dir", *args], cwd=folder, check=True, timeout=90)
    return target


HOST = """
import sys
from pathlib import Path
from plaino import ollama_stream
from plaino.store import TurnStore
from plaino.streaming_store import DurableStreamingTurnRunner, DurableStreamingTurnError

assert Path(ollama_stream.__file__).resolve().is_relative_to(Path(sys.argv[1]))
def display(output):
    if output.event_type == 'response.output_text.delta':
        print(output.event.text, end='', flush=True)

with TurnStore('chat.sqlite') as store:
    runner = DurableStreamingTurnRunner(ollama_stream.OllamaChatStream(sys.argv[2], timeout=5), store)
    try:
        result = runner.run('chat', 'new', instructions='current', model='selected', on_output=display)
    except DurableStreamingTurnError as error:
        assert error.code == 'stream_unknown' and not error.evidence_write_failed
        assert error.stream_result.status == 'failed' and error.stream_result.terminal_status is None
        sys.exit(3)
    assert result.stream_result.status == 'completed'
"""


REENTRY = """
import os
from pathlib import Path
import plaino
from plaino.cli import main
from plaino.ollama_stream import OllamaChatStream
from plaino.session import TurnRunner
from plaino.store import TurnStore
from plaino.tools import ToolRegistry

assert Path(plaino.__file__).resolve().is_relative_to(Path(os.environ['PYTHONPATH']))

def local(*, base_url, timeout, api_key):
    return OllamaChatStream(base_url, timeout=timeout)

raise SystemExit(main(components=lambda state: (local, ToolRegistry, TurnRunner, TurnStore)))
"""


def run_installed(target, folder, *args, expected=0):
    env = dict(os.environ, PYTHONPATH=str(target), TEST_CHAT_KEY="loopback-only-key")
    result = subprocess.run([sys.executable, "-B", "-S", "-P", "-W", "error", "-X", "utf8", *args],
                            cwd=folder, env=env, capture_output=True, encoding="utf-8", timeout=20)
    print(result.stdout, end="", flush=True)
    print(result.stderr, end="", file=sys.stderr, flush=True)
    assert result.returncode == expected, (result.stdout, result.stderr)
    return result


PRIOR = [{"role": "user", "content": "old"}, {"role": "assistant", "content": "saved"}]
NEW = {"role": "user", "content": "new"}


def continue_saved(target, folder, records, *, drop=False):
    with peer(*(line(record) for record in records), drop=drop) as (endpoint, requests):
        options = ["--state", "chat.sqlite", "--base-url", endpoint, "--model", "selected",
                   "--api-key-env", "TEST_CHAT_KEY", "--timeout", "5"]
        seed = run_installed(target, folder, "-m", "plaino.cli", *options, "--instructions", "expired", "old")
        assert seed.stdout == "saved\n"
        result = run_installed(target, folder, "-c", HOST, target, endpoint, expected=3 if drop else 0)
        if drop:
            retry = run_installed(target, folder, "-c", REENTRY, *options, "--durable-stream", "retry", expected=1)
            assert "retained outcomes require inspection" in retry.stderr
            assert not retry.stdout
        assert [request[0] for request in requests] == ["/responses", "/api/chat"]
        assert requests[1] == ("/api/chat", {"model": "selected", "stream": True, "messages": [
            {"role": "system", "content": "current"}, *PRIOR, NEW,
        ]}, None)
    path = folder / "chat.sqlite"
    with closing(sqlite3.connect(path)) as database:
        count, = database.execute(
            "SELECT count(*) FROM events WHERE session_id='chat' AND kind='published'"
        ).fetchone()
        assert count == (1 if drop else 2)
    with TurnStore(path, read_only=True) as store:
        history = prepare_conversation_history(store.messages("chat"))
        initial, continuation = DurableStreamingTurnRunner(OllamaChatStream(endpoint), store).recover("chat")
        assert initial["status"] == "published"
    return result.stdout, history, continuation


def test_installed_cli_history_to_local_chat(installed, tmp_path):
    records = [done("continued ", done=False),
               done("local answer", done_reason="stop", prompt_eval_count=17, eval_count=4, total_duration=123)]
    output, history, turn = continue_saved(installed, tmp_path, records)
    assert output == "continued local answer"
    assert history == [*PRIOR, NEW, {"role": "assistant", "content": output}]
    assert turn["status"] == "published"
    stream = turn["response"]["stream"]
    assert stream["response_id"].startswith("local:ollama:")
    first, final_preview, terminal = stream["raw_evidence"]
    assert first["provider_evidence"] == records[0]
    assert final_preview["provider_evidence"] == terminal["provider_evidence"] == records[1]
    assert "usage" not in final_preview and "response" not in final_preview
    assert terminal["response"]["usage"] == {"input_tokens": 17, "output_tokens": 4}
    assert stream["telemetry"]["usage"] == {"input_tokens": 17, "output_tokens": 4, "cached_tokens": None}


def test_dropped_local_stream_blocks_reentry(installed, tmp_path):
    records = [done("partial local answer", done=False)]
    output, history, turn = continue_saved(installed, tmp_path, records, drop=True)
    assert output == "partial local answer" and history == PRIOR
    assert turn["status"] == "needs_reconciliation" and turn["unknown"] == "model_or_evidence"
    assert turn["response"] is None
    effects = {effect["tool_call"]["type"]: effect for effect in turn["effects"]}
    assert effects["model_request"]["status"] == effects["stream_publication"]["status"] == "unknown"
    observation = effects["stream_evidence"]["tool_call"]["arguments"]["observation"]
    assert observation["status"] == "failed" and observation["terminal_status"] is None
    assert [event["provider_evidence"] for event in observation["raw_evidence"]] == records



TEXT_PARTS_HOST = r"""
from copy import deepcopy
import os
from pathlib import Path
import sys
from unittest.mock import patch
import plaino
from plaino.ollama_stream import OllamaChatStream

assert Path(plaino.__file__).resolve().is_relative_to(Path(os.environ['PYTHONPATH']))
request = {'model': 'selected', 'instructions': 'Use "3.14"\n雪', 'input': [
    {'role': 'system', 'content': [{'type': 'input_text', 'text': ''}]},
    {'role': 'user', 'content': 'prior'},
    {'type': 'message', 'role': 'assistant', 'content': [
        {'type': 'input_text', 'text': ' saved'}, {'type': 'input_text', 'text': ' '}]},
    {'role': 'user', 'content': [{'type': 'input_text', 'text': ' quote: "é"'},
        {'type': 'input_text', 'text': ''}, {'type': 'input_text', 'text': '\n\\雪 '}]},
]}
original = deepcopy(request)
adapter = OllamaChatStream(sys.argv[1], max_request_bytes=int(sys.argv[2]))
with patch('http.client.HTTPConnection', side_effect=AssertionError('Premature HTTP')):
    admitted = adapter.validate_request(request)
    request['input'][2]['content'][0]['text'] = 'changed caller part'
    request['input'][2]['content'].append({'type': 'input_text', 'text': 'extra'})
    request['input'][0]['role'] = 'user'
    request['input'].append({'role': 'user', 'content': 'extra message'})
    assert admitted == original
    too_small = OllamaChatStream(sys.argv[1], max_request_bytes=int(sys.argv[2]) - 1)
    for operation in (too_small.validate_request, too_small.stream):
        try:
            operation(admitted)
        except ValueError as error:
            assert 'byte limit' in str(error)
        else:
            raise AssertionError('Accepted an oversized native POST')
    adapter.stream(admitted).close()
    stream = adapter.stream(admitted)
    admitted['input'][3]['content'][0]['text'] = 'changed after stream creation'
events = list(stream)
assert events[-1]['type'] == 'response.completed'
print(events[-1]['response']['output'][0]['content'][0]['text'])
"""


def test_installed_text_parts_are_detached_and_native_byte_bounded(installed, tmp_path):
    expected = {'model': 'selected', 'messages': [
        {'role': 'system', 'content': 'Use "3.14"\n雪'},
        {'role': 'system', 'content': ''}, {'role': 'user', 'content': 'prior'},
        {'role': 'assistant', 'content': ' saved '},
        {'role': 'user', 'content': ' quote: "é"\n\\雪 '},
    ], 'stream': True}
    wire = json.dumps(expected, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    captured = []
    with peer(line(done('Atomic answer.')), wire_requests=captured) as (endpoint, requests):
        result = run_installed(installed, tmp_path, '-c', TEXT_PARTS_HOST, endpoint, str(len(wire)))
        assert result.stdout == 'Atomic answer.\n' and result.stderr == ''
        assert requests == [('/api/chat', expected, None)]
        assert captured == [wire]
    print(f'Native POST: {len(wire)} bytes accepted once; {len(wire) - 1} refused before HTTP.')


GOVERNING_HOST = r"""
import os
from pathlib import Path
import sys
import plaino
from plaino.authority import propose
from plaino.context import Record, Source, select
from plaino.evidence_store import EvidenceStore
from plaino.governing_state import GoverningStore

assert Path(plaino.__file__).resolve().is_relative_to(Path(os.environ['PYTHONPATH']))
revision = int(sys.argv[1])
store = GoverningStore('rules.sqlite')
authority = store.load('release')
assert authority.revision == revision - 1
text = 'Use Python 3.13' if revision == 1 else 'Use Python 3.14'
record = Record(Source('release', 'python', str(revision), 'user'), text)
decision = Record(Source('release', 'approval', str(revision), 'user'), 'Adopt ' + text)
store.record_proposal(str(revision), propose(authority, 'python', select(record, start=0, end=len(text))), original_record=record)
store.adopt('release', str(revision), expected_revision=revision - 1,
            decision=select(decision, start=0, end=len(decision.text)), current_record=record)
if revision == 1:
    EvidenceStore('archive.sqlite', allowed_scopes=['old']).archive([
        Record(Source('old', 'notes', 'r1', 'user'), 'Use Python 3.13\nUnselected tail.'),
    ])
"""


QUOTE_SOURCE = {'scope': 'old', 'key': 'notes', 'revision': 'r1', 'role': 'user'}
QUOTE = ('{"kind":"evidence","source":{"scope":"old","key":"notes",'
         '"revision":"r1","role":"user"},"start":0,"end":15,"text":"Use Python 3.13"}')
SEED = [{'role': 'user', 'content': 'Current target?'}, {'role': 'assistant', 'content': 'saved'}]
ANSWER = 'Archived 3.13; current 3.14.'


def seed_governed(target, folder, endpoint):
    run_installed(target, folder, '-c', GOVERNING_HOST, '1')
    options = ['--durable-stream', '--state', 'chat.sqlite', '--session-id', 'chat',
               '--governing-state', 'rules.sqlite', '--project-scope', 'release',
               '--base-url', endpoint, '--model', 'selected', '--api-key-env', 'TEST_CHAT_KEY', '--timeout', '5']
    seed = run_installed(target, folder, '-m', 'plaino.cli', *options, 'Current target?')
    assert seed.stdout == 'saved\n' and seed.stderr == ''
    run_installed(target, folder, '-c', GOVERNING_HOST, '2')
    return options


def selected_options():
    return ['--evidence-archive', 'archive.sqlite', '--evidence-scope', 'old', '--archive-evidence',
            json.dumps({**QUOTE_SOURCE, 'start': 0, 'end': 15})]


def governed_request():
    return {'model': 'selected', 'instructions': 'Use Python 3.14', 'stream': True, 'input': [
        {'role': message['role'], 'content': [{'type': 'input_text', 'text': message['content']}]}
        for message in [{'role': 'user', 'content': QUOTE}, *SEED,
                        {'role': 'user', 'content': 'Historical target?'}]
    ]}


def inspect_governed(folder, *, publications, turns):
    from plaino.governing_state import GoverningStore

    with closing(sqlite3.connect(folder / 'chat.sqlite')) as database:
        proposals = [json.loads(row[0]) for row in database.execute(
            "SELECT request_json FROM turns WHERE session_id='chat' ORDER BY rowid")]
        assert len(proposals) == turns
        assert database.execute("SELECT count(*) FROM events WHERE session_id='chat' AND kind='published'").fetchone() == (publications,)
        assert database.execute("SELECT json_extract(request_json,'$.context.binding.authority_revision') FROM turns WHERE session_id='chat' ORDER BY rowid DESC LIMIT 1").fetchone() == (2,)
        assert database.execute("SELECT json_extract(request_json,'$.context.provenance[1].source.revision') FROM turns WHERE session_id='chat' ORDER BY rowid LIMIT 1 OFFSET 1").fetchone() == ('r1',)
    retained = proposals[1]
    assert retained['request'] == governed_request()
    context = retained['context']
    assert context['binding'] == {'project_scope': 'release', 'session_scope': 'chat', 'authority_revision': 2}
    assert context['request'] == {key: value for key, value in governed_request().items() if key != 'stream'}
    assert context['origins'] == ['governing', 'selected', 'recent', 'recent', 'current_input']
    assert context['provenance'][1] == {
        'item_index': 1, 'kind': 'evidence', 'source': QUOTE_SOURCE, 'start': 0, 'end': 15,
        'request_path': ['input', 0, 'content', 0, 'text'], 'request_start': 0, 'request_end': len(QUOTE),
    }
    with closing(sqlite3.connect(folder / 'archive.sqlite')) as database:
        assert database.execute('SELECT original_text FROM plaino_evidence_records').fetchall() == [('Use Python 3.13\nUnselected tail.',)]
    authority = GoverningStore(folder / 'rules.sqlite', read_only=True).load('release')
    assert authority.revision == 2
    assert [change.proposal.passage.text for change in authority.history] == ['Use Python 3.13', 'Use Python 3.14']
    assert [change.decision.text for change in authority.history] == ['Adopt Use Python 3.13', 'Adopt Use Python 3.14']
    assert [passage.text for passage in authority.instructions] == ['Use Python 3.14']
    return proposals


def test_installed_governed_cli_uses_selected_quote(installed, tmp_path):
    with peer(line(done(ANSWER))) as (endpoint, requests):
        options = seed_governed(installed, tmp_path, endpoint)
        result = run_installed(installed, tmp_path, '-c', REENTRY, *options,
                               *selected_options(), 'Historical target?')
        assert result.stdout == ANSWER + '\n' and result.stderr == ''
        later = run_installed(installed, tmp_path, '-c', REENTRY, *options, 'Still current?')
        assert later.stdout == ANSWER + '\n' and later.stderr == ''
        assert [request[0] for request in requests] == ['/responses', '/api/chat', '/api/chat']
        assert requests[0][1] == {'model': 'selected', 'instructions': 'Use Python 3.13', 'stream': True,
                                 'input': [{'role': 'user', 'content': [{'type': 'input_text', 'text': 'Current target?'}]}]}
        assert requests[1] == ('/api/chat', {'model': 'selected', 'stream': True, 'messages': [
            {'role': 'system', 'content': 'Use Python 3.14'}, {'role': 'user', 'content': QUOTE},
            *SEED, {'role': 'user', 'content': 'Historical target?'},
        ]}, None)
        published = [*SEED, {'role': 'user', 'content': 'Historical target?'},
                     {'role': 'assistant', 'content': ANSWER}]
        assert requests[2] == ('/api/chat', {'model': 'selected', 'stream': True, 'messages': [
            {'role': 'system', 'content': 'Use Python 3.14'}, *published,
            {'role': 'user', 'content': 'Still current?'},
        ]}, None)
    proposals = inspect_governed(tmp_path, publications=3, turns=3)
    assert proposals[2]['context']['origins'] == ['governing', *(['recent'] * 4), 'current_input']
    with TurnStore(tmp_path / 'chat.sqlite', read_only=True) as store:
        assert prepare_conversation_history(store.messages('chat')) == [
            *published, {'role': 'user', 'content': 'Still current?'}, {'role': 'assistant', 'content': ANSWER},
        ]
    print('Observed /responses=1, /api/chat=2, publications=3, authority_revision=2, selected_revision=r1.')


def test_installed_governed_local_interruption_preserves_fence(installed, tmp_path):
    record = done('partial local answer', done=False)
    with peer(line(record), drop=True) as (endpoint, requests):
        options = seed_governed(installed, tmp_path, endpoint)
        failed = run_installed(installed, tmp_path, '-c', REENTRY, *options,
                               *selected_options(), 'Historical target?', expected=1)
        assert failed.stdout == 'partial local answer'
        assert 'displayed text is partial' in failed.stderr and 'No automatic retry' in failed.stderr
        before = inspect_governed(tmp_path, publications=1, turns=2)
        status = run_installed(installed, tmp_path, '-c', REENTRY, '--state', 'chat.sqlite',
                               '--session-id', 'chat', '--durable-stream', '--state-status')
        assert 'needs_reconciliation' in status.stdout and status.stderr == ''
        retry = run_installed(installed, tmp_path, '-c', REENTRY, *options, 'retry', expected=1)
        assert retry.stdout == '' and 'retained outcomes require inspection; no work sent' in retry.stderr
        assert [request[0] for request in requests] == ['/responses', '/api/chat']
        assert requests[1] == ('/api/chat', {'model': 'selected', 'stream': True, 'messages': [
            {'role': 'system', 'content': 'Use Python 3.14'}, {'role': 'user', 'content': QUOTE},
            *SEED, {'role': 'user', 'content': 'Historical target?'},
        ]}, None)
    assert inspect_governed(tmp_path, publications=1, turns=2) == before
    with closing(sqlite3.connect(tmp_path / 'chat.sqlite')) as database:
        assert database.execute("SELECT count(*) FROM effects e JOIN turns t USING (turn_id) WHERE t.session_id='chat' AND e.result_json IS NULL AND json_extract(e.tool_call_json,'$.type')='model_request'").fetchone() == (1,)
    with TurnStore(tmp_path / 'chat.sqlite', read_only=True) as store:
        assert prepare_conversation_history(store.messages('chat')) == SEED
        seed, failed = DurableStreamingTurnRunner(OllamaChatStream(endpoint), store).recover('chat')
    assert seed['status'] == 'published' and failed['status'] == 'needs_reconciliation'
    assert failed['response'] is None and failed['request'] == before[1]
    effects = {effect['tool_call']['type']: effect for effect in failed['effects']}
    assert effects['model_request']['status'] == 'unknown'
    assert effects['model_request']['tool_call']['arguments'] == governed_request()
    observation = effects['stream_evidence']['tool_call']['arguments']['observation']
    assert observation['status'] == 'failed' and observation['terminal_status'] is None
    assert len(observation['raw_evidence']) == 1
    preview = observation['raw_evidence'][0]
    assert preview['type'] == 'response.output_text.delta' and preview['delta'] == 'partial local answer'
    assert preview['provider_evidence'] == record and preview['response_id'].startswith('local:ollama:')
    print('Observed /api/chat=1, publications=1, unresolved model attempts=1; retry sent nothing.')


def test_installed_textless_length_retains_one_terminal(installed, tmp_path):
    record = done('', done_reason='length', prompt_eval_count=17, eval_count=0)
    with peer(line(record)) as (endpoint, requests):
        run_installed(installed, tmp_path, '-c', r"""
import os, sys
from pathlib import Path
import plaino
from plaino.ollama_stream import OllamaChatStream
from plaino.streaming_turn import StreamingTurn
assert Path(plaino.__file__).resolve().is_relative_to(Path(os.environ['PYTHONPATH']))
outputs = []
result = StreamingTurn(OllamaChatStream(sys.argv[1]), {'model': 'selected', 'input': 'x'},
                       on_output=outputs.append).run()
assert result.status == result.terminal_status == 'incomplete' and result.error is None
terminal, = result.raw_evidence
assert terminal['type'] == 'response.incomplete'
assert result.response_id.startswith('local:ollama:')
assert terminal['response_id'] == terminal['response']['id'] == result.response_id
assert terminal['provider_evidence'] == {'model': 'local-test', 'done': True,
    'done_reason': 'length', 'message': {'role': 'assistant', 'content': ''},
    'prompt_eval_count': 17, 'eval_count': 0}
assert terminal['response']['model'] == 'local-test'
assert terminal['response']['incomplete_details'] == {'reason': 'length'}
assert terminal['response']['usage'] == {'input_tokens': 17, 'output_tokens': 0}
assert terminal['response']['output'][0]['content'] == [{'type': 'output_text', 'text': ''}]
assert not any(output.event_type == 'response.output_text.delta' for output in outputs)
assert result.usage == {'input_tokens': 17, 'output_tokens': 0, 'cached_tokens': None}
print('One textless incomplete terminal; exact 17/0 usage; no delta or completion.')
""", endpoint)
        assert requests == [('/api/chat', {'model': 'selected', 'stream': True,
                                          'messages': [{'role': 'user', 'content': 'x'}]}, None)]


def journal_snapshot(path):
    with closing(sqlite3.connect(path)) as database:
        return tuple(database.iterdump())


def retained_attempt(path):
    with closing(sqlite3.connect(path)) as database:
        turn_id, = database.execute('SELECT turn_id FROM turns ORDER BY rowid DESC LIMIT 1').fetchone()
        assert database.execute('SELECT response_json FROM turns WHERE turn_id=?', (turn_id,)).fetchone() == (None,)
        effects = database.execute('SELECT effect_id, tool_call_json, result_json FROM effects '
                                   'WHERE turn_id=? ORDER BY rowid', (turn_id,)).fetchall()
    model, publication, diagnostic = effects
    assert [json.loads(effect[1])['type'] for effect in effects] == [
        'model_request', 'stream_publication', 'stream_evidence']
    assert model[2] is publication[2] is None and diagnostic[2] is not None
    arguments = json.loads(diagnostic[1])['arguments']
    assert arguments['model_effect_id'] == model[0]
    return turn_id, effects, arguments['observation']


def incomplete_receipt(turn_id, effects, response_id):
    return {'session_id': 'chat', 'turn_id': turn_id,
            'effect_ids': [effects[0][0], effects[1][0]],
            'provider': {'status': 'incomplete', 'response_id': response_id,
                         'readback_id': 'loopback-terminal-and-sqlite-inspection'},
            'publication': {'status': 'not_published'},
            'authority': {'actor': 'local-operator', 'decision': 'allow_new_turn'}}


def test_installed_governed_empty_length_recovery(installed, tmp_path):
    record = done('', done_reason='length', prompt_eval_count=17, eval_count=0)
    path = tmp_path / 'chat.sqlite'
    sent = []
    with peer(line(record), sent_chunks=sent) as (endpoint, requests):
        options = seed_governed(installed, tmp_path, endpoint)
        failed = run_installed(installed, tmp_path, '-c', REENTRY, *options,
                               *selected_options(), 'Historical target?', expected=1)
        assert failed.stdout == '' and 'No automatic retry' in failed.stderr
        proposals = inspect_governed(tmp_path, publications=1, turns=2)
        turn_id, effects, observation = retained_attempt(path)
        assert observation['status'] == observation['terminal_status'] == 'incomplete'
        terminal, = observation['raw_evidence']
        assert terminal['type'] == 'response.incomplete' and terminal['provider_evidence'] == record
        response_id = observation['response_id']
        assert response_id.startswith('local:ollama:')
        assert terminal['response_id'] == terminal['response']['id'] == response_id
        assert terminal['response']['model'] == 'local-test'
        assert terminal['response']['incomplete_details'] == {'reason': 'length'}
        assert observation['telemetry']['usage'] == {'input_tokens': 17, 'output_tokens': 0, 'cached_tokens': None}
        with TurnStore(path, read_only=True) as store:
            assert prepare_conversation_history(store.messages('chat')) == SEED
        before = journal_snapshot(path)
        status_options = ['--state', 'chat.sqlite', '--durable-stream']
        status = run_installed(installed, tmp_path, '-m', 'plaino.cli', *status_options, '--state-status')
        pending = json.loads(status.stdout)['turns'][1]
        assert pending['turn_id'] == turn_id and pending['status'] == 'needs_reconciliation'
        assert [effect['effect_id'] for effect in pending['effects']] == [effect[0] for effect in effects]
        assert [effect['status'] for effect in pending['effects']] == ['unknown', 'unknown', 'observed']
        assert pending['effects'][2]['response_id'] == response_id
        assert journal_snapshot(path) == before and len(requests) == 2
        retry = run_installed(installed, tmp_path, '-c', REENTRY, *options, 'Do not send', expected=1)
        assert retry.stdout == '' and 'retained outcomes require inspection; no work sent.' in retry.stderr
        assert journal_snapshot(path) == before and len(requests) == 2
        receipt = incomplete_receipt(turn_id, effects, response_id)
        receipt_path = tmp_path / 'readback.json'
        receipt_path.write_text(json.dumps({**receipt, 'provider': {
            **receipt['provider'], 'response_id': 'local:ollama:wrong'}}), encoding='utf-8')
        reconcile = ['--state', 'chat.sqlite', '--reconcile-turn', turn_id, '--reconciliation', 'readback.json']
        rejected = run_installed(installed, tmp_path, '-m', 'plaino.cli', *reconcile, expected=1)
        assert rejected.stdout == '' and 'reconciliation rejected or not fully recorded' in rejected.stderr
        assert journal_snapshot(path) == before
        assert requests[0][0] == '/responses'
        assert requests[0][1]['instructions'] == 'Use Python 3.13'
        assert sent == [line(record)]
        with closing(sqlite3.connect(path)) as database:
            assert database.execute('SELECT count(*) FROM messages').fetchone() == (1,)
        assert requests == [requests[0], ('/api/chat', {'model': 'selected', 'stream': True, 'messages': [
            {'role': 'system', 'content': 'Use Python 3.14'}, {'role': 'user', 'content': QUOTE},
            *SEED, {'role': 'user', 'content': 'Historical target?'},
        ]}, None)]
        receipt_path.write_text(json.dumps(receipt), encoding='utf-8')
        reconciled = run_installed(installed, tmp_path, '-m', 'plaino.cli', *reconcile)
        settled = json.loads(reconciled.stdout)['turns'][1]
        assert settled['status'] == 'reconciled' and reconciled.stderr == ''
        assert all(effect['status'] == 'observed' for effect in settled['effects'])
        assert len(requests) == 2
        with closing(sqlite3.connect(path)) as database:
            assert database.execute("SELECT count(*) FROM events WHERE kind='published'").fetchone() == (1,)
            assert database.execute('SELECT count(*) FROM messages').fetchone() == (1,)
        fresh = run_installed(installed, tmp_path, '-m', 'plaino.cli', *options, 'Still current?')
        assert fresh.stdout == 'saved\n' and fresh.stderr == ''
        assert [request[0] for request in requests] == ['/responses', '/api/chat', '/responses']
        assert requests[2][1] == {'model': 'selected', 'instructions': 'Use Python 3.14', 'stream': True,
                                  'input': [{'role': message['role'], 'content': [
                                      {'type': 'input_text', 'text': message['content']}]}
                                      for message in [*SEED, {'role': 'user', 'content': 'Still current?'}]]}
        reopened = run_installed(installed, tmp_path, '-m', 'plaino.cli', *status_options, '--state-status')
        assert [turn['status'] for turn in json.loads(reopened.stdout)['turns']] == [
            'published', 'reconciled', 'published']
    final = inspect_governed(tmp_path, publications=2, turns=3)
    assert final[:2] == proposals
    assert final[2]['context']['origins'] == ['governing', 'recent', 'recent', 'current_input']
    with closing(sqlite3.connect(path)) as database:
        assert database.execute('SELECT count(*) FROM effects WHERE result_json IS NULL').fetchone() == (0,)
        assert database.execute("SELECT count(*) FROM effects WHERE json_extract(tool_call_json,'$.type')="
                                "'stream_reconciliation' AND result_json IS NOT NULL").fetchone() == (1,)
        assert database.execute('SELECT effect_id,tool_call_json,result_json FROM effects WHERE effect_id=?',
                                (effects[2][0],)).fetchone() == effects[2]
    with TurnStore(path, read_only=True) as store:
        assert prepare_conversation_history(store.messages('chat')) == [
            *SEED, {'role': 'user', 'content': 'Still current?'}, {'role': 'assistant', 'content': 'saved'}]
    print('Observed /api/chat=1, /responses=2, publications=2, reconciliation=1; cutoff unchanged.')


def test_installed_empty_stop_cannot_reconcile_as_length(installed, tmp_path):
    path = tmp_path / 'fresh.sqlite'
    with peer(line(done('', done_reason='stop'))) as (endpoint, requests):
        options = ['--state', 'fresh.sqlite', '--durable-stream']
        failed = run_installed(installed, tmp_path, '-c', REENTRY, *options, '--base-url', endpoint,
                               '--model', 'selected', '--anonymous', 'Fresh question?', expected=1)
        assert failed.stdout == '' and 'No automatic retry' in failed.stderr
        turn_id, effects, observation = retained_attempt(path)
        assert observation['status'] == 'failed' and observation['terminal_status'] is None
        assert observation['raw_evidence'] == [] and observation['response_id'] is None
        before = journal_snapshot(path)
        receipt = incomplete_receipt(turn_id, effects, 'local:ollama:fabricated')
        (tmp_path / 'readback.json').write_text(json.dumps(receipt), encoding='utf-8')
        rejected = run_installed(installed, tmp_path, '-m', 'plaino.cli', '--state', 'fresh.sqlite',
                                 '--reconcile-turn', turn_id, '--reconciliation', 'readback.json', expected=1)
        assert rejected.stdout == '' and 'reconciliation rejected or not fully recorded' in rejected.stderr
        status = run_installed(installed, tmp_path, '-m', 'plaino.cli', *options, '--state-status')
        pending, = json.loads(status.stdout)['turns']
        assert pending['status'] == 'needs_reconciliation'
        assert [effect['effect_id'] for effect in pending['effects']] == [effect[0] for effect in effects]
        assert [effect['status'] for effect in pending['effects']] == ['unknown', 'unknown', 'observed']
        assert journal_snapshot(path) == before and len(requests) == 1
    with closing(sqlite3.connect(path)) as database:
        assert database.execute('SELECT count(*) FROM effects WHERE result_json IS NULL').fetchone() == (2,)
        assert database.execute("SELECT count(*) FROM events WHERE kind='published'").fetchone() == (0,)
        assert database.execute('SELECT count(*) FROM messages').fetchone() == (0,)
        assert database.execute("SELECT count(*) FROM effects WHERE json_extract(tool_call_json,'$.type')="
                                "'stream_reconciliation'").fetchone() == (0,)
    print('Observed /api/chat=1, publications=0, reconciliation=0; two original effects remain unknown.')


@pytest.mark.parametrize('terminated', [True, False])
def test_installed_invalid_separator_rejects_later_records(installed, tmp_path, terminated):
    first = line(done('Version: ', done=False))
    disconnected = []
    with peer(first if terminated else first[:-1], line(done('3.14')),
              first_separator=b'XX', disconnected=disconnected) as (endpoint, requests):
        run_installed(installed, tmp_path, '-c', r"""
import os
from pathlib import Path
import sys
import plaino
from plaino.ollama_stream import OllamaChatStream
from plaino.responses import ResponsesProtocolError

assert Path(plaino.__file__).resolve().is_relative_to(Path(os.environ['PYTHONPATH']))
stream = OllamaChatStream(sys.argv[1], timeout=5).stream({'model': 'selected', 'input': 'Version?'})
if sys.argv[2] == 'True':
    preview = next(stream)
    assert preview['type'] == 'response.output_text.delta' and preview['delta'] == 'Version: '
try:
    next(stream)
except ResponsesProtocolError as error:
    assert str(error) == 'Invalid HTTP chunk-data separator'
    assert error.__cause__ is None
else:
    raise AssertionError('Damaged boundary admitted a record')
assert list(stream) == []
""", endpoint, str(terminated))
        assert [request[0] for request in requests] == ['/api/chat']
    assert disconnected == [True]


@pytest.mark.parametrize('framing', [
    {'chunked': False}, {'extension': b';name=value', 'first_separator': b'XX'},
])
def test_terminal_record_does_not_drain_unused_framing(framing):
    with peer(line(done('complete')), **framing) as (endpoint, requests):
        events = list(OllamaChatStream(endpoint).stream({'model': 'selected', 'input': 'Question?'}))
        assert [event['type'] for event in events] == ['response.output_text.delta', 'response.completed']
        assert events[-1]['response']['output'][0]['content'][0]['text'] == 'complete'
        assert len(requests) == 1


def test_installed_fresh_project_valid_split_chunks_publish_once(installed, tmp_path):
    check_fresh_split_chunks(installed, tmp_path, b'\r\n', published=1)


def test_installed_fresh_project_invalid_split_chunks_publish_none(installed, tmp_path):
    check_fresh_split_chunks(installed, tmp_path, b'XX', published=0)


def check_fresh_split_chunks(installed, folder, separator, *, published):
    run_installed(installed, folder, '-c', GOVERNING_HOST, '1')
    run_installed(installed, folder, '-c', GOVERNING_HOST, '2')
    with peer(line(done('Version: ', done=False)), line(done('3.14')),
              first_separator=separator, extension=b';name=value') as (endpoint, requests):
        result = run_installed(installed, folder, '-c', REENTRY, '--durable-stream', '--state',
                               'chat.sqlite', '--session-id', 'chat', '--governing-state', 'rules.sqlite',
                               '--project-scope', 'release', '--base-url', endpoint, '--model', 'selected',
                               '--api-key-env', 'TEST_CHAT_KEY', 'Version?', expected=0 if published else 1)
        assert result.stdout == ('Version: 3.14\n' if published else 'Version: ')
        assert result.stderr == '' if published else 'displayed text is partial' in result.stderr
        assert requests == [('/api/chat', {'model': 'selected', 'stream': True, 'messages': [
            {'role': 'system', 'content': 'Use Python 3.14'}, {'role': 'user', 'content': 'Version?'},
        ]}, None)]
    with closing(sqlite3.connect(folder / 'chat.sqlite')) as database:
        assert database.execute("SELECT count(*) FROM events WHERE session_id='chat' AND kind='published'").fetchone() == (published,)
        assert database.execute('SELECT count(*) FROM effects WHERE result_json IS NULL').fetchone() == (0 if published else 2,)
    with TurnStore(folder / 'chat.sqlite', read_only=True) as store:
        assert prepare_conversation_history(store.messages('chat')) == ([
            {'role': 'user', 'content': 'Version?'}, {'role': 'assistant', 'content': 'Version: 3.14'},
        ] if published else [])


def test_installed_governed_invalid_chunk_separator_blocks_publication(installed, tmp_path):
    record = done('Version: ', done=False)
    with peer(line(record), line(done('3.14')), first_separator=b'XX') as (endpoint, requests):
        options = seed_governed(installed, tmp_path, endpoint)
        failed = run_installed(installed, tmp_path, '-c', REENTRY, *options,
                               *selected_options(), 'Historical target?', expected=1)
        assert failed.stdout == 'Version: '
        assert 'displayed text is partial' in failed.stderr and 'No automatic retry' in failed.stderr
        before = inspect_governed(tmp_path, publications=1, turns=2)
        status = run_installed(installed, tmp_path, '-m', 'plaino.cli', '--state', 'chat.sqlite',
                               '--session-id', 'chat', '--durable-stream', '--state-status')
        assert 'needs_reconciliation' in status.stdout and status.stderr == ''
        pending = json.loads(status.stdout)['turns'][1]
        assert pending['status'] == 'needs_reconciliation'
        unknown_ids = {effect['effect_id'] for effect in pending['effects'] if effect['status'] == 'unknown'}
        retry = run_installed(installed, tmp_path, '-c', REENTRY, *options, 'retry', expected=1)
        assert retry.stdout == '' and 'retained outcomes require inspection; no work sent' in retry.stderr
        assert [request[0] for request in requests] == ['/responses', '/api/chat']
        assert requests[0][1] == {'model': 'selected', 'instructions': 'Use Python 3.13', 'stream': True,
                                 'input': [{'role': 'user', 'content': [{'type': 'input_text', 'text': 'Current target?'}]}]}
        assert requests[1] == ('/api/chat', {'model': 'selected', 'stream': True, 'messages': [
            {'role': 'system', 'content': 'Use Python 3.14'}, {'role': 'user', 'content': QUOTE},
            *SEED, {'role': 'user', 'content': 'Historical target?'},
        ]}, None)
    assert inspect_governed(tmp_path, publications=1, turns=2) == before
    with closing(sqlite3.connect(tmp_path / 'chat.sqlite')) as database:
        unresolved = database.execute(
            "SELECT turn_id, effect_id, json_extract(tool_call_json,'$.type') FROM effects "
            "WHERE result_json IS NULL ORDER BY 3"
        ).fetchall()
        assert [row[2] for row in unresolved] == ['model_request', 'stream_publication']
        assert {row[0] for row in unresolved} == {pending['turn_id']}
        assert {row[1] for row in unresolved} == unknown_ids
        retained = json.loads(database.execute(
            "SELECT tool_call_json FROM effects WHERE turn_id=? "
            "AND json_extract(tool_call_json,'$.type')='stream_evidence'", (pending['turn_id'],)
        ).fetchone()[0])['arguments']['observation']
        assert retained['status'] == 'failed' and retained['terminal_status'] is None
        assert [event['provider_evidence'] for event in retained['raw_evidence']] == [record]
        assert [event['delta'] for event in retained['raw_evidence']] == ['Version: ']
    with TurnStore(tmp_path / 'chat.sqlite', read_only=True) as store:
        assert prepare_conversation_history(store.messages('chat')) == SEED
        seed, failed = DurableStreamingTurnRunner(OllamaChatStream(endpoint), store).recover('chat')
    assert seed['status'] == 'published' and failed['status'] == 'needs_reconciliation'
    assert failed['response'] is None and failed['request'] == before[1]
    effects = {effect['tool_call']['type']: effect for effect in failed['effects']}
    assert effects['model_request']['status'] == effects['stream_publication']['status'] == 'unknown'
    assert effects['model_request']['tool_call']['arguments'] == governed_request()
    observation = effects['stream_evidence']['tool_call']['arguments']['observation']
    assert observation['status'] == 'failed' and observation['terminal_status'] is None
    assert len(observation['raw_evidence']) == 1
    preview = observation['raw_evidence'][0]
    assert preview['type'] == 'response.output_text.delta' and preview['delta'] == 'Version: '
    assert preview['provider_evidence'] == record and preview['response_id'].startswith('local:ollama:')
    print('Observed /responses=1, /api/chat=1, publications=1, unresolved effects=2; retry sent nothing.')
