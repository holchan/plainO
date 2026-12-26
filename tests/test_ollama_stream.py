"""Loopback protocol and saved-turn composition tests for OllamaChatStream."""

from contextlib import closing, contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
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
def peer(*chunks, status=200, drop=False):
    requests = []
    errors = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, request, self.headers.get("Authorization")))
            if self.path == "/responses":
                reply = {"id": "seed", "status": "completed", "output": [{
                    "id": "seed-message", "type": "message", "role": "assistant",
                    "status": "completed", "content": [{"type": "output_text", "text": "saved"}],
                }]}
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(line(reply))
                return
            self.send_response(status)
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            if status == 307:
                self.send_header("Location", "/redirect")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            for chunk in chunks:
                self.wfile.write(b"%x\r\n" % len(chunk) + chunk + b"\r\n")
            if not drop:
                self.wfile.write(b"0\r\n\r\n")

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
                      {"input": [{"role": "developer", "content": "x"}]}, {"stream": False},
                      {"input": [{"role": "user", "content": [{"type": "input_text", "text": "x"}]}]}):
            with pytest.raises(UnsupportedCapability):
                list(adapter.stream({"model": "m", "input": "x", **extra}))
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
from plaino.cli import main
from plaino.ollama_stream import OllamaChatStream
from plaino.session import TurnRunner
from plaino.store import TurnStore
from plaino.tools import ToolRegistry

def local(*, base_url, timeout, api_key):
    return OllamaChatStream(base_url, timeout=timeout)

raise SystemExit(main(components=lambda state: (local, ToolRegistry, TurnRunner, TurnStore)))
"""


def run_installed(target, folder, *args, expected=0):
    env = dict(os.environ, PYTHONPATH=str(target), TEST_CHAT_KEY="loopback-only-key")
    result = subprocess.run([sys.executable, "-B", "-S", "-P", "-X", "utf8", *args],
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
