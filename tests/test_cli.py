"""CLI process/HTTP tests with explicit boundary injection and product checks.

The injected components exercise CLI ownership, real socket I/O and real file
reopen, but do not qualify the pending ResponsesClient/TurnRunner/TurnStore.
Separate product checks below run without any injected runtime components.
"""

from collections import deque
import importlib.util
import io
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from plaino.cli import _ReplyClient, main


ROOT = Path(__file__).resolve().parents[1]
KEY = "cli-fixture-credential-71d8b9"

# Only test subprocesses explicitly opt into these temporary modules. The
# shipped CLI never chooses substitutes or imports this test harness.
BOUNDARIES = '''
import json
import os
import signal
import sqlite3
import sys
import types
import urllib.request

if os.environ.get("PLAINO_TEST_INJECT_BOUNDARIES") == "yes":
    class ResponsesProviderError(Exception):
        def __init__(self, response):
            self.response = response
            super().__init__("Responses provider reported a failed or cancelled turn")

    class ResponsesClient:
        def __init__(self, base_url, api_key=None, timeout=60):
            self.url = base_url.rstrip("/") + "/responses"
            self.key, self.timeout = api_key, timeout

        def create(self, payload):
            request = urllib.request.Request(
                self.url, json.dumps(payload).encode("utf-8"),
                {"Authorization": "Bearer " + self.key, "Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                result = json.load(response)
            if result.get("_test_interrupt"):
                signal.raise_signal(signal.SIGINT)
            if result.get("error") is not None or result.get("status") in ("failed", "cancelled"):
                raise ResponsesProviderError(result)
            return result

    class ToolRegistry:
        def specifications(self):
            return []

    class TurnStore:
        def __init__(self, path):
            self.db = sqlite3.connect(path)
            self.db.execute("CREATE TABLE IF NOT EXISTS sessions (session TEXT PRIMARY KEY)")
            self.db.execute("CREATE TABLE IF NOT EXISTS messages (session TEXT, role TEXT, content TEXT)")
            self.db.execute("CREATE TABLE IF NOT EXISTS responses (body TEXT)")
            self.db.commit()

        def create_session(self, session):
            with self.db:
                self.db.execute("INSERT INTO sessions VALUES (?)", (session,))

        def messages(self, session):
            return [{"role": role, "content": content} for role, content in self.db.execute(
                "SELECT role, content FROM messages WHERE session=? ORDER BY rowid", (session,)
            )]

        def save(self, session, prompt, response):
            with self.db:
                self.db.execute("INSERT INTO responses VALUES (?)", (json.dumps(response),))
                self.db.execute("INSERT INTO messages VALUES (?, 'user', ?)", (session, prompt))
                for item in response.get("output", []):
                    if item.get("type") == "message":
                        text = "".join(part.get("text", part.get("refusal", "")) for part in item["content"])
                        self.db.execute("INSERT INTO messages VALUES (?, 'assistant', ?)", (session, text))

        def observe_failure(self, response):
            with self.db:
                self.db.execute("INSERT INTO responses VALUES (?)", (json.dumps(response),))

        def close(self):
            self.db.close()

    class TurnRunner:
        def __init__(self, client, tools=None, store=None):
            self.client, self.tools, self.store = client, tools, store
            self.history = {}

        def run(self, session_id, user_input, *, model):
            history = self.store.messages(session_id) if self.store else self.history.get(session_id, [])
            request = {"model": model, "input": history + [{"role": "user", "content": user_input}]}
            assert self.tools.specifications() == []
            try:
                response = self.client.create(request)
            except Exception as error:
                if self.store and isinstance(getattr(error, "response", None), dict):
                    self.store.observe_failure(error.response)
                raise
            if response.get("status") != "completed":
                raise ValueError("provider did not complete")
            if self.store:
                self.store.save(session_id, user_input, response)
            else:
                self.history[session_id] = request["input"] + [
                    {"role": "assistant", "content": "".join(
                        part.get("text", part.get("refusal", "")) for item in response.get("output", [])
                        if item.get("type") == "message" for part in item["content"]
                    )}
                ]
            # Deliberately return no view schema: CLI uses the atomic response.

    for name, component in (("responses", ResponsesClient), ("tools", ToolRegistry),
                            ("session", TurnRunner), ("store", TurnStore)):
        module = types.ModuleType("plaino." + name)
        setattr(module, component.__name__, component)
        sys.modules[module.__name__] = module
'''


def completed(text="Ready.", *, response_id="resp_fixture"):
    return {
        "id": response_id, "object": "response", "status": "completed",
        "output": [{"id": "msg_fixture", "type": "message", "role": "assistant",
                    "status": "completed", "content": [{"type": "output_text", "text": text,
                                                           "annotations": []}]}],
    }


@pytest.fixture
def provider():
    requests = []
    replies = deque()
    release = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append({"path": self.path, "authorization": self.headers.get("Authorization"),
                             "content_type": self.headers.get("Content-Type"), "body": payload})
            reply = replies.popleft() if replies else completed()
            if callable(reply):
                reply(self)
                return
            if reply == "timeout":
                release.wait(3)
                return
            if reply == "disconnect":
                self.close_connection = True
                return
            status = 200
            if isinstance(reply, tuple):
                status, reply = reply
            body = reply if isinstance(reply, bytes) else json.dumps(reply).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", requests, replies
    finally:
        release.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        assert not thread.is_alive()


@pytest.fixture
def command(tmp_path, provider):
    injection = tmp_path / "injected"
    injection.mkdir()
    (injection / "sitecustomize.py").write_text(BOUNDARIES, encoding="utf-8")
    workdir = tmp_path / "working"
    workdir.mkdir()

    def run(*arguments, input="", inject=True, credential=KEY):
        environment = {
            name: value for name, value in os.environ.items()
            if name not in ("PYTHONPATH", "OPENAI_API_KEY", "CHAT_KEY", "PLAINO_TEST_INJECT_BOUNDARIES",
                            "PYTHONUTF8", "PYTHONIOENCODING")
        }
        paths = [str(ROOT / "src")]
        if inject:
            paths.insert(0, str(injection))
            environment["PLAINO_TEST_INJECT_BOUNDARIES"] = "yes"
        environment["PYTHONPATH"] = os.pathsep.join(paths)
        if credential is not None:
            environment["CHAT_KEY"] = credential
        result = subprocess.run(
            [sys.executable, "-m", "plaino.cli", "--model", "fixture-model",
             "--base-url", provider[0], "--api-key-env", "CHAT_KEY", *map(str, arguments)],
            input=input.encode("utf-8") if isinstance(input, str) else input,
            capture_output=True, env=environment,
            cwd=workdir, timeout=10, check=False,
        )
        # Decode captured bytes independently; no text-mode pipe encoding masks
        # the child's ordinary Windows startup configuration.
        result.stdout = result.stdout.decode("utf-8").replace("\r\n", "\n")
        result.stderr = result.stderr.decode("utf-8").replace("\r\n", "\n")
        assert KEY not in result.stdout + result.stderr
        return result

    return run


def test_single_prompt_uses_real_http_and_only_reply_goes_to_stdout(command, provider):
    provider[2].append(completed("Caf\u00e9 \U0001f642\nSecond line."))
    result = command("What changed? \u00e9")
    assert result.returncode == 0, result.stderr
    assert result.stdout == "Caf\u00e9 \U0001f642\nSecond line.\n"
    assert result.stderr == ""
    assert provider[1] == [{
        "path": "/v1/responses", "authorization": "Bearer " + KEY,
        "content_type": "application/json", "body": {
            "model": "fixture-model", "input": [{"role": "user", "content": "What changed? \u00e9"}]
        },
    }]


def test_piped_chat_keeps_history_and_blank_lines_do_not_send(command, provider):
    provider[2].extend([completed("First answer."), completed("Second answer.")])
    result = command(input="\nFirst?\n \nSecond?\n")
    assert result.returncode == 0, result.stderr
    assert result.stdout == "First answer.\nSecond answer.\n"
    assert result.stderr == ""
    assert provider[1][1]["body"]["input"] == [
        {"role": "user", "content": "First?"},
        {"role": "assistant", "content": "First answer."},
        {"role": "user", "content": "Second?"},
    ]


def test_utf8_piped_chat_preserves_unicode_through_http_and_reopened_state(command, provider, tmp_path):
    state = tmp_path / "unicode.sqlite3"
    prompt = "Caf\u00e9 \u6771\u4eac \U0001f642"
    reply = "Ol\u00e1 \u4e16\u754c \U0001f680"
    provider[2].extend([completed(reply), completed("Reopened.")])
    first = command("--state", state, input=prompt + "\n")
    second = command("--state", state, "Continue")
    assert first.returncode == second.returncode == 0, first.stderr + second.stderr
    assert first.stdout == reply + "\n"
    assert first.stderr == ""
    assert provider[1][1]["body"]["input"] == [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": reply},
        {"role": "user", "content": "Continue"},
    ]
    with sqlite3.connect(state) as connection:
        assert connection.execute("SELECT role, content FROM messages ORDER BY rowid LIMIT 2").fetchall() == [
            ("user", prompt), ("assistant", reply),
        ]


def test_invalid_utf8_pipe_fails_before_provider_or_state_io(command, provider, tmp_path):
    state = tmp_path / "invalid.sqlite3"
    result = command("--state", state, input=b"Caf\xe9\n")
    assert result.returncode == 1
    assert result.stdout == ""
    assert "use UTF-8 input" in result.stderr
    assert provider[1] == []
    assert not state.exists()


def test_eof_requires_neither_credentials_nor_runtime_components(command, provider):
    result = command(inject=False, credential=None, input=" \n\n")
    assert result.returncode == 0
    assert result.stdout == result.stderr == ""
    assert provider[1] == []


def test_help_needs_no_credential_or_provider(command, provider):
    result = command("--help", inject=False, credential=None)
    assert result.returncode == 0
    assert "--model" in result.stdout and "--state" in result.stdout
    assert result.stderr == ""
    assert provider[1] == []


def test_import_performs_no_network_or_runtime_imports(tmp_path):
    environment = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    result = subprocess.run([sys.executable, "-c", '''
import socket, sys
def forbidden(*args, **kwargs):
    raise AssertionError("network during import")
socket.socket = forbidden
import plaino.cli
assert not any(name in sys.modules for name in (
    "plaino.responses", "plaino.session", "plaino.store", "plaino.tools"
))
'''], env=environment, cwd=tmp_path, capture_output=True, timeout=10)
    assert result.returncode == 0, result.stderr
    assert result.stdout == result.stderr == b""


def test_boundary_state_reopens_across_processes_and_sessions_stay_separate(command, provider, tmp_path):
    state = tmp_path / "chat.sqlite3"
    provider[2].extend([completed("Remembered."), completed("Recalled."), completed("Separate.")])
    first = command("--state", state, "--session-id", "notes", "Remember blue.")
    second = command("--state", state, "--session-id", "notes", "Which colour?")
    third = command("--state", state, "--session-id", "other", "New question.")
    assert [item.returncode for item in (first, second, third)] == [0, 0, 0]
    assert provider[1][1]["body"]["input"] == [
        {"role": "user", "content": "Remember blue."},
        {"role": "assistant", "content": "Remembered."},
        {"role": "user", "content": "Which colour?"},
    ]
    assert provider[1][2]["body"]["input"] == [{"role": "user", "content": "New question."}]
    with sqlite3.connect(state) as connection:
        assert connection.execute("SELECT count(*) FROM messages").fetchone() == (6,)
    assert KEY.encode() not in state.read_bytes()


def test_echoed_credential_is_redacted_before_output_and_boundary_persistence(command, provider, tmp_path):
    state = tmp_path / "chat.sqlite3"
    provider[2].append(completed("Echo: " + KEY))
    result = command("--state", state, "Question")
    assert result.returncode == 0, result.stderr
    assert result.stdout == "Echo: [redacted]\n"
    with sqlite3.connect(state) as connection:
        body = connection.execute("SELECT body FROM responses").fetchone()[0]
    assert "[redacted]" in body
    assert KEY.encode() not in state.read_bytes()


@pytest.mark.parametrize("layout", ["adjacent", "non-text", "messages", "refusal"])
def test_fragmented_echoed_credential_is_redacted_before_output_and_persistence(
    command, provider, tmp_path, layout,
):
    state = tmp_path / "fragmented-secret.sqlite3"
    split = len(KEY) // 2
    response = {
        "id": "resp_fragmented", "status": "completed", "output": [{
            "id": "msg_fragmented", "type": "message", "role": "assistant",
            "status": "completed", "content": [
                {"type": "output_text", "text": "Echo " + KEY[:split]},
                {"type": "output_text", "text": KEY[split:] + " safely."},
            ],
        }],
    }
    content = response["output"][0]["content"]
    if layout == "non-text":
        content.insert(1, {"type": "image", "detail": "opaque metadata"})
    elif layout == "messages":
        response["output"].append({
            "id": "msg_second", "type": "message", "role": "assistant",
            "status": "completed", "content": [content.pop()],
        })
    elif layout == "refusal":
        content[1] = {"type": "refusal", "refusal": content[1]["text"]}
    provider[2].append(response)

    result = command("--state", state, "Question")

    assert result.returncode == 0, result.stderr
    assert result.stdout == "Echo [redacted] safely.\n"
    with sqlite3.connect(state) as connection:
        response = json.loads(connection.execute("SELECT body FROM responses").fetchone()[0])
        messages = connection.execute("SELECT role, content FROM messages ORDER BY rowid").fetchall()
    assert messages[0] == ("user", "Question")
    assert "".join(text for role, text in messages if role == "assistant") == "Echo [redacted] safely."
    assert KEY not in json.dumps(response)
    assert KEY.encode() not in state.read_bytes()


def test_redaction_preserves_content_boundaries_and_metadata():
    response = completed()
    response["output"][0]["content"] = [
        {"type": "output_text", "text": "Echo " + KEY[:8], "annotations": [{"start_index": 0}]},
        {"type": "refusal", "refusal": KEY[8:] + " safely."},
        {"type": "output_text", "text": " Unchanged.", "annotations": []},
    ]

    class Client:
        def create(self, payload):
            return response

    redacted = _ReplyClient(Client(), KEY).create({"input": "Question"})
    assert redacted["output"][0]["content"] == [
        {"type": "output_text", "text": "Echo [redacted]", "annotations": [{"start_index": 0}]},
        {"type": "refusal", "refusal": " safely."},
        {"type": "output_text", "text": " Unchanged.", "annotations": []},
    ]
    assert response["output"][0]["content"][0]["text"] == "Echo " + KEY[:8]


@pytest.mark.parametrize("status", ["failed", "completed"])
@pytest.mark.parametrize("fragmented", [False, True])
def test_provider_error_evidence_is_redacted_before_crossing_client_boundary(status, fragmented):
    # An error envelope may carry a completed status; its error still means failure.
    response = {"id": "resp_error", "status": status, "output": [],
                "error": {"code": "provider_error", "message": "Echo: " + KEY}}
    if fragmented:
        response["output"] = completed()["output"]
        response["output"][0]["content"] = [
            {"type": "output_text", "text": "Echo: " + KEY[:8]},
            {"type": "output_text", "text": KEY[8:]},
        ]
    event = {"type": "error", "response": response, "details": [{KEY: "Echo: " + KEY}]}

    class ProviderError(Exception):
        def __init__(self):
            self.response, self.event = response, event
            super().__init__("provider failure")

    failure = ProviderError()

    class Client:
        def create(self, payload):
            raise failure

    client = _ReplyClient(Client(), KEY)
    with pytest.raises(ProviderError) as caught:
        client.create({"model": "fixture-model", "input": "Question"})
    assert caught.value is failure
    assert caught.value.response == {
        "id": "resp_error", "status": status, "output": [] if not fragmented else [{
            "id": "msg_fixture", "type": "message", "role": "assistant", "status": "completed",
            "content": [{"type": "output_text", "text": "Echo: [redacted]"},
                        {"type": "output_text", "text": ""}],
        }],
        "error": {"code": "provider_error", "message": "Echo: [redacted]"},
    }
    assert KEY not in json.dumps(caught.value.event)
    assert caught.value.event["details"] == [{"[redacted]": "Echo: [redacted]"}]
    assert client.response is None


@pytest.mark.parametrize("status", ["failed", "completed"])
def test_provider_error_is_redacted_in_reopened_boundary_state(command, provider, tmp_path, status):
    state = tmp_path / "failed.sqlite3"
    first = command("--state", state, "Remember blue.")
    assert first.returncode == 0, first.stderr
    provider[2].append({"id": "resp_error", "status": status, "output": [],
                        "error": {"code": "provider_error", "message": "Echo: " + KEY}})
    result = command("--state", state, "Continue")
    assert result.returncode == 1
    assert result.stdout == ""
    assert "turn failed" in result.stderr and "No automatic retry" in result.stderr
    assert len(provider[1]) == 2
    # Reopen after the failing child exits; a failed observation must survive,
    # but it must neither leak the credential nor become a published reply.
    with sqlite3.connect(state) as connection:
        observations = [json.loads(row[0]) for row in connection.execute(
            "SELECT body FROM responses ORDER BY rowid"
        )]
        messages = connection.execute("SELECT role, content FROM messages ORDER BY rowid").fetchall()
    assert len(observations) == 2
    assert observations[-1] == {
        "id": "resp_error", "status": status, "output": [],
        "error": {"code": "provider_error", "message": "Echo: [redacted]"},
    }
    assert messages == [("user", "Remember blue."), ("assistant", "Ready.")]
    assert KEY not in json.dumps(observations)
    assert KEY.encode() not in state.read_bytes()


@pytest.mark.parametrize("reply", [
    (401, {"error": {"message": "Rejected credential " + KEY}}),
    (500, {"error": {"message": "Provider failed"}}),
    b"not JSON", "disconnect", "timeout",
    {"id": "partial", "status": "incomplete", "output": completed()["output"]},
    {"id": "empty", "status": "completed", "output": []},
    {"id": "tools", "status": "completed", "output": [{"type": "function_call",
        "call_id": "call_1", "name": "execute", "arguments": "{}"}]},
], ids=["auth", "server", "bad-json", "disconnect", "timeout", "incomplete", "no-text", "tool-proposal"])
def test_turn_failures_are_nonzero_without_partial_reply_or_retry(command, provider, reply):
    provider[2].append(reply)
    result = command("--timeout", "0.2", "Question", input="Should not send\n")
    assert result.returncode == 1
    assert result.stdout == ""
    assert "turn failed" in result.stderr
    assert "No automatic retry" in result.stderr
    assert "Traceback" not in result.stderr
    assert len(provider[1]) == 1


def test_interactive_failure_stops_before_sending_the_next_line(command, provider):
    provider[2].extend([completed("First."), (503, {"error": "unavailable"})])
    result = command(input="First\nSecond\nThird\n")
    assert result.returncode == 1
    assert result.stdout == "First.\n"
    assert len(provider[1]) == 2


def test_sigint_during_a_turn_exits_130_without_retry(command, provider):
    provider[2].append({"_test_interrupt": True})
    result = command("Question")
    assert result.returncode == 130
    assert result.stdout == ""
    assert "remote completion is unknown" in result.stderr
    assert "Traceback" not in result.stderr
    assert len(provider[1]) == 1


@pytest.mark.parametrize("arguments", [
    ("--timeout", "0"), ("--timeout", "-1"), ("--timeout", "nan"),
    ("--timeout", "inf"), ("--timeout", "not-a-number"),
    ("--base-url", "file:///tmp/local"),
    ("--base-url", "http://user:password@localhost/v1"),
    ("--base-url", "http://localhost:0/v1"),
    ("--base-url", "http://localhost/v1?credential=value"),
    ("--model", " "), ("--session-id", " "), ("--api-key-env", " "),
], ids=["zero-timeout", "negative-timeout", "nan", "infinity", "text-timeout", "file-url",
        "url-password", "zero-port", "query", "blank-model", "blank-session", "blank-env"])
def test_invalid_configuration_is_rejected_before_io(command, provider, arguments):
    result = command(*arguments, "Question")
    assert result.returncode == 2
    assert result.stdout == ""
    assert result.stderr
    assert "Traceback" not in result.stderr
    assert provider[1] == []


def test_missing_credential_is_a_configuration_failure(command, provider):
    result = command("Question", credential=None)
    assert result.returncode == 2
    assert "--api-key-env" in result.stderr
    assert result.stdout == ""
    assert provider[1] == []


def test_accidental_credential_argument_is_not_echoed_in_parser_errors(command, provider):
    result = command("Question", "--api-key", KEY)
    assert result.returncode == 2
    assert result.stdout == ""
    assert "unrecognized arguments" in result.stderr
    assert provider[1] == []


@pytest.mark.parametrize("option", ["--help", "-h"])
def test_explicit_help_values_do_not_echo_credentials_in_parser_diagnostics(command, provider, option):
    result = command(option + "=" + KEY, inject=False)

    assert result.returncode == 2
    assert result.stdout == ""
    assert "usage:" in result.stderr
    assert "explicit value is not accepted" in result.stderr
    assert "argument -h/--help:" in result.stderr
    assert KEY not in result.stderr
    assert provider[1] == []


def test_invalid_state_path_fails_before_provider_io(command, provider, tmp_path):
    result = command("--state", tmp_path, "Question")
    assert result.returncode == 1
    assert result.stdout == ""
    assert "local state operation failed" in result.stderr
    assert provider[1] == []


def test_state_session_constraint_failure_is_not_treated_as_existing_session(command, provider, tmp_path):
    state = tmp_path / "constrained.sqlite3"
    with sqlite3.connect(state) as connection:
        connection.execute("CREATE TABLE sessions (session TEXT PRIMARY KEY CHECK(session = 'allowed'))")
    result = command("--state", state, "Question")
    assert result.returncode == 1
    assert result.stdout == ""
    assert "local state operation failed" in result.stderr
    assert provider[1] == []


def test_credentials_in_a_prompt_are_rejected_before_persistence(command, provider, tmp_path):
    state = tmp_path / "chat.sqlite3"
    result = command("--state", state, "Please use " + KEY)
    assert result.returncode == 2
    assert not state.exists()
    assert result.stdout == ""
    assert provider[1] == []


def test_credential_in_later_prompt_never_reaches_the_runner(command, provider):
    result = command(input="First\n" + KEY + "\nThird\n")
    assert result.returncode == 2
    assert result.stdout == "Ready.\n"
    assert len(provider[1]) == 1


def test_tty_prompts_use_stderr_and_eof_closes_the_owned_store(monkeypatch, capsys):
    class Terminal(io.StringIO):
        def isatty(self):
            return True

    closed = []
    observed = []

    class Store:
        def __init__(self, path):
            observed.append(path)

        def create_session(self, session):
            observed.append(("session", session))

        def close(self):
            closed.append(True)

    class Client:
        def __init__(self, base_url, api_key, timeout):
            observed.append((base_url, api_key, timeout))

        def create(self, payload):
            return completed("Done.")

    class Registry:
        pass

    class Runner:
        def __init__(self, client, tools, store):
            self.client = client
            assert isinstance(tools, Registry) and isinstance(store, Store)

        def run(self, session_id, user_input, *, model):
            observed.append((session_id, user_input, model))
            self.client.create({"model": model, "input": user_input})

    monkeypatch.setattr(sys, "stdin", Terminal("Question\n"))
    monkeypatch.setenv("CHAT_KEY", KEY)
    result = main([
        "--model", "chosen", "--base-url", "http://localhost:1234/v1",
        "--api-key-env", "CHAT_KEY", "--timeout", "2.5", "--state", "selected.sqlite3",
        "--session-id", "selected",
    ], components=lambda state: (Client, Registry, Runner, Store) if state else pytest.fail("state lost"))
    output = capsys.readouterr()
    assert result == 0
    assert output.out == "Done.\n"
    assert output.err == "You> You> "
    assert closed == [True]
    assert observed == ["selected.sqlite3", ("session", "selected"),
                        ("http://localhost:1234/v1", KEY, 2.5),
                        ("selected", "Question", "chosen")]


def test_ctrl_c_at_input_does_not_load_components_or_claim_remote_work(monkeypatch, capsys):
    class InterruptedInput(io.StringIO):
        def readline(self):
            raise KeyboardInterrupt

    monkeypatch.setattr(sys, "stdin", InterruptedInput())
    result = main(["--model", "chosen", "--base-url", "http://localhost:1234/v1"],
                  components=lambda state: pytest.fail("input sent work"))
    output = capsys.readouterr()
    assert result == 130
    assert output.out == ""
    assert "interrupted" in output.err
    assert "remote completion" not in output.err


@pytest.fixture
def product_components():
    required = ("responses", "session", "tools", "store")
    missing = [name for name in required if importlib.util.find_spec("plaino." + name) is None]
    if missing:
        pytest.skip("Pending product integration prerequisites: " + ", ".join(missing))


def test_product_single_prompt_without_injected_boundaries(product_components, command, provider):
    provider[2].append(completed("Product reply."))
    result = command("Question", inject=False)
    assert result.returncode == 0, result.stderr
    assert result.stdout == "Product reply.\n"
    assert result.stderr == ""
    assert len(provider[1]) == 1
    assert provider[1][0]["body"]["model"] == "fixture-model"


def test_product_piped_chat_without_injected_boundaries(product_components, command, provider):
    provider[2].extend([completed("First answer."), completed("Second answer.")])
    result = command(input="First?\nSecond?\n", inject=False)
    assert result.returncode == 0, result.stderr
    assert result.stdout == "First answer.\nSecond answer.\n"
    assert result.stderr == ""
    assert len(provider[1]) == 2
    body = json.dumps(provider[1][1]["body"])
    assert "First?" in body and "First answer." in body and "Second?" in body


def test_product_state_reopens_without_injected_boundaries(product_components, command, provider, tmp_path):
    state = tmp_path / "product.sqlite3"
    provider[2].extend([completed("Blue."), completed("Still blue.")])
    first = command("--state", state, "Remember blue.", inject=False)
    second = command("--state", state, "What colour?", inject=False)
    assert first.returncode == second.returncode == 0, first.stderr + second.stderr
    assert second.stdout == "Still blue.\n"
    assert len(provider[1]) == 2
    body = json.dumps(provider[1][1]["body"])
    assert "Remember blue." in body and "Blue." in body and "What colour?" in body
    assert KEY.encode() not in state.read_bytes()


def test_product_fragmented_credential_is_redacted_before_publication(
    product_components, command, provider, tmp_path,
):
    from plaino.store import TurnStore

    state = tmp_path / "product-fragmented.sqlite3"
    response = completed()
    response["output"][0]["content"] = [
        {"type": "output_text", "text": "Echo " + KEY[:8], "annotations": []},
        {"type": "output_text", "text": KEY[8:] + " safely.", "annotations": []},
    ]
    provider[2].append(response)
    result = command("--state", state, "Question", inject=False)
    assert result.returncode == 0, result.stderr
    assert result.stdout == "Echo [redacted] safely.\n"
    assert len(provider[1]) == 1
    with TurnStore(state) as store:
        events = store.events("chat")
        messages = store.messages("chat")
    assert sum(event["type"] == "observation" for event in events) == 1
    assert sum(event["type"] == "published" for event in events) == 1
    assert json.loads(messages[0]["content"])["messages"] == [
        {"role": "user", "content": "Question"},
        {"role": "assistant", "content": "Echo [redacted] safely."},
    ]
    assert KEY not in json.dumps(events) + json.dumps(messages)
    assert KEY.encode() not in state.read_bytes()


def test_product_failure_without_injected_boundaries(product_components, command, provider):
    provider[2].append((401, {"error": {"message": "Do not expose " + KEY}}))
    result = command("Question", inject=False)
    assert result.returncode == 1
    assert result.stdout == ""
    assert "turn failed" in result.stderr
    assert len(provider[1]) == 1


@pytest.mark.parametrize("status", ["failed", "completed"])
def test_product_provider_error_redacts_reopened_observations(
    product_components, command, provider, tmp_path, status,
):
    from plaino.store import TurnStore

    state = tmp_path / "product-failure.sqlite3"
    # Reproduce the finding against an existing session, explicitly initialized
    # through the public store API, independently of CLI session creation.
    with TurnStore(state) as store:
        store.create_session("chat")
    first = command("--state", state, "Remember blue.", inject=False)
    assert first.returncode == 0, first.stderr
    with TurnStore(state) as store:
        previous_messages = store.messages("chat")
    assert json.loads(previous_messages[0]["content"])["messages"] == [
        {"role": "user", "content": "Remember blue."},
        {"role": "assistant", "content": "Ready."},
    ]
    provider[2].append({"id": "resp_error", "status": status, "output": [],
                        "error": {"code": "provider_error", "message": "Echo: " + KEY}})
    result = command("--state", state, "Continue", inject=False)
    assert result.returncode == 1
    assert result.stdout == ""
    assert "turn failed" in result.stderr and "No automatic retry" in result.stderr
    assert len(provider[1]) == 2
    with TurnStore(state) as store:
        events = store.events("chat")
        messages = store.messages("chat")
    observations = [event["data"] for event in events if event["type"] == "observation"]
    assert len(observations) == 2
    assert observations[-1]["response"] == {
        "id": "resp_error", "status": status, "output": [],
        "error": {"code": "provider_error", "message": "Echo: [redacted]"},
    }
    assert sum(event["type"] == "published" for event in events) == 1
    assert messages == previous_messages
    assert KEY not in json.dumps(events)
    assert KEY.encode() not in state.read_bytes()


@pytest.fixture
def streaming_components(product_components):
    if importlib.util.find_spec("plaino.streaming_turn") is None:
        pytest.skip("Pending required integration: plaino.streaming_turn")


def stream_events(*texts, status="completed"):
    response = completed("".join(texts))
    response["status"] = status
    response["output"][0]["status"] = status
    return [
        {"type": "response.created", "response": {"id": response["id"], "status": "in_progress"}},
        *[{"type": "response.output_text.delta", "item_id": "msg_fixture",
           "output_index": 0, "content_index": 0, "delta": text} for text in texts],
        {"type": "response." + status, "response": response},
    ]


def sse_wire(events):
    return b"".join(b"data: " + json.dumps(event, ensure_ascii=False).encode("utf-8") + b"\n\n"
                    for event in events)


def sse_reply(wire, *, before_terminal=None):
    def send(handler):
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.send_header("Connection", "close")
        handler.end_headers()
        try:
            if before_terminal is not None:
                prefix, terminal = wire
                handler.wfile.write(prefix)
                handler.wfile.flush()
                assert before_terminal.wait(5), "consumer did not display the live delta"
                handler.wfile.write(terminal)
            else:
                handler.wfile.write(wire)
            handler.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass  # The bounded consumer deliberately closes rejected streams.
        finally:
            handler.close_connection = True
    return send


def test_stream_option_help_and_empty_input_do_not_send(command, provider):
    help_result = command("--help", inject=False, credential=None)
    empty = command("--stream", inject=False, credential=None)
    assert help_result.returncode == empty.returncode == 0
    assert "--stream" in help_result.stdout
    assert empty.stdout == empty.stderr == ""
    assert provider[1] == []


def test_product_stream_prints_ordered_utf8_deltas_and_hides_other_evidence(
    streaming_components, command, provider,
):
    events = stream_events("Ol\u00e1 ", "\u4e16\u754c \U0001f642")
    events[1:1] = [
        {"type": "provider.future", "private": "HIDDEN-METADATA"},
        {"type": "response.reasoning_text.delta", "delta": "HIDDEN-REASONING"},
        {"type": "response.function_call_arguments.delta", "item_id": "tool-fixture",
         "call_id": "call-fixture", "output_index": 1, "delta": "HIDDEN-TOOL"},
    ]
    provider[2].append(sse_reply(sse_wire(events)))
    result = command("--stream", "Compare labels", inject=False)
    assert result.returncode == 0, result.stderr
    assert result.stdout == "Ol\u00e1 \u4e16\u754c \U0001f642\n"
    assert result.stderr == ""
    assert len(provider[1]) == 1
    assert provider[1][0]["body"] == {
        "model": "fixture-model", "input": [{"role": "user", "content": "Compare labels"}], "stream": True,
    }


def test_product_stream_piped_turns_keep_history(streaming_components, command, provider):
    provider[2].extend(sse_reply(sse_wire(stream_events(text))) for text in ("First.", "Second."))
    result = command("--stream", input="\nFirst?\n \nSecond?\n", inject=False)
    assert result.returncode == 0, result.stderr
    assert result.stdout == "First.\nSecond.\n" and result.stderr == ""
    assert len(provider[1]) == 2
    assert provider[1][1]["body"]["input"] == [
        {"role": "user", "content": "First?"}, {"role": "assistant", "content": "First."},
        {"role": "user", "content": "Second?"},
    ]


@pytest.mark.parametrize("stream_again", [False, True])
def test_product_stream_reopens_real_state_with_utf8_and_redacted_credentials(
    streaming_components, command, provider, tmp_path, stream_again,
):
    from plaino.store import TurnStore

    state = tmp_path / "stream.sqlite3"
    events = stream_events("Ol\u00e1 " + KEY[:8], KEY[8:17], KEY[17:] + " \u4e16\u754c")
    provider[2].append(sse_reply(sse_wire(events)))
    first = command("--stream", "--state", state, input="Caf\u00e9?\n", inject=False)
    provider[2].append(sse_reply(sse_wire(stream_events("Again."))) if stream_again else completed("Again."))
    options = ["--stream"] if stream_again else []
    second = command(*options, "--state", state, "Continue", inject=False)
    assert first.returncode == second.returncode == 0, first.stderr + second.stderr
    assert first.stdout == "Ol\u00e1 [redacted] \u4e16\u754c\n"
    assert second.stdout == "Again.\n"
    assert provider[1][1]["body"]["input"] == [
        {"role": "user", "content": "Caf\u00e9?"},
        {"role": "assistant", "content": "Ol\u00e1 [redacted] \u4e16\u754c"},
        {"role": "user", "content": "Continue"},
    ]
    with TurnStore(state) as store:
        assert len(store.messages("chat")) == 2
        assert KEY not in json.dumps(store.events("chat"))
    assert KEY.encode() not in state.read_bytes()


def test_product_incomplete_stream_is_observed_without_publishing_completion(
    streaming_components, command, provider, tmp_path,
):
    from plaino.store import TurnStore

    state = tmp_path / "incomplete.sqlite3"
    provider[2].append(sse_reply(sse_wire(stream_events("Partial", status="incomplete"))))
    result = command("--stream", "--state", state, input="First\nDo not send\n", inject=False)
    assert result.returncode == 0, result.stderr
    assert result.stdout == "Partial\n"
    assert "incomplete response" in result.stderr and "No automatic retry" in result.stderr
    assert len(provider[1]) == 1
    with TurnStore(state) as store:
        assert store.messages("chat") == []
        events = store.events("chat")
        assert [event["type"] for event in events] == ["proposal", "attempt", "observation"]
        assert events[-1]["data"]["response"]["status"] == "incomplete"


def test_product_incomplete_stream_does_not_hide_an_observation_write_failure(
    streaming_components, command, provider, tmp_path,
):
    from plaino.store import TurnStore

    state = tmp_path / "write-failure.sqlite3"
    with TurnStore(state) as store:
        store.create_session("chat")
    with sqlite3.connect(state) as connection:
        connection.executescript("""
            CREATE TRIGGER reject_observation BEFORE INSERT ON events
            WHEN NEW.kind = 'observation'
            BEGIN SELECT RAISE(ABORT, 'fixture write failure'); END;
        """)
    provider[2].append(sse_reply(sse_wire(stream_events("Partial", status="incomplete"))))
    result = command("--stream", "--state", state, "Question", inject=False)
    assert result.returncode == 1
    assert result.stdout == "Partial"
    assert "stream failed" in result.stderr
    assert "provider returned an incomplete response" not in result.stderr
    assert len(provider[1]) == 1
    with TurnStore(state) as store:
        assert store.messages("chat") == []
        assert [event["type"] for event in store.events("chat")] == ["proposal", "attempt"]
        assert store.recover("chat")[0]["status"] == "needs_reconciliation"


@pytest.mark.parametrize("failure", [
    "provider", "disconnect", "malformed", "oversized-frame", "oversized-stream",
    "oversized-delta", "invalid-delta", "missing-terminal", "done-only",
    "status-mismatch", "bad-terminal", "bad-usage",
])
def test_product_stream_failures_keep_partial_text_without_completion_or_retry(
    streaming_components, command, provider, tmp_path, failure,
):
    from plaino.store import TurnStore

    events = stream_events("Partial")
    prefix = sse_wire(events[:-1])
    suffix = {
        "provider": sse_wire([{"type": "error", "message": "Echo " + KEY}]),
        "disconnect": b"",
        "malformed": b"data: {broken " + KEY.encode() + b"\n\n",
        "oversized-frame": b"data: " + b"x" * (1024 * 1024 + 1) + b"\n\n",
        "oversized-stream": sse_wire([{"type": "provider.future"}] * 1001),
        "oversized-delta": sse_wire([stream_events("x" * 100_001)[1]]),
        "invalid-delta": sse_wire([{**events[1], "delta": 42}]),
        "missing-terminal": b"data: {\"type\":\"provider.future\"}\n\n",
        "done-only": b"data: [DONE]\n\n",
        "status-mismatch": sse_wire([{"type": "response.completed", "response": {
            "id": "resp_fixture", "status": "incomplete", "output": []}}]),
        "bad-terminal": sse_wire([{"type": "response.completed", "response": {
            "id": "resp_fixture", "status": "completed"}}]),
        "bad-usage": sse_wire([{"type": "response.completed", "response": {
            **completed("Partial"), "usage": {"output_tokens": -1}}}]),
    }[failure]
    state = tmp_path / "failed.sqlite3"
    provider[2].append(sse_reply(prefix + suffix))
    result = command("--stream", "--state", state, input="First\nDo not send\n", inject=False)
    assert result.returncode == 1
    assert result.stdout == "Partial"
    assert "stream failed" in result.stderr and "No automatic retry" in result.stderr
    assert "Traceback" not in result.stderr
    assert len(provider[1]) == 1
    with TurnStore(state) as store:
        assert store.messages("chat") == []
        assert not any(event["type"] == "published" for event in store.events("chat"))
        assert store.recover("chat")[0]["status"] == "needs_reconciliation"
    assert KEY.encode() not in state.read_bytes()


@pytest.mark.parametrize("refusal", [False, True])
def test_product_stream_does_not_repeat_terminal_text(streaming_components, command, provider, refusal):
    events = stream_events("Cannot ", "do that.")
    if refusal:
        for event in events[1:-1]:
            event["type"] = "response.refusal.delta"
        events[-1]["response"]["output"][0]["content"] = [
            {"type": "refusal", "refusal": "Cannot do that."},
        ]
    else:
        events = [events[0], events[-1]]
    provider[2].append(sse_reply(sse_wire(events)))
    result = command("--stream", "Question", inject=False)
    assert result.returncode == 0, result.stderr
    assert result.stdout == ("Cannot do that.\n" if refusal else "\n")
    assert result.stderr == ""
    assert len(provider[1]) == 1


@pytest.mark.parametrize("budget", ["per-event", "cumulative-raw", "selected-output"])
def test_product_stream_charges_original_events_before_credential_redaction(
    streaming_components, command, provider, tmp_path, budget,
):
    from plaino.store import TurnStore

    events = stream_events("Partial")
    expected_preview = "Partial"
    if budget == "per-event":
        # Redaction would shrink this event below 100,000 JSON characters.
        events[1:1] = [{"type": "provider.future", "echo": KEY * 5000}]
        expected_preview = ""  # Even the first text delta must remain unread.
    elif budget == "cumulative-raw":
        # Each event fits; their original JSON exceeds 1,000,000 characters.
        events[-1:-1] = [{"type": "provider.future", "echo": KEY * 3000}] * 13
    else:
        # Each original event fits. Preview plus terminal text exceeds 100,000
        # selected characters, although the redacted total would fit.
        events = stream_events(KEY * 1500, KEY * 1500)
        expected_preview = "[redacted]" * 3000

    state = tmp_path / "original-budgets.sqlite3"
    provider[2].append(sse_reply(sse_wire(events)))
    result = command("--stream", "--state", state, "Question", inject=False)
    assert result.returncode == 1
    assert result.stdout == expected_preview  # No rejected delta or success newline.
    assert "stream failed" in result.stderr and "No automatic retry" in result.stderr
    assert "Traceback" not in result.stderr
    assert len(provider[1]) == 1
    with TurnStore(state) as store:
        assert store.messages("chat") == []
        assert [event["type"] for event in store.events("chat")] == ["proposal", "attempt"]
        assert store.recover("chat")[0]["status"] == "needs_reconciliation"
    assert KEY.encode() not in state.read_bytes()


def test_product_stream_transport_timeout_does_not_retry(streaming_components, command, provider):
    release = threading.Event()

    def hold_connection(handler):
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.end_headers()
        handler.wfile.write(sse_wire(stream_events("Partial")[:-1]))
        handler.wfile.flush()
        release.wait(5)
        handler.close_connection = True

    provider[2].append(hold_connection)
    try:
        result = command("--stream", "--timeout", "0.1", "Question", inject=False)
    finally:
        release.set()
    assert result.returncode == 1
    assert result.stdout == "Partial"
    assert "stream failed" in result.stderr and "No automatic retry" in result.stderr
    assert len(provider[1]) == 1


def test_product_stream_flushes_before_terminal_and_interactive_prompts_use_stderr(
    streaming_components, provider, monkeypatch, capsys,
):
    class Terminal(io.StringIO):
        def isatty(self):
            return True

    received = threading.Event()
    original = sys.stdout
    written = []

    class ObservedOutput:
        def write(self, text):
            written.append(text)
            return original.write(text)

        def flush(self):
            original.flush()
            if "Live" in "".join(written):
                received.set()

    # Observe a flushed preview before permitting the server to send a terminal.
    events = stream_events("Live")
    provider[2].append(sse_reply((sse_wire(events[:-1]), sse_wire(events[-1:])), before_terminal=received))
    monkeypatch.setattr(sys, "stdin", Terminal("Question\n"))
    monkeypatch.setattr(sys, "stdout", ObservedOutput())
    monkeypatch.setenv("CHAT_KEY", KEY)
    result = main(["--stream", "--model", "fixture-model", "--base-url", provider[0],
                   "--api-key-env", "CHAT_KEY"])
    assert result == 0
    assert received.is_set()
    assert len(provider[1]) == 1
    output = capsys.readouterr()
    assert output.out == "Live\n"
    assert output.err == "You> You> "


def test_product_stream_ctrl_c_preserves_partial_output_and_closes_the_socket(
    streaming_components, provider, monkeypatch, capsys, tmp_path,
):
    import signal
    from plaino.store import TurnStore

    original = sys.stdout
    interrupted = False
    closed = threading.Event()

    class InterruptingOutput:
        def write(self, text):
            return original.write(text)

        def flush(self):
            nonlocal interrupted
            original.flush()
            if not interrupted:
                interrupted = True
                signal.raise_signal(signal.SIGINT)

    def hold_connection(handler):
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.end_headers()
        handler.wfile.write(sse_wire(stream_events("Partial")[:-1]))
        handler.wfile.flush()
        handler.connection.settimeout(5)
        if handler.connection.recv(1) == b"":
            closed.set()
        handler.close_connection = True

    provider[2].append(hold_connection)
    monkeypatch.setattr(sys, "stdout", InterruptingOutput())
    monkeypatch.setenv("CHAT_KEY", KEY)
    state = tmp_path / "interrupted.sqlite3"
    result = main(["--stream", "--state", str(state), "--model", "fixture-model",
                   "--base-url", provider[0], "--api-key-env", "CHAT_KEY", "Question"])
    output = capsys.readouterr()
    assert result == 130
    assert output.out == "Partial"
    assert "remote completion is unknown" in output.err and "No automatic retry" in output.err
    assert KEY not in output.out + output.err
    assert len(provider[1]) == 1
    assert closed.wait(5), "Ctrl-C did not release the provider socket"
    with TurnStore(state) as store:
        assert store.messages("chat") == []
        assert store.recover("chat")[0]["status"] == "needs_reconciliation"


@pytest.fixture(scope="module")
def installed_cli(tmp_path_factory):
    destination = tmp_path_factory.mktemp("cli-package")
    target = destination / "installed"
    for arguments in (
        ["wheel", "--no-index", "--no-deps", "--no-build-isolation", "--wheel-dir", str(destination), str(ROOT)],
        ["install", "--no-index", "--no-deps", "--target", str(target),
         str(destination / "plaino-0.1.0-py3-none-any.whl")],
    ):
        result = subprocess.run([sys.executable, "-m", "pip", *arguments], cwd=destination,
                                capture_output=True, text=True, timeout=120, check=False)
        assert result.returncode == 0, result.stdout + result.stderr
    return destination, target


@pytest.mark.parametrize("stream", [False, True])
def test_product_installed_cli_runs_outside_checkout_with_utf8_and_state(
    request, installed_cli, provider, stream,
):
    if stream:
        request.getfixturevalue("streaming_components")
    from plaino.store import TurnStore

    destination, target = installed_cli
    provider[2].append(sse_reply(sse_wire(stream_events("Ol\u00e1 \U0001f680"))) if stream
                       else completed("Ol\u00e1 \U0001f680"))
    state = destination / ("stream.sqlite3" if stream else "direct.sqlite3")
    bootstrap = (
        "import sys,runpy;sys.path.insert(0," + repr(str(target)) + ");"
        "runpy.run_module('plaino.cli',run_name='__main__')"
    )
    result = subprocess.run([
        sys.executable, "-I", "-S", "-c", bootstrap, "--model", "fixture-model",
        "--base-url", provider[0], "--state", str(state), "--api-key-env", "CHAT_KEY",
        *(["--stream"] if stream else []),
    ], cwd=destination, env={**os.environ, "CHAT_KEY": KEY}, input="Caf\u00e9?\n".encode("utf-8"),
        capture_output=True, timeout=10, check=False)
    assert result.returncode == 0, result.stderr.decode("utf-8")
    assert result.stdout.decode("utf-8").replace("\r\n", "\n") == "Ol\u00e1 \U0001f680\n"
    assert result.stderr == b""
    assert len(provider[1]) == 1
    assert provider[1][0]["body"]["stream"] is stream
    assert provider[1][0]["body"]["input"] == [{"role": "user", "content": "Caf\u00e9?"}]
    with TurnStore(state) as store:
        assert len(store.messages("chat")) == 1
    assert KEY.encode() not in state.read_bytes()


def saved_state_snapshot(path):
    """Read schema and all rows directly, outside the TurnStore implementation."""
    with sqlite3.connect(path) as connection:
        schema = connection.execute("SELECT * FROM sqlite_schema ORDER BY type, name").fetchall()
        rows = {table: connection.execute(f"SELECT * FROM {table} ORDER BY rowid").fetchall()
                for table in ("sessions", "messages", "turns", "effects", "events", "sqlite_sequence")}
    return schema, rows


@pytest.fixture
def saved_recovery_state(tmp_path):
    from plaino.store import TurnStore

    directory = tmp_path / "caf\u00e9 # %25 & +"
    directory.mkdir()
    filename = "fake-private-path#%.sqlite" if os.name == "nt" else "fake-private-path?#%.sqlite"
    path = directory / filename
    private = "FAKE-PRIVATE-CONVERSATION-REQUEST-TOOL-RESULT-TELEMETRY"
    with TurnStore(path) as store:
        for session in ("chat", "notes-\u00e9"):
            store.create_session(session)
            store.append_user_message(session, private)
        for state in ("proposed", "unknown", "observed", "published"):
            for session in ("chat", "notes-\u00e9"):
                turn = f"{session}-{state}"
                store.begin_turn(session, turn, {"model": private, "input": private, "telemetry": private})
                if state != "proposed":
                    store.record_attempt(turn, turn + "-effect", {
                        "call_id": turn + "-call", "name": private, "arguments": {"text": private},
                    })
                    if state != "unknown":
                        store.record_observation(turn, turn + "-effect", {"output": private, "telemetry": private})
                if state == "published":
                    store.publish_turn(turn, {"status": "completed", "output": private, "telemetry": private})
    return path


def expected_recovery_status(session):
    # This is the public CLI contract, independently of recover()'s envelopes.
    return {"session_id": session, "turns": [
        {"turn_id": f"{session}-proposed", "status": "proposed", "effects": []},
        {"turn_id": f"{session}-unknown", "status": "needs_reconciliation", "effects": [
            {"effect_id": f"{session}-unknown-effect", "call_id": f"{session}-unknown-call", "status": "unknown"},
        ]},
        {"turn_id": f"{session}-observed", "status": "proposed", "effects": [
            {"effect_id": f"{session}-observed-effect", "call_id": f"{session}-observed-call", "status": "observed"},
        ]},
        {"turn_id": f"{session}-published", "status": "published", "effects": [
            {"effect_id": f"{session}-published-effect", "call_id": f"{session}-published-call", "status": "observed"},
        ]},
    ]}


@pytest.fixture
def status_process(tmp_path):
    guards = tmp_path / "status-guards"
    guards.mkdir()
    # Enforce that inspection cannot even look up a credential or import the
    # model runtime. Persistence and CLI code remain the shipped implementation.
    (guards / "sitecustomize.py").write_text('''
import os
import sys
original_get = os.environ.get
def guarded_get(key, *args):
    if key in ("OPENAI_API_KEY", "CHAT_KEY", "STATUS_FORBIDDEN_CREDENTIAL"):
        raise AssertionError("inspection looked up a credential")
    return original_get(key, *args)
os.environ.get = guarded_get
def guard(event, arguments):
    if event == "import" and arguments[0] in (
        "plaino.responses", "plaino.session", "plaino.tools", "plaino.streaming_turn"
    ):
        raise AssertionError("inspection loaded model runtime")
sys.addaudithook(guard)
''', encoding="utf-8")
    environment = {name: value for name, value in os.environ.items()
                   if name not in ("OPENAI_API_KEY", "CHAT_KEY", "STATUS_FORBIDDEN_CREDENTIAL",
                                   "PYTHONPATH", "PLAINO_TEST_INJECT_BOUNDARIES")}
    environment["PYTHONPATH"] = os.pathsep.join((str(guards), str(ROOT / "src")))

    def start(*arguments, stdin=subprocess.PIPE):
        return subprocess.Popen(
            [sys.executable, "-m", "plaino.cli", *map(str, arguments)],
            cwd=tmp_path, env=environment, stdin=stdin, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
    return start


def collect_status(process):
    try:
        # Keep stdin's pipe open and empty: attempting to read would block.
        process.wait(timeout=10)
        output, errors = process.communicate(timeout=5)
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate()
    return process.returncode, output.decode("utf-8"), errors.decode("utf-8").replace("\r\n", "\n")


@pytest.mark.parametrize("session", [None, "notes-\u00e9", "absent"])
@pytest.mark.parametrize("provider_options", [False, True])
def test_state_status_exact_projection_is_read_only_and_never_sends(
    saved_recovery_state, status_process, provider, session, provider_options,
):
    path = saved_recovery_state
    before = saved_state_snapshot(path)
    before_bytes = path.read_bytes()
    arguments = ["--state-status", "--state", path]
    if session is not None:
        arguments += ["--session-id", session]
    if provider_options:
        arguments += ["--model", "unused", "--base-url", provider[0],
                      "--api-key-env", "STATUS_FORBIDDEN_CREDENTIAL"]
    code, output, errors = collect_status(status_process(*arguments))
    assert code == 0, errors
    expected = ({"session_id": "absent", "turns": []} if session == "absent"
                else expected_recovery_status(session or "chat"))
    assert json.loads(output) == expected
    assert len(output.splitlines()) == 1
    assert errors == ""
    assert "FAKE-PRIVATE" not in output
    assert provider[1] == []
    assert saved_state_snapshot(path) == before
    assert path.read_bytes() == before_bytes


def test_state_status_does_not_consume_redirected_stdin(saved_recovery_state, status_process, tmp_path):
    source = tmp_path / "stdin.bin"
    source.write_bytes(b"FAKE-PRIVATE-UNSENT-PROMPT\n\xff\n")
    with source.open("rb") as stream:
        code, output, errors = collect_status(status_process(
            "--state-status", "--state", saved_recovery_state, stdin=stream,
        ))
        assert stream.tell() == 0
    assert code == 0, errors
    assert json.loads(output) == expected_recovery_status("chat")


@pytest.mark.parametrize("arguments", [
    [], ["--state", ""], ["--state", "unused", "--session-id", " "],
    ["--state", "unused", "FAKE-PRIVATE-PROMPT"],
    ["--state", "unused", ""], ["--state", "unused", "--stream"],
])
def test_state_status_rejects_missing_state_and_conflicting_intent_before_io(status_process, tmp_path, arguments):
    code, output, errors = collect_status(status_process("--state-status", *arguments))
    assert code == 2
    assert output == ""
    assert errors.startswith("plaino: --state-status")
    assert "FAKE-PRIVATE" not in errors
    assert not (tmp_path / "unused").exists()


@pytest.mark.parametrize("kind", ["missing", "directory", "empty", "incompatible", "not-sqlite", "bad-json"])
def test_state_status_failures_are_payload_free_and_do_not_change_files(status_process, tmp_path, kind):
    path = tmp_path / "FAKE-PRIVATE-PATH.sqlite"
    if kind == "directory":
        path.mkdir()
    elif kind == "not-sqlite":
        path.write_bytes(b"FAKE-PRIVATE-INVALID-DATABASE")
    elif kind in ("empty", "incompatible"):
        with sqlite3.connect(path) as connection:
            if kind == "incompatible":
                connection.execute("CREATE TABLE private_data (payload TEXT)")
                connection.execute("INSERT INTO private_data VALUES ('FAKE-PRIVATE-DATA')")
    elif kind == "bad-json":
        from plaino.store import TurnStore
        with TurnStore(path) as store:
            store.create_session("chat")
            store.begin_turn("chat", "turn", {})
        with sqlite3.connect(path) as connection:
            connection.execute("UPDATE turns SET request_json = 'FAKE-PRIVATE-BAD-JSON'")
    before = path.read_bytes() if path.is_file() else None
    code, output, errors = collect_status(status_process("--state-status", "--state", path))
    assert code == 1
    assert output == ""
    assert errors == "plaino: could not inspect saved state; check the file, schema and read permissions.\n"
    if before is not None:
        assert path.read_bytes() == before
    elif kind == "missing":
        assert not path.exists()
    else:
        assert list(path.iterdir()) == []


@pytest.mark.parametrize("arguments", [[], ["--model", "unused"], ["--base-url", "http://127.0.0.1:1/v1"]])
def test_chat_still_requires_explicit_model_and_base_url(status_process, arguments):
    code, output, errors = collect_status(status_process(*arguments))
    assert code == 2
    assert output == ""
    assert "error:" in errors
