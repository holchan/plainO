"""Provider checks before direct submission, including a CLI journal across processes."""

from contextlib import closing
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from threading import Thread
from unittest.mock import Mock, PropertyMock

import pytest

from plaino.chat_completions import ChatCompletionsProvider
from plaino.composition import compose_host, preview_direct_request
from plaino.providers import ProviderCapabilities, ResponsesProvider, SnapshotLimits, UnsupportedCapability
from plaino.session import ToolObservations, TurnRunner
from plaino.tools import ToolRegistry


def response(text):
    return {"id": "resp_first", "object": "response", "status": "completed", "output": [{
        "type": "message", "role": "assistant", "status": "completed", "id": "msg_first",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }]}


class RecordingClient:
    def __init__(self):
        self.checks = []
        self.sends = []

    def validate_request(self, payload, *, streaming):
        assert streaming is False
        self.checks.append(payload)
        return payload

    def create(self, payload):
        self.sends.append(payload)
        return response("Saved answer")


def test_preview_is_detached_and_matches_first_direct_submission():
    client = RecordingClient()
    observations = ToolObservations()
    tools = ToolRegistry(observe=observations)
    runner = compose_host(client, tools=tools, tool_observations=observations).turns
    first = preview_direct_request(runner, "book", "Draft", model="first")
    assert first == {"model": "first", "input": [{"role": "user", "content": "Draft"}]}
    runner.run("book", "Draft", model="first")
    before = runner.store.events("book")
    tools.register("read", "Read note", {"type": "object", "properties": {}},
                   lambda: pytest.fail("unexpected dispatch"))
    expected = {"model": "next", "instructions": "", "tools": tools.specifications(), "input": [
        {"role": "user", "content": "Draft"}, {"role": "assistant", "content": "Saved answer"},
        {"role": "user", "content": "Revise"},
    ]}
    preview = preview_direct_request(runner, "book", "Revise", model="next", instructions="")
    assert client.checks == [first, expected]
    client.checks[-1]["input"].clear()
    assert preview == expected
    preview["tools"][0]["parameters"].clear()
    preview["input"][1]["content"] = "Edited"
    assert client.checks[-1]["tools"] == expected["tools"]
    adapter = ChatCompletionsProvider(client, capabilities=ProviderCapabilities(
        message_roles={"user", "assistant"}), instruction_role="developer")
    with pytest.raises(UnsupportedCapability) as caught:
        preview_direct_request(TurnRunner(adapter, tools, runner.store), "book", "Revise", model="next")
    assert caught.value.capability == "function_calls"
    assert runner.store.events("book") == before
    assert observations.events() == []
    assert client.sends == [first]
    runner.run("book", "Revise", model="next", instructions="")
    assert client.sends == [first, expected]


def test_bad_receipt_stops_before_validation():
    client = RecordingClient()
    runner = TurnRunner(client)
    runner.store.begin_turn("book", "bad", {})
    runner.store.publish_turn("bad", {"schema": "plaino.session.turn/1", "messages": [
        {"role": "developer", "content": "Not dialogue"}]})
    before = runner.store.events("book")
    with pytest.raises(ValueError, match="invalid published conversation receipt"):
        preview_direct_request(runner, "book", "Revise", model="next")
    assert runner.store.events("book") == before
    assert client.checks == client.sends == []


def test_missing_deferred_and_rewriting_validators_cannot_approve_work():
    client = RecordingClient()
    runner = TurnRunner(client)

    async def deferred(payload, *, streaming):
        return payload

    async def deferred_generator(payload, *, streaming):
        yield payload

    def rewrite(payload, *, streaming):
        payload["input"][0]["content"] = "different"
        return payload

    for validator in (None, deferred, deferred_generator, lambda payload, **options: (yield payload),
                      lambda payload, **options: iter([payload])):
        client.validate_request = validator
        with pytest.raises(TypeError, match="validate_request"):
            preview_direct_request(runner, "book", "Draft", model="first")
    client.validate_request = rewrite
    with pytest.raises(ValueError, match="changed"):
        preview_direct_request(runner, "book", "Draft", model="first")
    assert client.sends == runner.store.events("book") == []


def test_shared_tool_graph_reaches_provider_limits_without_expansion():
    shared = ["example"]
    for _ in range(16):
        shared = [shared, shared]
    tools = Mock(spec=ToolRegistry)
    tools.specifications.return_value = [{"name": "read", "type": "function",
                                          "parameters": {"type": "object", "examples": shared}}]

    class Limited(ResponsesProvider):
        def validate_request(self, payload, *, streaming):
            examples = payload["tools"][0]["parameters"]["examples"]
            assert examples is not shared and examples[0] is examples[1]
            return super().validate_request(payload, streaming=streaming)

    native = RecordingClient()
    capabilities = ProviderCapabilities(message_roles={"user"}, function_calls=True)
    runner = TurnRunner(Limited(native, snapshot_limits=SnapshotLimits(max_occurrences=100),
                                capabilities=capabilities), tools)
    with pytest.raises(ValueError, match="snapshot allowances"):
        preview_direct_request(runner, "book", "Draft", model="next")
    shared.append(shared)
    with pytest.raises(ValueError, match="cycle"):
        preview_direct_request(runner, "book", "Draft", model="next")
    assert native.sends == runner.store.events("book") == []


def test_admitted_schema_fields_are_independent():
    common = {"type": "string", "enum": ["red", "green"]}
    tools = Mock(spec=ToolRegistry)
    tools.specifications.return_value = [{"type": "function", "name": "palette", "parameters": {
        "type": "object", "properties": {"foreground": common, "background": common}}}]
    native = RecordingClient()
    capabilities = ProviderCapabilities(message_roles={"user"}, function_calls=True)
    runner = TurnRunner(ResponsesProvider(native, capabilities=capabilities), tools)
    preview = preview_direct_request(runner, "book", "Colors", model="next")
    assert native.sends == runner.store.events("book") == []
    runner.run("book", "Colors", model="next")
    assert native.sends == [preview]
    for request in (preview, native.sends[0]):
        fields = request["tools"][0]["parameters"]["properties"]
        fields["foreground"]["enum"].append("blue")
        assert fields["background"]["enum"] == common["enum"] == ["red", "green"]


def test_invalid_text_is_private_and_precedes_dependency_reads():
    client, tools, store = Mock(), Mock(), Mock()
    type(client).validate_request = PropertyMock(side_effect=AssertionError("validator lookup"))
    runner = TurnRunner(client, tools, store)
    fields = dict(session_id="book", model="next", user_input="Draft", instructions="Rule")
    for name in fields:
        with pytest.raises(ValueError, match="Unicode scalar") as caught:
            preview_direct_request(runner, **{**fields, name: "private-test-\ud800"})
        assert "private-test" not in repr(caught.value.args) and caught.value.__context__ is None
    assert not (client.mock_calls or tools.mock_calls or store.mock_calls)


def test_invalid_graphs_and_numeric_rewrites_cannot_pass_validation():
    tools = Mock(spec=ToolRegistry)
    tools.specifications.return_value = [{"example": 1}]
    client = RecordingClient()
    runner = TurnRunner(client, tools)
    deep = []
    for _ in range(1100):
        deep = [deep]
    invalid = "private-test-\ud800"
    for replacement, reason in ((True, "changed"), (1.0, "changed"), (deep, "depth"), (None, "cycle"),
                                ({invalid: 1}, "Unicode scalar"), (invalid, "Unicode scalar")):
        def rewrite(payload, *, streaming):
            payload["tools"][0]["example"] = payload if replacement is None else replacement
            return payload

        client.validate_request = rewrite
        with pytest.raises(ValueError, match=reason) as caught:
            preview_direct_request(runner, "book", "Draft", model="next")
        assert "private-test" not in repr(caught.value) and caught.value.__context__ is None
    assert tools.specifications.return_value == [{"example": 1}]
    assert client.sends == runner.store.events("book") == []


@pytest.fixture(scope="module")
def installed(tmp_path_factory):
    root = Path(__file__).resolve().parents[1]
    work = tmp_path_factory.mktemp("preflight-wheel")
    assert not work.resolve().is_relative_to(root)
    target = work / "installed"
    pip = [sys.executable, "-B", "-m", "pip", "--no-cache-dir"]
    subprocess.run([*pip, "wheel", "--no-index", "--no-deps", "--no-build-isolation",
                    "--wheel-dir", work, root], cwd=work, check=True, timeout=60)
    wheel, = work.glob("*.whl")
    subprocess.run([*pip, "install", "--no-index", "--no-deps", "--no-compile",
                    "--target", target, wheel], cwd=work, check=True, timeout=60)
    return target


@pytest.fixture
def endpoint():
    posts = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            posts.append((self.path, request))
            if self.path == "/drop/v1/chat/completions":
                self.close_connection = True
                return
            if self.path == "/first/v1/responses":
                body = response("Python 3.14.")
            elif self.path == "/replacement/v1/chat/completions":
                body = {"id": "chatcmpl-second", "choices": [{
                    "index": 0, "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "Use Python 3.14."},
                }]}
            else:
                self.send_error(404)
                return
            encoded = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, args=(0.05,))
        thread.start()
        try:
            yield server.server_port, posts
        finally:
            server.shutdown()
            thread.join()


@pytest.fixture
def run_installed(installed, tmp_path, endpoint):
    port, _ = endpoint
    env = dict(os.environ, PYTHONPATH=str(installed), LOOPBACK_PORT=str(port),
               OPENAI_API_KEY="loopback-test-only", PYTHONOPTIMIZE="0")

    def run(*args):
        return subprocess.check_output([sys.executable, "-B", "-P", "-S", "-W", "error", *args],
                                       cwd=tmp_path, env=env, text=True, timeout=20).strip()

    return run


HOST = '''
from contextlib import closing
from http.client import HTTPConnection
import json
import os
from pathlib import Path
from unittest import TestCase
import plaino
from plaino.chat_completions import ChatCompletionsProvider
from plaino.composition import compose_host, preview_direct_request
from plaino.providers import ProviderCapabilities, UnsupportedCapability
from plaino.session import TurnError, prepare_conversation_history
from plaino.store import TurnStore

assert Path(plaino.__file__).resolve().is_relative_to(Path(os.environ["PYTHONPATH"]).resolve())

class NativeClient:
    def __init__(self, route):
        self.route = route
        self.entries = 0

    def create(self, request):
        self.entries += 1
        with closing(HTTPConnection("127.0.0.1", int(os.environ["LOOPBACK_PORT"]), timeout=5)) as connection:
            connection.request("POST", self.route, json.dumps(request), {"Content-Type": "application/json"})
            with connection.getresponse() as reply:
                assert reply.status == 200
                return json.load(reply)

def select(store, native, roles=("user", "assistant", "developer")):
    capabilities = ProviderCapabilities(message_roles=set(roles), instructions="developer" in roles)
    provider = ChatCompletionsProvider(native, capabilities=capabilities, instruction_role="developer")
    return compose_host(provider, store=store).turns

native = NativeClient("/replacement/v1/chat/completions")
raises = TestCase().assertRaises
'''


def journal(path):
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as database:
        return {table: database.execute(f"SELECT * FROM {table} ORDER BY rowid").fetchall()
                for table in ("turns", "effects", "messages", "events")}


def test_installed_cli_provider_switch(tmp_path, endpoint, run_installed):
    port, posts = endpoint
    path = tmp_path / "switch.sqlite"
    first = run_installed("-m", "plaino.cli", "--state", path.name, "--session-id", "release",
                          "--base-url", f"http://127.0.0.1:{port}/first/v1", "--model", "original",
                          "Which Python version?")
    assert first == "Python 3.14."
    dialogue = [{"role": "user", "content": "Which Python version?"},
                {"role": "assistant", "content": first},
                {"role": "user", "content": "What should we use?"}]
    assert posts == [("/first/v1/responses", {
        "model": "original", "input": dialogue[:1], "stream": False,
    })]
    before = journal(path)
    run_installed("-c", HOST + '''
with TurnStore("switch.sqlite") as store:
    runner = select(store, native, roles=("user",))
    with raises(UnsupportedCapability) as rejected:
        preview_direct_request(runner, "release", "What should we use?", model="next")
    assert rejected.exception.capability == "message_roles"
    assert native.entries == 0
''')
    assert len(posts) == 1 and journal(path) == before
    print("Rejected assistant history before submission")
    answer = run_installed("-c", HOST + '''
with TurnStore("switch.sqlite") as store:
    runner = select(store, native)
    options = dict(model="next", instructions="Use Python 3.14.")
    preview = preview_direct_request(runner, "release", "What should we use?", **options)
    assert native.entries == 0
    result = runner.run("release", "What should we use?", **options)
    assert native.entries == 1 and store.recover("release")[-1]["request"] == preview
    print(result.messages[-1]["content"])
''')
    assert len(posts) == 2
    assert posts[1] == ("/replacement/v1/chat/completions", {
        "model": "next", "stream": False,
        "messages": [{"role": "developer", "content": "Use Python 3.14."}, *dialogue],
    })
    assert answer == "Use Python 3.14."
    print(answer)
    saved = run_installed("-c", HOST + '''
with TurnStore("switch.sqlite", read_only=True) as store:
    turns = store.recover("release")
    assert [turn["status"] for turn in turns] == ["published", "published"]
    assert [effect["status"] for turn in turns for effect in turn["effects"]] == ["observed", "observed"]
    print(json.dumps(prepare_conversation_history(store.messages("release"))))
''')
    assert json.loads(saved) == [*dialogue, {"role": "assistant", "content": answer}]


def test_installed_preview_does_not_clear_unknown(tmp_path, endpoint, run_installed):
    _, posts = endpoint
    run_installed("-c", HOST + '''
with TurnStore("lost.sqlite") as store:
    store.create_session("release")
    runner = select(store, NativeClient("/drop/v1/chat/completions"))
    with raises(TurnError) as dropped:
        runner.run("release", "Submit once", model="next")
    assert dropped.exception.code == "boundary_error"
''')
    assert posts == [("/drop/v1/chat/completions", {"model": "next", "stream": False,
                      "messages": [{"role": "user", "content": "Submit once"}]})]
    path = tmp_path / "lost.sqlite"
    unknown = journal(path)
    run_installed("-c", HOST + '''
with TurnStore("lost.sqlite") as store:
    turn, = store.recover("release")
    effect, = turn["effects"]
    assert turn["status"] == "needs_reconciliation" and effect["status"] == "unknown"
    runner = select(store, native)
    request = preview_direct_request(runner, "release", "Successor", model="next")
    assert request == {"model": "next", "input": [{"role": "user", "content": "Successor"}]}
    with raises(TurnError) as blocked:
        runner.run("release", "Successor", model="next")
    assert blocked.exception.code == "needs_reconciliation"
    assert native.entries == 0 and store.recover("release") == [turn]
''')
    assert journal(path) == unknown and len(posts) == 1
