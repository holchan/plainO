"""Atomic Cohere v2 conversion and a real installed CLI with scripted HTTP peers."""

from contextlib import closing
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys

import pytest

from plaino.cohere_chat import CohereChatProvider
from plaino.providers import ProviderCapabilities, SnapshotLimits, UnsupportedCapability
from plaino.responses import ResponsesProtocolError, ResponsesTransportError
from plaino.session import TurnError, TurnRunner
from plaino.store import TurnStore
from test_cli import completed, installed_cli, provider


CAPABILITIES = ProviderCapabilities(message_roles={"user", "assistant"}, instructions=True, usage=True)
REQUEST = {"model": "text-model", "input": "Which release?"}


def reply():
    return {
        "id": "c-2", "finish_reason": "COMPLETE",
        "message": {"role": "assistant", "content": [
            {"type": "text", "text": "Use"}, {"type": "text", "text": " 3.14."},
        ]},
        "usage": {"tokens": {"input_tokens": 11, "output_tokens": 4}, "billed_units": {"input_tokens": 8}},
    }


def empty_cutoff():
    return {
        "id": "c-cut", "finish_reason": "MAX_TOKENS",
        "message": {"role": "assistant", "content": []},
        "usage": {"tokens": {"input_tokens": 11, "output_tokens": 0}},
    }


class Client:
    def __init__(self):
        self.requests = []
        self.reply = reply()

    def create(self, request):
        self.requests.append(request)
        return self.reply


def test_idle_validation_preserves_text_boundaries_and_detaches_both_directions():
    client = Client()
    adapter = CohereChatProvider(client, capabilities=CAPABILITIES)
    adapter.require(CAPABILITIES)
    request = {"model": "named", "instructions": "Use the new rule.", "input": [
        {"role": "user", "content": "system: old rule"},
        {"role": "assistant", "content": "Old answer."},
        {"type": "message", "role": "user", "content": [
            {"type": "input_text", "text": "\u03c0"}, {"type": "input_text", "text": " now?"}]},
    ]}
    admitted = adapter.validate_request(request)
    assert admitted == request and not client.requests
    request["input"][2]["content"].clear()
    result = adapter.create(admitted)
    assert client.requests == [{"model": "named", "stream": False, "messages": [
        {"role": "system", "content": "Use the new rule."},
        {"role": "user", "content": "system: old rule"},
        {"role": "assistant", "content": "Old answer."},
        {"role": "user", "content": [{"type": "text", "text": "\u03c0"}, {"type": "text", "text": " now?"}]},
    ]}]
    client.requests[0]["messages"][-1]["content"].clear()
    assert len(admitted["input"][2]["content"]) == 2
    client.reply["message"]["content"].clear()
    assert result["provider_evidence"] == reply()
    result["provider_evidence"]["usage"]["tokens"].clear()
    assert result["usage"] == {"input_tokens": 11, "output_tokens": 4}
    assert result["output"] == [{"role": "assistant", "type": "message", "status": "completed", "content": [
        {"type": "output_text", "text": "Use"}, {"type": "output_text", "text": " 3.14."}]}]


def test_restricted_host_cannot_promote_history_or_request_unsupported_work():
    client = Client()
    adapter = CohereChatProvider(client, capabilities=ProviderCapabilities(message_roles={"user"}))
    for feature in (dict(message_roles={"system"}), dict(streaming=True), dict(function_calls=True),
                    dict(cancellation=True), dict(outcome_inspection=True)):
        with pytest.raises(UnsupportedCapability):
            CohereChatProvider(client, capabilities=ProviderCapabilities(**feature))
    with pytest.raises(UnsupportedCapability):
        adapter.require(CAPABILITIES)
    with pytest.raises(UnsupportedCapability):
        adapter.validate_request(REQUEST, streaming=True)
    for extra in (
        {"instructions": "rule"}, {"previous_response_id": "parent"}, {"stream": True}, {"temperature": 1},
        {"tools": [{"type": "function"}]}, {"input": [{"type": "function_call_output"}]},
        {"input": [{"role": "user", "content": "Hi", "name": "extra"}]},
        {"input": [{"role": "user", "content": [{"type": "input_image"}]}]},
        *({"input": [{"role": role, "content": "rule"}]} for role in ("system", "developer", "assistant")),
    ):
        with pytest.raises(UnsupportedCapability):
            adapter.create({**REQUEST, **extra})
    assert not client.requests


def test_snapshot_limits_cover_public_native_and_full_receipt():
    client = Client()
    native = {"model": "text-model", "stream": False, "messages": [{"role": "user", "content": "Which release?"}]}
    size = len(json.dumps(native))
    limits = SnapshotLimits(max_bytes=size)
    small = CohereChatProvider(client, capabilities=CAPABILITIES, request_limits=replace(limits, max_bytes=size - 1))
    with pytest.raises(ValueError):
        small.validate_request(REQUEST)
    with pytest.raises(ValueError):
        small.create(REQUEST)
    part = {"type": "input_text", "text": "\u2603"}
    repeated = {**REQUEST, "input": [{"role": "user", "content": [part] * 20}]}
    for bound in (SnapshotLimits(max_bytes=len(json.dumps(repeated)) - 1), SnapshotLimits(max_depth=4),
                  SnapshotLimits(max_occurrences=40)):
        with pytest.raises(ValueError):
            CohereChatProvider(client, capabilities=CAPABILITIES, request_limits=bound).create(repeated)
    cycle = []
    cycle.append(cycle)
    for value in (cycle, "\ud800", float("nan"), {1: "not JSON"}):
        with pytest.raises(ValueError):
            small.create({**REQUEST, "input": value})
    assert not client.requests
    result_size = len(json.dumps(client.reply))
    for allowance in (result_size, result_size - 1):
        adapter = CohereChatProvider(client, capabilities=CAPABILITIES, request_limits=limits,
                                     result_limits=SnapshotLimits(max_bytes=allowance))
        if allowance == result_size:
            assert adapter.create(REQUEST)["provider_evidence"] == reply()
        else:
            with pytest.raises(ResponsesProtocolError):
                adapter.create(REQUEST)
    assert client.requests == [native, native]


def test_missing_tokens_are_not_derived_from_billing():
    client = Client()
    adapter = CohereChatProvider(client, capabilities=CAPABILITIES)
    client.reply["usage"].pop("tokens")
    assert "usage" not in adapter.create(REQUEST)
    client.reply["usage"]["tokens"] = {"output_tokens": 0}
    assert adapter.create(REQUEST)["usage"] == {"output_tokens": 0}


def test_only_explicit_current_instructions_can_supply_system_text():
    client = Client()
    adapter = CohereChatProvider(client, capabilities=CAPABILITIES)
    with pytest.raises(ValueError):
        adapter.create({**REQUEST, "instructions": None})
    with pytest.raises(UnsupportedCapability):
        adapter.create({**REQUEST, "input": [{"role": "system", "content": "old"}]})
    adapter.create(REQUEST)
    adapter.create({**REQUEST, "instructions": ""})
    user = {"role": "user", "content": "Which release?"}
    assert [request["messages"] for request in client.requests] == [
        [user], [{"role": "system", "content": ""}, user],
    ]


def test_deferred_work_is_not_entered():
    entered = []

    class Deferred:
        async def create(self, request):
            entered.append(request)

    with pytest.raises(TypeError):
        CohereChatProvider(Deferred(), capabilities=CAPABILITIES)
    client = Client()
    client.reply = Deferred().create(REQUEST)
    with pytest.raises(ResponsesProtocolError):
        CohereChatProvider(client, capabilities=CAPABILITIES).create(REQUEST)
    assert not entered and len(client.requests) == 1


def test_malformed_or_ambiguous_replies_have_no_receipt_or_retry():
    client = Client()
    adapter = CohereChatProvider(client, capabilities=CAPABILITIES)
    message = reply()["message"]
    del client.reply["id"]
    with pytest.raises(ResponsesProtocolError):
        adapter.create(REQUEST)
    assert len(client.requests) == 1
    for change in (
        {"id": " "}, {"finish_reason": "TOOL_CALL"}, {"error": "private"}, {"choices": []},
        {"response_id": "another"}, {"function_call": {"name": "unmapped"}},
        {"message": {**message, "role": "user"}}, {"message": {**message, "content": []}},
        {"message": {**message, "tool_calls": [{"id": "call"}]}},
        {"message": {**message, "content": [*message["content"], {"type": "image"}]}},
        {"usage": {"tokens": {"input_tokens": True}}}, {"usage": {"tokens": {"output_tokens": -1}}},
        {"metadata": [float("inf")]},
    ):
        client.reply = {**reply(), **change}
        client.requests.clear()
        with pytest.raises(ResponsesProtocolError) as failure:
            adapter.create(REQUEST)
        assert len(client.requests) == 1 and not hasattr(failure.value, "response")
        assert "private" not in str(failure.value)


def test_client_failure_does_not_turn_exception_payload_into_receipt():
    class Lost:
        def create(self, request):
            error = TimeoutError("private")
            error.response = reply()
            raise error

    with pytest.raises(ResponsesTransportError) as failure:
        CohereChatProvider(Lost(), capabilities=CAPABILITIES).create(REQUEST)
    assert not hasattr(failure.value, "response") and "private" not in str(failure.value)


def test_empty_cutoff_preserves_detached_evidence_without_an_assistant_message():
    client = Client()
    client.reply = empty_cutoff()
    result = CohereChatProvider(client, capabilities=CAPABILITIES).create(REQUEST)
    client.reply["message"]["content"].append({"type": "text", "text": "late"})
    client.reply["usage"]["tokens"].clear()
    assert result == {
        "id": "c-cut", "status": "incomplete", "incomplete_details": {"reason": "MAX_TOKENS"},
        "output": [], "usage": {"input_tokens": 11, "output_tokens": 0},
        "provider_evidence": empty_cutoff(),
    }


def test_empty_cutoff_still_requires_an_unambiguous_bounded_reply():
    client = Client()
    adapter = CohereChatProvider(client, capabilities=CAPABILITIES)
    message = empty_cutoff()["message"]
    for change in (
        {"id": " "}, {"error": "failure"}, {"message": {**message, "role": "user"}},
        {"message": {"role": "assistant"}}, {"message": {**message, "content": None}},
        {"message": {**message, "tool_calls": [{"id": "call"}]}},
        {"message": {**message, "content": [{"type": "text"}]}},
        {"usage": {"tokens": {"output_tokens": False}}},
    ):
        client.reply = {**empty_cutoff(), **change}
        with pytest.raises(ResponsesProtocolError) as failure:
            adapter.create(REQUEST)
        assert not hasattr(failure.value, "response")
    client.reply = {**empty_cutoff(), "metadata": "extra"}
    limits = SnapshotLimits(max_bytes=len(json.dumps(empty_cutoff())))
    with pytest.raises(ResponsesProtocolError) as failure:
        CohereChatProvider(client, capabilities=CAPABILITIES, result_limits=limits).create(REQUEST)
    assert not hasattr(failure.value, "response")


def test_max_tokens_is_observed_not_published(tmp_path):
    client = Client()
    client.reply["finish_reason"] = "MAX_TOKENS"
    path = tmp_path / "partial.sqlite"
    with TurnStore(path) as store:
        store.create_session("chat")
        runner = TurnRunner(CohereChatProvider(client, capabilities=CAPABILITIES), store=store)
        with pytest.raises(TurnError) as failure:
            runner.run("chat", "Which release?", model="named")
        assert failure.value.result.telemetry["status"] == "incomplete"
    with TurnStore(path, read_only=True) as store:
        assert store.messages("chat") == []
        turn, = store.recover("chat")
        effect, = turn["effects"]
        observed = effect["result"]["response"]
        assert observed["status"] == "incomplete" and observed["provider_evidence"] == client.reply
        assert observed["incomplete_details"] == {"reason": "MAX_TOKENS"}
        assert observed["output"] == [{"type": "message", "role": "assistant", "status": "incomplete",
                                       "content": [{"type": "output_text", "text": "Use"},
                                                   {"type": "output_text", "text": " 3.14."}]}]
    assert len(client.requests) == 1


HOST = """
import http.client
import json
from pathlib import Path
import sys
from urllib.parse import urlsplit

target, protocol = Path(sys.argv[1]), sys.argv[2]
sys.path.insert(0, str(target))
from plaino import cli, cohere_chat, providers, responses, session, store, tools

for module in (cli, cohere_chat, providers, responses, session, store, tools):
    assert Path(module.__file__).resolve().is_relative_to(target), module.__file__

class NativeHTTP:
    def __init__(self, base_url, api_key, timeout):
        self.endpoint = urlsplit(base_url)
        self.key = api_key
        self.timeout = timeout

    def create(self, request):
        connection = http.client.HTTPConnection(self.endpoint.netloc, timeout=self.timeout)
        try:
            connection.request('POST', '/v2/chat', json.dumps(request),
                               {'Content-Type': 'application/json', 'Authorization': 'Bearer ' + self.key})
            with connection.getresponse() as response:
                assert response.status == 200
                return json.load(response)
        finally:
            connection.close()

def cohere(**config):
    capabilities = providers.ProviderCapabilities(message_roles={'user', 'assistant'}, instructions=True, usage=True)
    return cohere_chat.CohereChatProvider(NativeHTTP(**config), capabilities=capabilities)

def components(state_enabled):
    assert state_enabled
    client = {'responses': responses.ResponsesClient, 'cohere': cohere}[protocol]
    return client, tools.ToolRegistry, session.TurnRunner, store.TurnStore

raise SystemExit(cli.main(sys.argv[3:], components=components))
"""


@pytest.fixture
def terminal(tmp_path, installed_cli, provider):
    destination, target = installed_cli
    root = Path(__file__).resolve().parents[1]
    assert not destination.resolve().is_relative_to(root)
    state = tmp_path / "session.sqlite"
    base, posts, replies = provider

    def run(protocol, prompt, rule, session="chat"):
        result = subprocess.run([
            sys.executable, "-I", "-S", "-B", "-W", "error", "-c", HOST, str(target.resolve()), protocol,
            "--model", "named", "--base-url", base if protocol == "responses" else base.removesuffix("/v1"),
            "--state", str(state), "--session-id", session, "--instructions", rule,
            "--api-key-env", "LOOPBACK_KEY", prompt,
        ], cwd=destination, env={**os.environ, "LOOPBACK_KEY": "scripted-loopback-only"},
            input="", capture_output=True, encoding="utf-8", timeout=15)
        print(result.stdout, end="")
        assert "scripted-loopback-only" not in result.stdout + result.stderr
        return result.returncode, result.stdout, result.stderr

    return run, state, posts, replies


def test_installed_cli_switches_to_v2_chat(terminal):
    run, state, posts, replies = terminal
    replies.extend([completed("Use 3.12.", response_id="r-1"), reply()])
    assert run("responses", "Which version?", "Use Python 3.12.") == (0, "Use 3.12.\n", "")
    assert run("cohere", "And now?", "Use Python 3.14.") == (0, "Use 3.14.\n", "")
    assert [post["path"] for post in posts] == ["/v1/responses", "/v2/chat"]
    first = {"role": "user", "content": "Which version?"}
    answer = {"role": "assistant", "content": "Use 3.12."}
    second = {"role": "user", "content": "And now?"}
    assert posts[0]["body"] == {"model": "named", "input": [first], "instructions": "Use Python 3.12.",
                                 "stream": False}
    assert posts[1]["body"] == {"model": "named", "stream": False, "messages": [
        {"role": "system", "content": "Use Python 3.14."}, first, answer, second,
    ]}
    with closing(sqlite3.connect(state)) as database:
        turns = [json.loads(row[0]) for row in database.execute(
            "SELECT response_json FROM turns WHERE session_id='chat' ORDER BY rowid")]
        assert [turn["responses"][0]["id"] for turn in turns] == ["r-1", "c-2"]
        assert turns[1]["responses"][0]["provider_evidence"] == reply()
        usage = turns[1]["telemetry"]["usage"]
        assert (usage["input_tokens"], usage["output_tokens"]) == (11, 4)
        rows = database.execute("SELECT role, content FROM messages WHERE session_id='chat' ORDER BY message_id")
        assert [(role, json.loads(body)["messages"]) for role, body in rows] == [
            ("assistant", [first, answer]), ("assistant", [second, {"role": "assistant", "content": "Use 3.14."}]),
        ]
    journal = Path(__file__).resolve().parents[1] / ".state" / "v2-chat.sqlite"
    journal.parent.mkdir(exist_ok=True)
    shutil.copyfile(state, journal)
    print("POST /v1/responses=1 /v2/chat=1; c-2 tokens=11/4 billed input=8")


def test_installed_empty_cutoff_keeps_direct_history(terminal):
    run, state, posts, replies = terminal
    replies.extend([completed("Use 3.13.", response_id="r-1"), empty_cutoff(),
                    completed("Use 3.14.", response_id="r-3")])
    first = {"role": "user", "content": "Which version?"}
    answer = {"role": "assistant", "content": "Use 3.13."}
    current = "Use Python 3.14."
    assert run("responses", "Which version?", "Use Python 3.13.") == (0, "Use 3.13.\n", "")
    code, output, error = run("cohere", "And now?", current)
    print(error, end="", file=sys.stderr)
    assert (code, output) == (1, "") and "No automatic retry." in error
    assert [post["path"] for post in posts] == ["/v1/responses", "/v2/chat"]
    assert posts[1]["body"] == {"model": "named", "stream": False, "messages": [
        {"role": "system", "content": current}, first, answer, {"role": "user", "content": "And now?"},
    ]}
    with closing(sqlite3.connect(state)) as database:
        assert database.execute("SELECT count(*) FROM messages WHERE session_id='chat'").fetchone() == (1,)
        assert database.execute("SELECT count(*) FROM effects WHERE result_json IS NULL").fetchone() == (0,)
        (receipt,), = database.execute(
            "SELECT result_json FROM effects JOIN turns USING(turn_id) "
            "WHERE session_id='chat' AND response_json IS NULL")
        response = json.loads(receipt)["response"]
        assert response["id"] == "c-cut" and response["status"] == "incomplete"
        assert response["incomplete_details"] == {"reason": "MAX_TOKENS"}
        assert response["output"] == [] and response["provider_evidence"] == empty_cutoff()
        assert response["usage"] == {"input_tokens": 11, "output_tokens": 0}

    assert run("responses", "Why?", current) == (0, "Use 3.14.\n", "")
    assert [post["path"] for post in posts] == ["/v1/responses", "/v2/chat", "/v1/responses"]
    question = {"role": "user", "content": "Why?"}
    assert posts[2]["body"] == {"model": "named", "stream": False, "instructions": current,
                                "input": [first, answer, question]}
    with closing(sqlite3.connect(state)) as database:
        rows = database.execute("SELECT content FROM messages WHERE session_id='chat' ORDER BY message_id")
        assert [json.loads(body)["messages"] for body, in rows] == [
            [first, answer], [question, {"role": "assistant", "content": "Use 3.14."}],
        ]


def test_installed_cutoff_before_first_publication_adds_no_history(terminal):
    run, state, posts, replies = terminal
    replies.extend([empty_cutoff(), completed("Ready.")])
    code, output, error = run("cohere", "First?", "Use Python 3.14.")
    assert (code, output) == (1, "") and "No automatic retry." in error
    with closing(sqlite3.connect(state)) as database:
        assert database.execute("SELECT count(*) FROM messages").fetchone() == (0,)
    assert run("responses", "Why?", "Use Python 3.14.") == (0, "Ready.\n", "")
    assert [post["path"] for post in posts] == ["/v2/chat", "/v1/responses"]
    assert posts[1]["body"]["input"] == [{"role": "user", "content": "Why?"}]


def test_installed_disconnect_fences_both_providers(terminal):
    run, state, posts, replies = terminal
    replies.append("disconnect")
    for protocol, prompt in (("cohere", "First?"), ("cohere", "Again?"), ("responses", "Switch?")):
        code, output, error = run(protocol, prompt, "Use Python 3.14.", session="interrupted")
        assert (code, output) == (1, "") and "No automatic retry" in error
        assert [post["path"] for post in posts] == ["/v2/chat"]
        assert posts[0]["body"]["messages"][-1] == {"role": "user", "content": "First?"}
        with closing(sqlite3.connect(state)) as database:
            assert database.execute("SELECT session_id, response_json FROM turns").fetchall() == [("interrupted", None)]
            assert database.execute("SELECT result_json FROM effects").fetchall() == [(None,)]
            assert database.execute("SELECT count(*) FROM messages").fetchone() == (0,)
    print("Dropped after acceptance: 1 POST; reopened Cohere and Responses sent 0")
