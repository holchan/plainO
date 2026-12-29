"""Scripted native protocol, real loopback HTTP, file grants and turn journal."""

from contextlib import closing
from copy import deepcopy
from dataclasses import replace
import hashlib
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import shutil
import subprocess
import sys
from threading import Thread

import pytest

from plaino.authority import Authority, adopt, propose
from plaino.chat_completions import ChatCompletionsProvider, ChatCompletionsToolTurn
from plaino.context import Record, Source, select
from plaino.context_budget import OptionalEvidence
from plaino.conversation_context import ConversationBinding, prepare_conversation_context
from plaino.file_tools import ScopedFiles
from plaino.grant_store import GrantStore
from plaino.providers import ProviderCapabilities, SnapshotLimits, UnsupportedCapability
from plaino.responses import ResponsesClient, ResponsesProtocolError, ResponsesTransportError
from plaino.session import ToolObservations, TurnError, TurnRunner
from plaino.store import TurnStore
from plaino.tool_permissions import grant_permission
from plaino.world_tools import GrantSelection, WorldPreconditionError, WorldTool, WorldTools


CAPS = ProviderCapabilities(message_roles={"user", "developer", "assistant"},
                            instructions=True, function_calls=True, usage=True)
RULE = "Use Python 3.14"
PROMPT = "Verify the version in version.txt."
MODEL = "loopback-model"
ARGS = '{ "path" : "version.txt" }'
SCHEMA = {"type": "object", "properties": {"path": {"type": "string"}},
          "required": ["path"], "additionalProperties": False}
FUNCTION = {"name": "read_file", "description": "Read pinned version", "parameters": SCHEMA, "strict": False}
REQUEST = {"model": MODEL, "instructions": RULE, "input": PROMPT, "tools": [{"type": "function", **FUNCTION}]}
OUTPUT = {"type": "function_call_output", "call_id": "read-native", "output": " 3.14\n"}
FOLLOWUP = {**REQUEST, "previous_response_id": "first-native", "input": [OUTPUT]}


def proposal(session):
    call = {"type": "function", "id": "read-" + session,
            "function": {"name": "read_file", "arguments": ARGS}}
    return {"id": "first-" + session, "choices": [{"index": 0, "finish_reason": "tool_calls",
            "message": {"role": "assistant", "content": None, "tool_calls": [call]}}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 7}, "region": "test"}


def annotated_proposal(session, content=None):
    reply = proposal(session)
    reply["choices"][0]["message"].update(content=content, annotations=[], audio=None, refusal=None, function_call=None)
    return reply


def stop(answer, **fields):
    return {"id": "final", "choices": [{"index": 0, "finish_reason": "stop",
            "message": {"role": "assistant", "content": answer, **fields}}]}


class Client:
    def __init__(self, *replies):
        self.replies = iter(replies)
        self.requests = []

    def create(self, request):
        self.requests.append(request)
        return next(self.replies)


def adapter(client, capabilities=CAPS, **options):
    return ChatCompletionsToolTurn(client, capabilities=capabilities, instruction_role="developer", **options)


@pytest.mark.parametrize("provider, payload", [
    (ChatCompletionsProvider, {"model": MODEL, "input": PROMPT}), (ChatCompletionsToolTurn, REQUEST),
])
def test_submission_respects_host_validator(provider, payload):
    class Host(provider):
        def validate_request(self, payload, *, streaming=False):
            request = super().validate_request(payload, streaming=streaming)
            if request["model"] != MODEL:
                raise ValueError("Model not allowed")
            request["input"] = "Validated host input"
            return request

    client = Client(stop("Done"))
    capabilities = CAPS if provider is ChatCompletionsToolTurn else replace(CAPS, function_calls=False)
    host = Host(client, capabilities=capabilities, instruction_role="developer")
    for submit in (host.validate_request, host.create):
        with pytest.raises(ValueError, match="Model not allowed"):
            submit({**payload, "model": "other"})
    assert not client.requests
    host.create(payload)
    assert [request["model"] for request in client.requests] == [MODEL]
    assert client.requests[0]["messages"][-1]["content"] == "Validated host input"


def test_detached_call_and_exact_result_are_single_use():
    raw = proposal("native")
    client = Client(raw, stop("Done"))
    turn = adapter(client)
    request = deepcopy(REQUEST)
    turn.validate_request(request)["tools"].clear()
    assert client.requests == []
    result = turn.create(request)
    assert result == {"id": "first-native", "status": "completed", "provider_evidence": proposal("native"),
                      "output": [{"type": "function_call", "call_id": "read-native",
                                  "name": "read_file", "arguments": ARGS}],
                      "usage": {"input_tokens": 12, "output_tokens": 7}}
    prefix = deepcopy(client.requests[0])
    client.requests[0]["messages"].clear()
    request["tools"].clear()
    raw["choices"].clear()
    assert result["provider_evidence"] == proposal("native")
    result["provider_evidence"]["choices"][0]["message"].clear()
    result["output"][0]["call_id"] = "other"
    assert turn.validate_request(FOLLOWUP) == FOLLOWUP
    assert len(client.requests) == 1
    assert turn.create(FOLLOWUP)["provider_evidence"] == stop("Done")
    assert client.requests[1] == {**prefix, "messages": [*prefix["messages"],
        proposal("native")["choices"][0]["message"],
        {"role": "tool", "tool_call_id": "read-native", "content": " 3.14\n"}]}
    for replay in (REQUEST, FOLLOWUP):
        with pytest.raises(ValueError):
            turn.create(replay)
    assert len(client.requests) == 2


@pytest.mark.parametrize("content", [None, ""])
def test_response_metadata_is_evidence_only_through_continuation(content):
    raw = annotated_proposal("native", content)
    client = Client(raw, stop("Done", tool_calls=None))
    turn = adapter(client)
    result = turn.create(REQUEST)
    raw["choices"][0]["message"]["annotations"].append({"late": True})
    assert result["provider_evidence"] == annotated_proposal("native", content)
    result["provider_evidence"]["choices"][0]["message"]["tool_calls"].clear()
    assert result["output"] == [{"type": "function_call", "call_id": "read-native",
                                 "name": "read_file", "arguments": ARGS}]
    assert turn.create(FOLLOWUP)["provider_evidence"] == stop("Done", tool_calls=None)
    assert client.requests[1]["messages"][-2] == {**proposal("native")["choices"][0]["message"], "content": content}


@pytest.mark.parametrize("content, fields", [(None, {"tool_calls": []}), ("", {}), ("", {"tool_calls": []})])
def test_refusal_without_competing_output(content, fields):
    raw = stop(content, refusal="No", **fields)
    result = adapter(Client(raw)).create(REQUEST)
    assert result["output"][0]["content"] == [{"type": "refusal", "refusal": "No"}]
    assert result["provider_evidence"] == raw


@pytest.mark.parametrize("fields", [{"tool_calls": False}, {"tool_calls": {}}, {"tool_calls": ""},
                                    {"tool_calls": [{}]}, {"refusal": "No"}])
def test_stop_rejects_malformed_calls_or_competing_output(fields):
    with pytest.raises(ResponsesProtocolError):
        adapter(Client(stop("Done", **fields))).create(REQUEST)


def closed(**properties):
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


def nested_choices(depth, count):
    schema = {"type": "string", "enum": [str(index) for index in range(count)]}
    for level in range(depth):
        schema = closed(label=schema)
    return schema


@pytest.mark.parametrize("strict, parameters", [
    (False, {"type": "object", "properties": 42}),
    (False, {"type": "object", "properties": {"path": None}}),
    (False, {"type": "object", "properties": {"paths": {"type": "array", "items": {"type": "unknown"}}}}),
    (False, {"type": "object", "required": ["undeclared"]}),
    (True, {"type": "object", "properties": SCHEMA["properties"], "required": ["path"]}),
    (True, {**SCHEMA, "required": []}),
    (True, {**SCHEMA, "properties": {"path": {"type": "array", "items": {**SCHEMA, "additionalProperties": True}}}}),
    (True, nested_choices(1, 1001)),
    (True, nested_choices(11, 1)),
    (True, closed(first=nested_choices(1, 500), second=nested_choices(1, 501))),
    (True, closed(**{str(index): SCHEMA for index in range(2501)})),
    (True, closed(path={"type": "string", "enum": ["x" * 119997]})),
    (True, closed(path={"type": "string", "enum": [str(index).zfill(60) for index in range(251)]})),
])
def test_malformed_parameters_never_enter_client(strict, parameters):
    client = Client(stop("Done"))
    turn = adapter(client)
    request = {**REQUEST, "tools": [{**REQUEST["tools"][0], "parameters": parameters, "strict": strict}]}
    for submit in (turn.validate_request, turn.create):
        with pytest.raises(ValueError):
            submit(request)
    assert not client.requests


@pytest.mark.parametrize("strict, parameters", [
    (True, SCHEMA), (False, {**SCHEMA, "required": []}),
    (True, nested_choices(10, 1000)), (False, nested_choices(11, 1001)),
])
def test_compatible_parameters_are_not_rewritten(strict, parameters):
    client = Client(stop("Done"))
    turn = adapter(client)
    function = {**FUNCTION, "strict": strict, "parameters": parameters}
    request = {**REQUEST, "tools": [{"type": "function", **function}]}
    assert turn.validate_request(request) == request
    turn.create(request)
    assert [post["tools"] for post in client.requests] == [[{"type": "function", "function": function}]]


def test_immediate_refusal_and_unsupported_requests():
    refusal = stop(None)
    refusal["choices"][0]["message"]["refusal"] = "No"
    client = Client(refusal)
    for changes in ({"function_calls": False}, {"streaming": True}, {"cancellation": True},
                    {"outcome_inspection": True}, {"message_roles": {"user", "developer"}}):
        with pytest.raises(UnsupportedCapability):
            adapter(client, replace(CAPS, **changes))
    turn = adapter(client)
    for extra in (FOLLOWUP, {"input": [OUTPUT]}, {"input": [{"role": "system", "content": "rule"}]},
                  {"stream": True}, {"tools": [{"type": "custom"}]}, {"tools": REQUEST["tools"] * 2},
                  {"tools": [{**REQUEST["tools"][0], "extra": True}]}):
        with pytest.raises(ValueError):
            turn.create({**REQUEST, **extra})
    assert not client.requests
    assert turn.create(REQUEST)["output"][0]["content"] == [{"type": "refusal", "refusal": "No"}]
    with pytest.raises(ValueError):
        turn.create(REQUEST)
    assert len(client.requests) == 1


@pytest.mark.parametrize("location", ["root", "property", "items"])
def test_strict_property_order_is_part_of_the_continuation(location):
    bounds = closed(start={"type": "integer"}, end={"type": "integer"})
    schemas = {"root": bounds, "property": closed(interval=bounds),
               "items": closed(intervals={"type": "array", "items": bounds})}
    tools = [*REQUEST["tools"], {"type": "function", "name": "range_read",
                                "strict": True, "parameters": schemas[location]}]
    client = Client(proposal("native"), stop("Done"))
    turn = adapter(client)
    turn.create({**REQUEST, "tools": tools})
    unchanged = deepcopy(tools)
    bounds["properties"] = dict(reversed(bounds["properties"].items()))
    for submit in (turn.validate_request, turn.create):
        with pytest.raises(ValueError):
            submit({**FOLLOWUP, "tools": tools})
    assert len(client.requests) == 1
    assert turn.create({**FOLLOWUP, "tools": unchanged})["provider_evidence"] == stop("Done")
    assert len(client.requests) == 2


@pytest.mark.parametrize("replies, error", [([proposal("repeated")], ResponsesProtocolError), ([], ResponsesTransportError)])
def test_invalid_continuation_then_repeated_or_lost_reply(replies, error):
    client = Client(proposal("native"), *replies)
    turn = adapter(client)
    turn.create(REQUEST)
    for changes in ({"model": "other"}, {"instructions": "other"}, {"tools": []},
                    {"tools": [{**REQUEST["tools"][0], "strict": True}]}, {"previous_response_id": "other"},
                    {"input": [OUTPUT, OUTPUT]}, {"input": [{**OUTPUT, "call_id": "other"}]},
                    {"input": [{**OUTPUT, "output": {}}]}, {"input": [{**OUTPUT, "name": "read_file"}]}):
        with pytest.raises(ValueError):
            turn.create({**FOLLOWUP, **changes})
    assert len(client.requests) == 1
    with pytest.raises(error):
        turn.create(FOLLOWUP)
    with pytest.raises(ValueError):
        turn.create(FOLLOWUP)
    assert len(client.requests) == 2


class NativeHTTP:
    def __init__(self, port, session):
        self.port = port
        self.path = f"/{session}/v1/chat/completions"

    def create(self, request):
        with closing(HTTPConnection("127.0.0.1", self.port, timeout=5)) as connection:
            connection.request("POST", self.path, json.dumps(request), {"Content-Type": "application/json"})
            with connection.getresponse() as response:
                assert response.status == 200
                return json.load(response)


class ScriptedEndpoint(BaseHTTPRequestHandler):
    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        received = self.server.requests.setdefault(self.path, [])
        received.append(request)
        session = self.path.split("/")[1]
        if len(received) == 1:
            if session == "responses":
                reply = {"id": "first-responses", "status": "completed", "output": [
                    {"type": "function_call", "name": "read_file", "call_id": "read-responses", "arguments": ARGS}]}
            else:
                reply = annotated_proposal(session, "")
        elif session == "lost":
            self.close_connection = True
            return
        else:
            output = (request["input"][0]["output"] if session == "responses"
                      else request["messages"][-1]["content"])
            answer = "Verified version: " + json.loads(output)["text"]
            if session == "responses":
                reply = {"id": "final", "status": "completed", "output": [
                    {"type": "message", "role": "assistant", "status": "completed",
                     "content": [{"type": "output_text", "text": answer}]}]}
            else:
                reply = stop(answer, tool_calls=[])
        body = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def whole(record):
    return select(record, start=0, end=len(record.text))


def context(session):
    authority = Authority("project")
    rule = Record(Source("project", "python", "r2", "user"), RULE)
    decision = Record(Source("project", "decision", "d1", "user"), "Adopt")
    authority = adopt(authority, propose(authority, "python", whole(rule)),
                      decision=whole(decision), current_record=rule)
    old = Record(Source("archive", "python", "r1", "system"), "Old: Use Python 3.13")
    history = [Record(Source(session, "prior", "1", "user"), "Which file?"),
               Record(Source(session, "reply", "1", "assistant"), "version.txt")]
    prompt = Record(Source(session, "draft", "1", "user"), PROMPT)
    prepared = prepare_conversation_context(
        ConversationBinding("project", session, authority.revision), authority=authority,
        current_input=whole(prompt), recent=list(map(whole, history)), model=MODEL,
        selected=[OptionalEvidence(select(old, start=5, end=20))],
        max_items=10, max_bytes=1000, max_request_bytes=10000)
    return {"authority": authority, "prepared_context": prepared, "model": MODEL, "max_tool_rounds": 1}


def exercise(port, session, root, revision):
    reads = []
    files = ScopedFiles(root)
    grants = GrantStore("grants.sqlite")
    grant_id = "permission-" + session
    call_id = "read-" + session
    options = context(session)

    def check(path):
        if path != "version.txt":
            raise WorldPreconditionError("denied_path")

    def read(path):
        check(path)
        reads.append(path)
        return files.read_file(path, revision, 0, 4, 4)

    def compose(store):
        observations = ToolObservations()
        tool = WorldTool("read_file", "Read pinned version", SCHEMA, "read", str(root) + revision, check, read)
        world = WorldTools(session_id=session, store=store, grants=grants, observations=observations,
                           tools=[tool], clock=lambda: 110, select_grant=lambda item:
                           GrantSelection(grant_id, 1) if item["call_id"] == call_id else None)
        client = (ResponsesClient(f"http://127.0.0.1:{port}/responses/v1", timeout=5)
                  if session == "responses" else adapter(NativeHTTP(port, session)))
        return TurnRunner(client, world, store, tool_observations=observations)

    with TurnStore("turns.sqlite") as store:
        store.create_session(session)
        runner = compose(store)
        permission = runner.tools.proposal("read_file", {"path": "version.txt"})
        grants.create(grant_permission(permission, grant_id=grant_id, source="user", user_event_id="allow-" + session,
                                       now=100, expires_at=200, one_use=True))
        if session == "lost":
            with pytest.raises(TurnError) as dropped:
                runner.run(session, PROMPT, **options)
            assert isinstance(dropped.value.__cause__, ResponsesTransportError)
        else:
            result = runner.run(session, PROMPT, **options)
            assert result.response_ids == ("first-" + session, "final")
            assert result.telemetry["tool_calls"] == 1
            assert result.messages == ({"role": "user", "content": PROMPT},
                                       {"role": "assistant", "content": "Verified version: 3.14"})

    with TurnStore("turns.sqlite") as store:
        turn, = store.recover(session)
        initial, tool, admission, followup = turn["effects"]
        assert initial["status"] == tool["status"] == admission["status"] == "observed"
        assert initial["tool_call"]["type"] == followup["tool_call"]["type"] == "model_request"
        assert tool["tool_call"] == {"type": "function_call", "name": "read_file",
                                     "call_id": call_id, "arguments": ARGS}
        assert admission["result"]["evidence"]["effect_id"] == tool["effect_id"]
        assert grants.get_receipt(tool["effect_id"], call_id).grant.grant_id == grant_id
        assert grants.get(grant_id).grant.consumed_at == 110
        assert tool["result"]["call_id"] == call_id
        assert json.loads(tool["result"]["output"]) == {
            "kind": "evidence", "source": {"path": "version.txt", "revision": revision,
            "encoding": "utf-8", "bytes": 4, "characters": 4},
            "start": 0, "end": 4, "text": "3.14", "selected_bytes": 4}
        assert followup["tool_call"]["arguments"]["input"] == [tool["result"]]
        first = initial["result"]["response"]
        assert first["output"] == [tool["tool_call"]]
        if session != "responses":
            assert first["provider_evidence"] == annotated_proposal(session, "")
        publications = [event for event in store.events(session) if event["type"] == "published"]
        if session == "lost":
            assert followup["status"] == "unknown" and followup["result"] is None
            assert turn["status"] == "needs_reconciliation" and turn["response"] is None
            assert not publications
            with pytest.raises(TurnError) as blocked:
                compose(store).run(session, PROMPT, **options)
            assert blocked.value.code == "needs_reconciliation"
            assert store.recover(session) == [turn]
        else:
            assert followup["status"] == "observed" and len(publications) == 1
            assert turn["status"] == "published" and turn["response"]["messages"] == list(result.messages)
            assert turn["response"]["responses"] == [first, followup["result"]["response"]]
            if session == "native":
                assert result.responses[1]["provider_evidence"] == stop("Verified version: 3.14", tool_calls=[])
                print(turn["response"]["messages"][-1]["content"])
    assert reads == ["version.txt"]


def installed_host(port):
    test_detached_call_and_exact_result_are_single_use()
    root = Path.cwd() / "files"
    root.mkdir()
    (root / "version.txt").write_bytes(b"3.14")
    revision = "sha256:" + hashlib.sha256(b"3.14").hexdigest()
    for session in ("native", "responses", "lost"):
        exercise(port, session, root, revision)


def check_wire(requests, journal):
    quote = ('{"kind":"evidence","source":{"scope":"archive","key":"python",'
             '"revision":"r1","role":"system"},"start":5,"end":20,"text":"Use Python 3.13"}')
    history = [("user", quote), ("user", "Which file?"), ("assistant", "version.txt"), ("user", PROMPT)]
    prefix = [{"role": "developer", "content": RULE}] + [
        {"role": role, "content": [{"type": "text", "text": text}]} for role, text in history]
    base = {"model": MODEL, "stream": False, "tools": [{"type": "function", "function": FUNCTION}]}
    assert set(requests) == {"/native/v1/chat/completions", "/lost/v1/chat/completions", "/responses/v1/responses"}
    with TurnStore(journal, read_only=True) as store:
        for session in ("native", "lost", "responses"):
            turn, = store.recover(session)
            output = turn["effects"][1]["result"]
            assert output["type"] == "function_call_output" and output["call_id"] == "read-" + session
            if session == "responses":
                inputs = [{"role": role, "content": [{"type": "input_text", "text": text}]} for role, text in history]
                assert requests["/responses/v1/responses"] == [
                    {**REQUEST, "stream": False, "input": inputs},
                    {**REQUEST, "stream": False, "input": [output], "previous_response_id": "first-responses"}]
            else:
                assistant = {**proposal(session)["choices"][0]["message"], "content": ""}
                tool = {"role": "tool", "tool_call_id": "read-" + session, "content": output["output"]}
                assert requests[f"/{session}/v1/chat/completions"] == [
                    {**base, "messages": prefix}, {**base, "messages": [*prefix, assistant, tool]}]


def test_installed_native_tool_round_and_lost_followup(tmp_path):
    root = Path(__file__).resolve().parents[1]
    wheels, target = tmp_path / "wheels", tmp_path / "installed"

    def run(*args):
        result = subprocess.run([sys.executable, "-I", "-B", *args], cwd=tmp_path, capture_output=True,
                                text=True, encoding="utf-8", timeout=120)
        assert result.returncode == 0, result.stdout + result.stderr
        return result.stdout

    run("-m", "pip", "wheel", "--no-index", "--no-cache-dir", "--no-deps", "--no-build-isolation",
        "--wheel-dir", wheels, root)
    wheel, = wheels.glob("*.whl")
    run("-m", "pip", "install", "--no-index", "--no-cache-dir", "--no-deps", "--target", target, wheel)
    probe = """
import runpy, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import plaino.chat_completions as chat
assert Path(chat.__file__).resolve().is_relative_to(Path(sys.argv[1]).resolve())
runpy.run_path(sys.argv[2])["installed_host"](int(sys.argv[3]))
"""
    with HTTPServer(("127.0.0.1", 0), ScriptedEndpoint) as server:
        server.requests = {}
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            stdout = run("-W", "error", "-c", probe, target, Path(__file__).resolve(), str(server.server_port))
        finally:
            server.shutdown()
            thread.join(5)
            assert not thread.is_alive()
    check_wire(server.requests, tmp_path / "turns.sqlite")
    print({path: len(posts) for path, posts in server.requests.items()})
    evidence = root / ".state" / "atdd-native-tools.sqlite"
    evidence.parent.mkdir(exist_ok=True)
    shutil.copyfile(tmp_path / "turns.sqlite", evidence)
    assert stdout.strip() == "Verified version: 3.14"
    print(stdout.strip())


@pytest.mark.parametrize("part, changes", [
    ("reply", {"error": {"message": "failed"}}),
    ("choice", {"index": False}), ("choice", {"finish_reason": "stop"}),
    ("choice", {"finish_reason": "length"}), ("message", {"content": "also text"}),
    ("message", {"content": " "}), ("message", {"content": "", "refusal": "No"}),
    ("message", {"refusal": "No"}), ("message", {"tool_calls": []}),
    ("message", {"audio": {"id": "other-output"}}),
    ("message", {"tool_calls": proposal("native")["choices"][0]["message"]["tool_calls"] * 2}),
    ("call", {"id": " "}), ("call", {"type": "custom"}), ("function", {"name": "unselected"}),
    ("function", {"arguments": {}}), ("function", {"arguments": "[1]"}),
    ("function", {"arguments": '{"path":1,"path":2}'}), ("function", {"arguments": '{"path":NaN}'}),
])
def test_malformed_proposal_never_yields_a_dispatchable_call(part, changes):
    raw = proposal("native")
    choice = raw["choices"][0]
    message = choice["message"]
    call = message["tool_calls"][0]
    parts = {"reply": raw, "choice": choice, "message": message, "call": call, "function": call["function"]}
    parts[part].update(changes)
    client = Client(raw)
    turn = adapter(client)
    with pytest.raises(ResponsesProtocolError):
        turn.create(REQUEST)
    with pytest.raises(ValueError):
        turn.create(REQUEST)
    assert len(client.requests) == 1


def test_bounds_include_nested_tools_and_reconstructed_messages():
    raw = proposal("native")
    client = Client(raw, raw)
    size = len(json.dumps(REQUEST))
    with pytest.raises(ValueError):
        adapter(client, request_limits=SnapshotLimits(max_bytes=size)).create(REQUEST)
    assert not client.requests
    with pytest.raises(ResponsesProtocolError):
        adapter(client, result_limits=SnapshotLimits(max_bytes=len(json.dumps(raw)) - 1)).create(REQUEST)
    turn = adapter(client, request_limits=SnapshotLimits(max_bytes=len(json.dumps(FOLLOWUP)) + 50))
    turn.create(REQUEST)
    with pytest.raises(ValueError):
        turn.create(FOLLOWUP)
    assert len(client.requests) == 2
