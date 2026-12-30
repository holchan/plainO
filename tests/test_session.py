"""Behavioral checks use the real registry and explicit deterministic providers."""

import hashlib
import inspect
import json
import math
import os
import shutil
import sqlite3
import subprocess
import sys
import threading
import traceback
from copy import deepcopy
from contextlib import closing, contextmanager
from enum import StrEnum
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from plaino.authority import Authority, adopt, propose
from plaino.cancellation import CancellationRequested, CancellationToken
from plaino.context import Passage, Record, Source
from plaino.context_budget import OptionalEvidence
from plaino.conversation_context import ConversationBinding, prepare_conversation_context
from plaino.session import MemoryTurnStore, ToolObservations, TurnError, TurnRunner
from plaino.tools import ToolRegistry
from test_cli import installed_cli, provider as incomplete_provider, sse_reply, sse_wire


def prepared_drafts(session="support", rule="Keep drafts private.", authority=None):
    def passage(scope, key, text, role="user", start=0):
        return Passage(Source(scope, key, "r1", role), start, start + len(text), text)

    if authority is None:
        original = Record(Source("project", "storage", "r1", "user"), rule)
        empty = Authority("project")
        authority = adopt(empty, propose(empty, "storage", passage("project", "storage", rule)),
                          decision=passage("project", "decision", "Adopt."), current_record=original)
    prepared = prepare_conversation_context(
        ConversationBinding("project", session, authority.revision), authority=authority,
        current_input=passage(session, "draft", "Where do drafts go?"), model="example-model",
        recent=(passage(session, "q0", "Earlier?"), passage(session, "a0", "Private.", "assistant")),
        selected=(OptionalEvidence(passage("archive", "artifact", "Publish drafts.", "assistant", 7)),),
        required_effects=(passage(session, "save/1", "Draft saved.", "tool"),),
        max_items=10, max_bytes=1000, max_request_bytes=10000,
    )
    return prepared, authority


def expected_drafts():
    evidence = ('{"kind":"evidence","source":{"scope":"archive","key":"artifact",'
                '"revision":"r1","role":"assistant"},"start":7,"end":22,"text":"Publish drafts."}')
    effect = ('{"kind":"evidence","source":{"scope":"support","key":"save/1",'
              '"revision":"r1","role":"tool"},"start":0,"end":12,"text":"Draft saved."}')
    return {"model": "example-model", "instructions": "Keep drafts private.", "input": [
        {"role": "user", "content": [{"type": "input_text", "text": evidence}]},
        {"role": "user", "content": [{"type": "input_text", "text": effect}]},
        {"role": "user", "content": [{"type": "input_text", "text": "Earlier?"}]},
        {"role": "assistant", "content": [{"type": "input_text", "text": "Private."}]},
        {"role": "user", "content": [{"type": "input_text", "text": "Where do drafts go?"}]},
    ]}


def expected_drafts_basis():
    # Independent full retained submission oracle, including all source ranges.
    wire = expected_drafts()
    provenance = []
    for index, (kind, scope, key, role, start, end, path, request_end) in enumerate([
        ("instruction", "project", "storage", "user", 0, 20, ["instructions"], 20),
        ("evidence", "archive", "artifact", "assistant", 7, 22,
         ["input", 0, "content", 0, "text"], len(wire["input"][0]["content"][0]["text"])),
        ("evidence", "support", "save/1", "tool", 0, 12,
         ["input", 1, "content", 0, "text"], len(wire["input"][1]["content"][0]["text"])),
        ("message", "support", "q0", "user", 0, 8, ["input", 2, "content", 0, "text"], 8),
        ("message", "support", "a0", "assistant", 0, 8, ["input", 3, "content", 0, "text"], 8),
        ("message", "support", "draft", "user", 0, 19, ["input", 4, "content", 0, "text"], 19),
    ]):
        provenance.append({"item_index": index, "kind": kind,
                           "source": {"scope": scope, "key": key, "revision": "r1", "role": role},
                           "start": start, "end": end, "request_path": path,
                           "request_start": 0, "request_end": request_end})
    return {"schema": "plaino.conversation.submission/1",
            "binding": {"project_scope": "project", "session_scope": "support", "authority_revision": 1},
            "request": wire,
            "origins": ["governing", "selected", "required_effect", "recent", "recent", "current_input"],
            "provenance": provenance}


class InstructionRule(StrEnum):
    EMPTY = ""
    CURRENT = " \tUse e\u0301 and \U0001f680.\x00\nLiteral \\ud800\r "
    INVALID = "private-pair-\ud83d\ude80"


class InstructionText(str):
    def __str__(self):
        return "Display label, not instruction contents"

    def __iter__(self):
        return iter(())


@contextmanager
def direct_provider(*replies, paths=None):
    """Capture POSTs; bytes supply SSE, None drops the acknowledgement."""
    requests, errors = [], []
    remaining = iter(replies)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            if paths is not None:
                paths.append(self.path)
            requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            try:
                reply = next(remaining)
                if reply is None:
                    self.close_connection = True
                    return
                streaming = isinstance(reply, bytes)
                body = reply if streaming else json.dumps(reply).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream" if streaming else "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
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
        thread.join(timeout=5)
        assert not thread.is_alive()
        assert not errors, errors


class Client:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.requests = []

    def create(self, payload):
        self.requests.append(deepcopy(payload))
        response = next(self.responses)
        if isinstance(response, BaseException):
            raise response
        return response


@pytest.mark.parametrize("details", [{"reason": "max_output_tokens"}, {}, False, 0, "", []])
def test_completed_with_incomplete_details_retains_observation_without_dispatch(details):
    original = response("contradiction", call())
    original["incomplete_details"] = details
    client = Client(original, response("should-not-continue", message("Wrong")))
    entries = []
    tools = registry(lambda order: entries.append(order))
    store = MemoryTurnStore()
    with pytest.raises(TurnError) as caught:
        TurnRunner(client, tools, store, tool_observations=tools.observations).run(
            "review", "Compare versions.", model="local")
    error = caught.value
    assert error.code == error.result.telemetry["status"] == "invalid_response"
    assert error.result.responses == (original,)
    assert not entries and not tools.observations.events()
    assert len(client.requests) == 1 and store.messages("review") == []
    retained = deepcopy(error.result.responses)
    original["output"].clear()
    assert error.result.responses == retained


@pytest.mark.parametrize("disputed", ["lookup-44", None], ids=["new-call", "text-answer"])
def test_nonadjacent_response_id_reuse_retains_evidence_not_history(disputed):
    last = message("Disputed") if disputed is None else call(disputed, arguments='{"order":44}')
    replies = [response("a", call(" a ")), response(" a ", call("next", arguments='{"order":43}')),
               response("a", last)]
    client = Client(*replies, response("a", message("Separate answer")))
    entries = []
    store = MemoryTurnStore()
    turns = runner(client, registry(lambda order: entries.append(order)), store)
    with pytest.raises(TurnError) as caught:
        turns.run("support", "Compare orders")
    result = caught.value.result
    assert caught.value.code == result.telemetry["status"] == "invalid_response"
    assert result.responses == tuple(replies) and result.response_ids == ("a", " a ", "a")
    assert not result.messages and not store.messages("support")
    assert entries == [42, 43] and len(client.requests) == 3
    assert [event["data"]["name"] for event in events(store) if event["type"] == "attempt"] == [
        "responses.create", "lookup", "responses.create", "lookup", "responses.create"]
    assert turns.run("support", "New question").messages[-1]["content"] == "Separate answer"
    assert client.requests[-1]["input"] == [{"role": "user", "content": "New question"}]


def response(identifier, *output, status="completed"):
    return {"id": identifier, "status": status, "output": list(output),
            "usage": {"input_tokens": 17, "output_tokens": 5}, "model": "observed-model"}


def call(call_id="lookup-42", name="lookup", arguments='{"order":42}'):
    return {"type": "function_call", "id": "provider-item", "call_id": call_id,
            "name": name, "arguments": arguments}


def message(text):
    return {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]}


def custom_call(text="exact input"):
    return {"type": "custom_tool_call", "id": "custom-item", "call_id": "custom-1",
            "name": "custom", "input": text}


def registry(handler=lambda order: {"order": order, "status": "shipped"}):
    observations = ToolObservations()
    tools = ToolRegistry(observe=observations)
    tools.observations = observations
    tools.register("lookup", "Look up an order", {
        "type": "object", "properties": {"order": {"type": "integer"}},
        "required": ["order"], "additionalProperties": False,
    }, handler)
    return tools


def runner(client, tools=None, store=None, **kwargs):
    return TurnRunner(client, tools, store,
                      tool_observations=getattr(tools, "observations", None), **kwargs)


def events(store):
    return store.events("support")


def assert_private_diagnostics(error, caplog, capsys):
    diagnostic = "".join(traceback.format_exception(error))
    captured = capsys.readouterr()
    assert "private-scalar" not in diagnostic + caplog.text + captured.out + captured.err


@pytest.fixture(params=["high", "low", "pair"])
def unusable_text(request):
    return "private-scalar-" + {"high": "\ud800", "low": "\udfff",
                                "pair": "\ud83d\ude80"}[request.param]


def extension(text, as_key):
    return {"extension": [{text: ""} if as_key else {"text": text}]}


def attempts(store, name):
    return [event for event in events(store) if event["type"] == "attempt" and event["data"]["name"] == name]


@pytest.fixture(params=["memory", "sqlite"])
def message_store(request, tmp_path):
    if request.param == "memory":
        yield MemoryTurnStore()
    else:
        from plaino.store import TurnStore

        with TurnStore(tmp_path / "messages.sqlite") as store:
            store.create_session("support")
            yield store


@pytest.mark.parametrize("options", [{}, {"assistant_history": "final_response"}])
def test_direct_chat_is_one_payload_request_and_preserves_original_response(options):
    raw = response("r1", message("Hello"))
    client, store = Client(raw), MemoryTurnStore()
    result = runner(client, store=store, clock=iter([10, 10.25, 11, 12]).__next__).run(
        "support", "Hi", model="requested-model", **options)
    assert client.requests == [{"model": "requested-model", "input": [{"role": "user", "content": "Hi"}]}]
    assert result.response_ids == ("r1",)
    assert result.responses == (raw,)
    assert result.output == (message("Hello"),)
    assert result.messages == ({"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"})
    assert result.telemetry == {"model": "requested-model", "tool_calls": 0,
                                "response_count": 1, "status": "completed", "response_ids": ["r1"],
                                "time_to_first_response_seconds": 0.25,
                                "total_latency_seconds": 2.0, "timing_error": None,
                                "usage": {"input_tokens": 17, "output_tokens": 5, "cached_tokens": None}}
    assert [event["type"] for event in events(store)] == ["proposal", "attempt", "observation", "published"]
    publication = json.loads(store.messages("support")[0]["content"])
    assert publication["responses"] == [raw]
    assert publication["telemetry"]["total_latency_seconds"] == 1.0
    assert publication["telemetry"]["model"] != publication["responses"][0]["model"]


@pytest.mark.parametrize("invalid", [None, True, [], "final", "FINAL_RESPONSE"])
def test_invalid_assistant_history_precedes_io(invalid):
    client, store = Client(), MemoryTurnStore()
    with pytest.raises(ValueError, match="assistant_history"):
        runner(client, store=store, clock=lambda: pytest.fail("started turn")).run(
            "support", "Which version?", assistant_history=invalid)
    assert client.requests == [] and events(store) == []


def test_final_response_selects_ordered_text_without_rewriting_prior_history(message_store):
    prior = response("old", message("Checking."), call("old-read"))
    first = response("one", message("Probably."), call("read-a"))
    second = response("two", call("read-b"), message("Possibly."))
    mixed = message("Verified. ")
    mixed["content"].extend([{"type": "refusal", "refusal": "Cannot share."},
                             {"type": "output_text", "text": " Done."}])
    final = response("three", mixed, message(""), message("Next."))
    client = Client(prior, response("old-final", message("Checked.")), first, second, final)
    turns = runner(client, registry(), message_store)
    old = turns.run("support", "Check.")
    assert [item["content"] for item in old.messages] == ["Check.", "Checking.", "Checked."]
    original = message_store.messages("support")[0]
    result = turns.run("support", "Again?", assistant_history="final_response")
    user = {"role": "user", "content": "Again?"}
    assert client.requests[2]["input"] == [*old.messages, user]
    assert result.messages == (user, {"role": "assistant", "content": "Verified. Cannot share. Done."},
                               {"role": "assistant", "content": ""}, {"role": "assistant", "content": "Next."})
    previous, current = message_store.messages("support")
    assert previous == original
    receipt = json.loads(current["content"])
    assert receipt["schema"] == "plaino.session.turn/1"
    assert receipt["messages"] == list(result.messages)
    assert receipt["responses"] == list(result.responses) == [first, second, final]
    assert receipt["output"] == list(result.output) == first["output"] + second["output"] + final["output"]
    assert receipt["telemetry"]["usage"] == result.telemetry["usage"] == {
        "input_tokens": 51, "output_tokens": 15, "cached_tokens": None}
    assert [request["input"][0]["call_id"] for request in client.requests[-2:]] == ["read-a", "read-b"]


def test_final_response_without_text_never_publishes_interim_answer():
    client = Client(response("first", message("Guess"), call()), response("last", {"type": "reasoning"}))
    turns = runner(client, registry())
    result = turns.run("support", "Check.", assistant_history="final_response")
    assert result.messages == ({"role": "user", "content": "Check."},)
    assert json.loads(turns.store.messages("support")[0]["content"])["messages"] == list(result.messages)


def test_final_response_lost_after_read_preserves_unknown_and_fences_reopen(tmp_path):
    from plaino.file_tools import ScopedFiles
    from plaino.responses import ResponsesClient
    from plaino.store import TurnStore

    (tmp_path / "42.txt").write_bytes(b"3.14")
    files = ScopedFiles(tmp_path)
    revision = files.inspect_file("42.txt")["source"]["revision"]
    reads = []

    def lookup(order):
        reads.append(order)
        return files.read_file(f"{order}.txt", revision, 0, 4, 4)

    first = response("one", message("Probably 3.13."), call("read-42"))
    path = tmp_path / "turns.sqlite"
    with direct_provider(first, None) as (base, requests):
        client = ResponsesClient(base, timeout=3)
        with TurnStore(path) as store:
            store.create_session("support")
            with pytest.raises(TurnError) as lost:
                runner(client, registry(lookup), store).run("support", "Which version?",
                                                            assistant_history="final_response")
            assert lost.value.result.messages == () and lost.value.result.responses == (first,)
            original, = store.recover("support")
            assert original["status"] == "needs_reconciliation"
            model, read, continuation = original["effects"]
            assert model["result"]["response"] == first
            assert read["call_id"] == "read-42" and json.loads(read["result"]["output"])["text"] == "3.14"
            assert continuation["status"] == "unknown" and continuation["result"] is None
            assert continuation["tool_call"]["arguments"]["input"] == [read["result"]]
        with TurnStore(path) as reopened:
            with pytest.raises(TurnError) as blocked:
                runner(client, registry(lookup), reopened).run("support", "Repeat?")
            assert blocked.value.code == "needs_reconciliation"
            assert reopened.recover("support") == [original]
            assert reopened.messages("support") == []
    assert len(requests) == 2 and reads == [42]


def _installed_version_lookup():
    import json
    import sys
    from pathlib import Path

    import plaino
    from plaino.file_tools import register_file_tools
    from plaino.grant_store import GrantStore
    from plaino.responses import ResponsesClient
    from plaino.session import ToolObservations, TurnRunner
    from plaino.store import TurnStore
    from plaino.streaming_store import DurableStreamingTurnRunner
    from plaino.tool_permissions import grant_permission
    from plaino.tools import ToolRegistry
    from plaino.world_tools import GrantSelection, WorldPreconditionError, WorldTool, WorldTools

    base, session = sys.argv[1:]
    assert Path(plaino.__file__).resolve().is_relative_to(Path("installed").resolve())
    catalogue = ToolRegistry()
    root = Path("workspace").resolve()
    files = register_file_tools(catalogue, allowed_root=root)
    spec, = [item for item in catalogue.specifications() if item["name"] == "read_file"]
    revision = files.inspect_file("version.txt")["source"]["revision"]
    approved = {"path": "version.txt", "revision": revision, "start": 0, "end": 4, "max_bytes": 4}

    def preflight(**values):
        if values != approved:
            raise WorldPreconditionError("outside_scope")

    def read(**values):
        with Path("reads.jsonl").open("a", encoding="utf-8") as log:
            print(json.dumps([session, values]), file=log)
        return files.read_file(**values)

    tool = WorldTool("read_file", spec["description"], spec["parameters"], "read",
                     "files-v1:" + str(root), preflight, read)
    observations = ToolObservations()
    grants = GrantStore("grants.sqlite")
    client = ResponsesClient(f"{base}/{session}/v1", timeout=5)
    with TurnStore("turns.sqlite") as store:
        store.create_session(session)
        world = WorldTools(session_id=session, store=store, grants=grants, tools=[tool],
                           select_grant=lambda call: GrantSelection(session, 1),
                           observations=observations, clock=lambda: 110)
        grants.create(grant_permission(world.proposal("read_file", approved), source="user",
                                       user_event_id="approve-" + session, grant_id=session,
                                       now=100, expires_at=200, one_use=True))
        if session == "direct":
            turns = TurnRunner(client, world, store, tool_observations=observations)
            result = turns.run(session, "Which version?", model="local", assistant_history="final_response")
            assert result.messages == ({"role": "user", "content": "Which version?"},
                                       {"role": "assistant", "content": "Verified 3.14."})
        else:
            turns = DurableStreamingTurnRunner(client, store, tools=world, tool_observations=observations)
            with world.bind_stream(turns):
                turns.run(session, "Which version?", model="local")


def installed_incomplete_process(target, directory, *arguments, program=None):
    environment = dict(os.environ, PYTHONPATH=str(target), OPENAI_API_KEY="loopback-only-key")
    command = [sys.executable, "-B", "-P", "-S", "-W", "error"]
    command += ["-c", program] if program is not None else ["-m", "plaino.cli"]
    result = subprocess.run([*command, *map(str, arguments)], cwd=directory, env=environment,
                            capture_output=True, text=True, encoding="utf-8", timeout=30)
    print(result.stdout, end="")
    print(result.stderr, end="", file=sys.stderr)
    return result


def _installed_granted_lookup():
    import json
    import os
    import sys
    from pathlib import Path

    import plaino
    from plaino.authority import Authority, adopt, propose
    from plaino.context import Passage, Record, Source
    from plaino.conversation_context import ConversationBinding, prepare_conversation_context
    from plaino.file_tools import register_file_tools
    from plaino.grant_store import GrantStore
    from plaino.providers import ProviderCapabilities, ResponsesProvider
    from plaino.responses import ResponsesClient
    from plaino.session import ToolObservations, TurnError, TurnRunner, prepare_conversation_history
    from plaino.store import TurnStore
    from plaino.tool_permissions import grant_permission
    from plaino.tools import ToolRegistry
    from plaino.world_tools import GrantSelection, WorldPreconditionError, WorldTool, WorldTools

    endpoint, operation, revision = sys.argv[1:]
    assert Path(plaino.__file__).resolve().is_relative_to(Path(os.environ["PYTHONPATH"]).resolve())
    client = ResponsesProvider(ResponsesClient(endpoint, timeout=5), capabilities=ProviderCapabilities(
        message_roles={"user", "assistant"}, instructions=True, function_calls=True))
    grants = GrantStore("turns.sqlite")
    catalogue = ToolRegistry()
    files = register_file_tools(catalogue, allowed_root=Path("workspace").resolve())
    spec, = [item for item in catalogue.specifications() if item["name"] == "read_file"]
    approved = {key: {"path": "version.txt", "revision": revision, "start": start, "end": end, "max_bytes": 2}
                for key, start, end in [("read-1", 1, 3), ("read-2", 3, 5)]}

    def preflight(**values):
        if values not in approved.values():
            raise WorldPreconditionError("outside_scope")

    def select(call):
        with Path("selections").open("a", encoding="utf-8") as log:
            print(call["call_id"], file=log)
        return GrantSelection(call["call_id"], 1)

    def read(**values):
        with Path("reads.jsonl").open("a", encoding="utf-8") as log:
            print(json.dumps(values), file=log)
        return files.read_file(**values)

    def passage(scope, key, text, role="user"):
        return Passage(Source(scope, key, "r1", role), 0, len(text), text)

    tool = WorldTool("read_file", spec["description"], spec["parameters"], "read",
                     "version-files", preflight, read)
    observations = ToolObservations()
    with TurnStore("turns.sqlite") as store:
        reopening = operation in ("inspect", "reconcile")
        if not reopening:
            store.create_session("chat")
        world = WorldTools(session_id="chat", store=store, grants=grants, tools=[tool],
                           select_grant=select, observations=observations, clock=lambda: 110)
        turns = TurnRunner(client, world, store, tool_observations=observations)
        if reopening:
            retained = store.recover("chat")
            pending = retained[-1]
            history = prepare_conversation_history(store.messages("chat"))
            if pending["response"] is not None:
                assert history[-1] == {"role": "assistant", "content": "Verified 3.14"}
                return
            first, = [effect for effect in pending["effects"] if effect["call_id"] == "read-1"]
            assert json.loads(first["result"]["output"])["text"] == "3."
            assert grants.get_receipt(first["effect_id"], "read-1").grant.grant_id == "read-1"
            assert grants.get("read-2").revision == 1
            try:
                turns.run("chat", "Next?", model="local")
            except TurnError as error:
                print(error.code)
                assert error.code == "needs_reconciliation"
            else:
                raise AssertionError("unpublished prepared turn did not block submission")
            assert store.recover("chat") == retained
            if operation == "reconcile":
                assert history[-1] == {"role": "assistant", "content": "Original"}
                turns.reconcile("chat", pending["turn_id"], {
                    "readback": "First read observed, duplicate model ID, no publication",
                    "decision": "Discard disputed reply and ask a new question"})
                print(turns.run("chat", "Next?", model="local").messages[-1]["content"])
            return

        if operation == "with-history":
            turns.run("chat", "Earlier?", model="local")
        history = prepare_conversation_history(store.messages("chat"))
        rule = passage("project", "version", "Use Python 3.14.")
        empty = Authority("project")
        authority = adopt(empty, propose(empty, "version", rule), decision=passage("project", "decision", "Adopt."),
                          current_record=Record(rule.source, rule.text))
        question = "Which version?"
        prepared = prepare_conversation_context(
            ConversationBinding("project", "chat", authority.revision), authority=authority, model="local",
            current_input=passage("chat", "question", question),
            recent=[passage("chat", str(index), item["content"], item["role"]) for index, item in enumerate(history)],
            max_items=8, max_bytes=1000, max_request_bytes=10000)
        for key, values in approved.items():
            grants.create(grant_permission(world.proposal("read_file", values), source="user",
                                           user_event_id="approve-" + key, grant_id=key,
                                           now=100, expires_at=200, one_use=True))
        try:
            result = turns.run("chat", question, model="local", prepared_context=prepared, authority=authority)
        except TurnError as error:
            print(error.code)
            assert error.code == "invalid_response" and not error.result.messages
        else:
            print(result.messages[-1]["content"])


def exercise_granted_lookup(tmp_path, installed_cli, *, repeated, earlier=False):
    target = installed_cli[1]
    checkout = Path(__file__).resolve().parents[1]
    assert not any(path.resolve().is_relative_to(checkout) for path in (target, tmp_path))
    program = inspect.getsource(_installed_granted_lookup) + "\n_installed_granted_lookup()\n"
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    raw = "\u03c03.14#".encode()
    (workspace / "version.txt").write_bytes(raw)
    revision = "sha256:" + hashlib.sha256(raw).hexdigest()
    arguments = [{"path": "version.txt", "revision": revision, "start": start, "end": end, "max_bytes": 2}
                 for start, end in [(1, 3), (3, 5)]]
    first, second = [call(f"read-{number}", "read_file", json.dumps(values))
                     for number, values in enumerate(arguments, 1)]
    replies = [response("a", first),
               {**response("a" if repeated else "b", message("Disputed") if earlier else second),
                "previous_response_id": "a"},
               {**response("c", message("Verified 3.14")), "previous_response_id": "a" if repeated else "b"}]
    history = []
    wire = replies
    if earlier:
        history = [{"role": "user", "content": "Earlier?"}, {"role": "assistant", "content": "Original"}]
        wire = [response("a", message("Original")), *replies[:2], response("a", message("Fresh"))]
    paths = []
    with direct_provider(*wire, paths=paths) as (base, requests):
        def invoke(operation):
            result = installed_incomplete_process(target, tmp_path, base + "/tools/v1", operation, revision, program=program)
            assert result.returncode == 0, result.stderr
            return result.stdout.splitlines()

        assert invoke("with-history" if earlier else "start") == ["invalid_response" if repeated else "Verified 3.14"]
        if earlier:
            assert invoke("reconcile") == ["needs_reconciliation", "Fresh"]
        else:
            assert invoke("inspect") == (["needs_reconciliation"] if repeated else [])
    count = 1 if repeated else 2
    assert paths == ["/tools/v1/responses"] * ((3 if earlier else 1) + count)
    if earlier:
        assert requests[-1]["input"] == [*history, {"role": "user", "content": "Next?"}]
        requests = requests[1:-1]
    assert_lookup_requests(requests, history, revision)
    assert (tmp_path / "selections").read_text(encoding="utf-8").splitlines() == ["read-1", "read-2"][:count]
    reads = (tmp_path / "reads.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line) for line in reads] == arguments[:count]
    assert_lookup_journal(tmp_path / "turns.sqlite", requests, replies[:count + 1], history)


def assert_lookup_requests(requests, history, revision):
    tool, = requests[0]["tools"]
    assert tool["name"] == "read_file"
    common = {"model": "local", "stream": False, "instructions": "Use Python 3.14.", "tools": [tool]}
    question = {"role": "user", "content": "Which version?"}
    assert requests[0] == {**common, "input": [
        {"role": item["role"], "content": [{"type": "input_text", "text": item["content"]}]}
        for item in [*history, question]]}
    for index, request in enumerate(requests[1:]):
        result, = request["input"]
        assert request == {**common, "previous_response_id": ("a", "b")[index], "input": [result]}
        assert result == {"type": "function_call_output", "call_id": f"read-{index + 1}", "output": result["output"]}
        assert json.loads(result["output"]) == {
            "kind": "evidence", "source": {"path": "version.txt", "revision": revision, "encoding": "utf-8",
                                          "bytes": 7, "characters": 6},
            "start": (1, 3)[index], "end": (3, 5)[index], "text": ("3.", "14")[index], "selected_bytes": 2}


def assert_lookup_journal(path, requests, replies, history):
    count = len(replies) - 1
    repeated = replies[0]["id"] == replies[1]["id"]
    with closing(sqlite3.connect(path)) as database:
        assert database.execute("SELECT grant_id, revision FROM plaino_grants ORDER BY grant_id").fetchall() == [
            ("read-1", 2), ("read-2", 1 if repeated else 2)]
        assert database.execute("SELECT grant_id, call_id FROM plaino_grant_receipts ORDER BY rowid").fetchall() == [
            ("read-1", "read-1"), ("read-2", "read-2")][:count]
        rows = database.execute("SELECT turn_id, request_json, response_json FROM turns WHERE session_id='chat' "
                                "ORDER BY rowid").fetchall()
        assert len(rows) == (3 if history else 1)
        turn_id, proposal, publication = rows[1 if history else 0]
        basis = json.loads(proposal)["context"]
        assert basis["binding"] == {"project_scope": "project", "session_scope": "chat", "authority_revision": 1}
        assert basis["request"] == {key: requests[0][key] for key in ("model", "instructions", "input")}
        effects = [(json.loads(attempt), json.loads(result)) for attempt, result in database.execute(
            "SELECT tool_call_json, result_json FROM effects WHERE turn_id=? ORDER BY rowid", (turn_id,))]
        assert [result["response"] for attempt, result in effects if attempt["type"] == "model_request"] == replies
        assert [(attempt, result) for attempt, result in effects if attempt["type"] == "function_call"] == [
            (replies[index]["output"][0], requests[index + 1]["input"][0]) for index in range(count)]
        published = [json.loads(row[0])["messages"] for row in database.execute(
            "SELECT content FROM messages WHERE session_id='chat' ORDER BY message_id")]
        if not repeated:
            assert json.loads(publication)["responses"] == replies
            assert published == [[{"role": "user", "content": "Which version?"},
                                  {"role": "assistant", "content": "Verified 3.14"}]]
        elif history:
            assert publication is None
            assert published == [history, [{"role": "user", "content": "Next?"},
                                           {"role": "assistant", "content": "Fresh"}]]
        else:
            assert publication is None and not published


def test_installed_reused_response_id_stops_second_granted_read(tmp_path, installed_cli):
    exercise_granted_lookup(tmp_path, installed_cli, repeated=True)


def test_installed_distinct_response_ids_finish_granted_reads(tmp_path, installed_cli):
    exercise_granted_lookup(tmp_path, installed_cli, repeated=False)


def test_installed_reused_answer_preserves_earlier_dialogue_after_reconciliation(tmp_path, installed_cli):
    exercise_granted_lookup(tmp_path, installed_cli, repeated=True, earlier=True)


def _incomplete_archive_host():
    import hashlib
    import json
    import os
    import sys
    from pathlib import Path

    import plaino
    from plaino import Record, Source
    from plaino.archive_tool import archive_lines_tool
    from plaino.evidence_store import EvidenceStore
    from plaino.grant_store import GrantStore
    from plaino.responses import ResponsesClient
    from plaino.session import ToolObservations, TurnError, TurnRunner
    from plaino.store import TurnStore
    from plaino.streaming_store import DurableStreamingTurnError, DurableStreamingTurnRunner
    from plaino.tool_permissions import grant_permission
    from plaino.world_tools import GrantSelection, WorldTools

    endpoint, mode, operation = sys.argv[1:]
    assert Path(plaino.__file__).resolve().is_relative_to(Path(os.environ["PYTHONPATH"]).resolve())
    source = Source("old", "discussion", "draft:7", "user")
    body = "private\nUse Python 3.13\nunrelated tail"

    class CountedArchive(EvidenceStore):
        def select_lines(self, source, **arguments):
            with Path("archive-entries").open("a", encoding="utf-8") as entries:
                print(json.dumps(arguments), file=entries)
            return super().select_lines(source, **arguments)

    archive = CountedArchive("original.sqlite", allowed_scopes=["old"])
    if operation == "start":
        archive.archive([Record(source, body)])
    tool = archive_lines_tool(archive, source=source, expected_sha256=hashlib.sha256(body.encode()).hexdigest(),
                              binding="reviewed-history", max_selected_bytes=16)
    grants = GrantStore("grants.sqlite")
    observations = ToolObservations()
    with TurnStore(mode + ".sqlite") as store:
        if operation == "start":
            store.create_session("review")
        world = WorldTools(session_id="review", store=store, grants=grants, tools=[tool],
                           select_grant=lambda call: GrantSelection("approved", 1),
                           observations=observations, clock=lambda: 110)
        if operation == "start":
            proposal = world.proposal("read_archived_lines", {"start_line": 2, "end_line": 2, "max_bytes": 16})
            grants.create(grant_permission(proposal, source="user", user_event_id="approve-read",
                                           grant_id="approved", now=100, expires_at=200, one_use=True))
        client = ResponsesClient(endpoint, timeout=5)
        if mode == "direct":
            runner = TurnRunner(client, world, store, tool_observations=observations)
            try:
                result = runner.run("review", "Compare versions.", model="local", instructions="Use Python 3.14.")
            except TurnError as error:
                print(json.dumps({"turn_error": error.code, "telemetry": error.result.telemetry}))
            else:
                print(json.dumps({"messages": result.messages}))
        else:
            runner = DurableStreamingTurnRunner(client, store, tools=world, tool_observations=observations)
            with world.bind_stream(runner):
                try:
                    result = runner.run("review", "Compare versions.", model="local", instructions="Use Python 3.14.")
                except DurableStreamingTurnError as error:
                    print(json.dumps({"turn_error": error.code}))
                else:
                    print(json.dumps({"messages": result.publication["messages"]}))


def incomplete_archive_program():
    return inspect.getsource(_incomplete_archive_host) + "\n_incomplete_archive_host()\n"


def incomplete_database_rows(path):
    with closing(sqlite3.connect(path)) as database:
        return {table: database.execute(f"SELECT * FROM {table} ORDER BY rowid").fetchall()
                for table, in database.execute("SELECT name FROM sqlite_schema WHERE type='table'")}


def exercise_installed_incomplete_archive(tmp_path, installed_cli, peer, *, stream, details="bad"):
    target = installed_cli[1]
    assert not tmp_path.resolve().is_relative_to(Path(__file__).resolve().parents[1])
    assert not target.resolve().is_relative_to(Path(__file__).resolve().parents[1])
    base, requests, replies = peer
    mode = "stream" if stream else "direct"
    arguments = {"start_line": 2, "end_line": 2, "max_bytes": 16}
    first = response("admitted-provider-id", {
        "type": "function_call", "id": "read-item", "call_id": "read-7", "status": "completed",
        "name": "read_archived_lines", "arguments": json.dumps(arguments)})
    if details != "absent":
        first["incomplete_details"] = {"reason": "max_output_tokens"} if details == "bad" else None
    answer = "Archived 3.13; use 3.14."
    final = response("final", {**message(answer), "status": "completed", "id": "answer"})
    created = {"type": "response.created", "response": {"id": first["id"], "status": "in_progress"}}
    for value in (first, final):
        replies.append(sse_reply(sse_wire([created, {"type": "response.completed", "response": value}]))
                       if stream and value is first else
                       sse_reply(sse_wire([{"type": "response.completed", "response": value}]))
                       if stream else value)
    endpoint = base.replace("/v1", f"/{mode}/v1")
    result = installed_incomplete_process(target, tmp_path, endpoint, mode, "start",
                                         program=incomplete_archive_program())
    assert result.returncode == 0, result.stderr
    summary = json.loads(result.stdout)
    database = tmp_path / (mode + ".sqlite")
    with closing(sqlite3.connect(database)) as turns, closing(sqlite3.connect(tmp_path / "grants.sqlite")) as grants:
        published, = turns.execute("SELECT count(*) FROM turns WHERE response_json IS NOT NULL").fetchone()
        calls, = turns.execute("SELECT count(*) FROM effects WHERE json_extract(tool_call_json,'$.type')='function_call'").fetchone()
        revision, payload = grants.execute("SELECT revision,payload FROM plaino_grants WHERE grant_id='approved'").fetchone()
        if details == "bad":
            assert summary["turn_error"] == ("stream_unknown" if stream else "invalid_response")
            assert published == calls == 0
            assert revision == 1 and json.loads(payload)["consumed_at"] is None
            assert not (tmp_path / "archive-entries").exists()
            assert len(requests) == 1
            if not stream:
                assert summary["telemetry"]["status"] == "invalid_response"
                observation, = turns.execute("SELECT result_json FROM effects WHERE json_extract(tool_call_json,'$.type')='model_request'").fetchone()
                assert json.loads(observation)["response"] == first
        else:
            assert published == calls == 1
            assert revision == 2 and json.loads(payload)["consumed_at"] == 110
            assert [json.loads(line) for line in (tmp_path / "archive-entries").read_text().splitlines()] == [{
                "start_line": 2, "end_line": 2, "max_selected_bytes": 16,
                "expected_sha256": "19dc44da75017eca7b52037f2df4bbc2704ce8a7fc989d39d973591007c4f6f1"}]
            assert len(requests) == 2
            continuation = requests[1]["body"]
            assert continuation["previous_response_id"] == first["id"]
            output, = continuation["input"]
            assert json.loads(output["output"]) == {
                "kind": "evidence", "source": {"scope": "old", "key": "discussion", "revision": "draft:7", "role": "user"},
                "start": 8, "end": 24, "text": "Use Python 3.13\n"}
            assert summary["messages"] == [{"role": "user", "content": "Compare versions."},
                                            {"role": "assistant", "content": answer}]
            publication, = turns.execute("SELECT response_json FROM turns WHERE response_json IS NOT NULL").fetchone()
            assert json.loads(publication)["messages"] == summary["messages"]
    assert all(item["path"] == f"/{mode}/v1/responses" for item in requests)
    assert all(item["body"]["instructions"] == "Use Python 3.14." for item in requests)
    print(json.dumps({"mode": mode, "wire_posts": len(requests), "published": published,
                      "function_attempts": calls, "grant_revision": revision,
                      "grant_consumed_at": json.loads(payload)["consumed_at"],
                      "archive_entries": len((tmp_path / "archive-entries").read_text().splitlines())
                      if (tmp_path / "archive-entries").exists() else 0}))
    return endpoint, database


def test_installed_direct_incomplete_completion_keeps_read_grant(tmp_path, installed_cli, incomplete_provider):
    exercise_installed_incomplete_archive(tmp_path, installed_cli, incomplete_provider, stream=False)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("details", ["absent", "null"])
def test_installed_completed_compatible_details_finish_approved_read(
    tmp_path, installed_cli, incomplete_provider, stream, details,
):
    exercise_installed_incomplete_archive(tmp_path, installed_cli, incomplete_provider, stream=stream, details=details)


@pytest.mark.parametrize("stream", [False, True], ids=["direct", "durable"])
def test_installed_cli_refuses_incomplete_completion_and_preserves_history(
    tmp_path, installed_cli, incomplete_provider, stream,
):
    base, requests, replies = incomplete_provider
    state = tmp_path / "chat.sqlite"
    target = installed_cli[1]
    arguments = ["--model", "local", "--base-url", base.replace("/v1", "/cli/v1"),
                 "--state", state, *(["--durable-stream"] if stream else [])]
    first = response("earlier", {**message("Current version: 3.14."), "status": "completed", "id": "m1"})
    second = response("later", {**message("Unfinished answer: 3.13."), "status": "completed", "id": "m2"})
    second["incomplete_details"] = {"reason": "max_output_tokens"}
    for snapshot in (first, second):
        replies.append(sse_reply(sse_wire([{"type": "response.created", "response": {
            "id": snapshot["id"], "status": "in_progress"}}, {"type": "response.completed", "response": snapshot}]))
                       if stream else snapshot)
    seed = installed_incomplete_process(target, tmp_path, *arguments, "Which version?")
    assert seed.returncode == 0 and seed.stdout == "Current version: 3.14.\n" and seed.stderr == ""
    with closing(sqlite3.connect(state)) as database:
        before = database.execute("SELECT response_json FROM turns WHERE response_json IS NOT NULL").fetchall()
        history = database.execute("SELECT * FROM messages").fetchall()
    rejected = installed_incomplete_process(target, tmp_path, *arguments, "Repeat?")
    assert rejected.returncode == 1 and rejected.stdout == ""
    assert "No automatic retry." in rejected.stderr
    assert len(requests) == 2 and all(item["path"] == "/cli/v1/responses" for item in requests)
    with closing(sqlite3.connect(state)) as database:
        assert database.execute("SELECT response_json FROM turns WHERE response_json IS NOT NULL").fetchall() == before
        assert database.execute("SELECT * FROM messages").fetchall() == history
        assert len(before) == len(history) == 1


def test_installed_cli_continues_with_verified_tool_answer(tmp_path):
    checkout = Path(__file__).resolve().parents[1]
    assert not tmp_path.resolve().is_relative_to(checkout)
    pip = [sys.executable, "-B", "-I", "-m", "pip"]
    offline = ["--no-deps", "--no-cache-dir", "--no-index"]
    subprocess.run([*pip, "wheel", *offline, "--no-build-isolation", "--wheel-dir", "wheels", checkout],
                   cwd=tmp_path, timeout=90, check=True)
    wheel, = (tmp_path / "wheels").glob("*.whl")
    target = tmp_path / "installed"
    subprocess.run([*pip, "install", *offline, "--target", target, wheel], cwd=tmp_path, timeout=90, check=True)
    environment = dict(os.environ, PYTHONPATH=str(target), OPENAI_API_KEY="loopback-only-key")
    python = [sys.executable, "-B", "-P", "-S", "-W", "error"]
    program = inspect.getsource(_installed_version_lookup) + "\n_installed_version_lookup()\n"
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "version.txt").write_bytes(b"3.14")
    revision = "sha256:" + hashlib.sha256(b"3.14").hexdigest()
    arguments = {"path": "version.txt", "revision": revision, "start": 0, "end": 4, "max_bytes": 4}
    sessions = ("direct", "stream")
    rounds = {}
    replies = []
    for session in sessions:
        guess = dict(message("Probably 3.13."), id="guess-" + session, status="completed")
        read = dict(call("read-" + session, "read_file", json.dumps(arguments)), status="completed")
        verified = dict(message("Verified 3.14."), id="verified-" + session, status="completed")
        rounds[session] = [response(session + "-first", guess, read), response(session + "-last", verified)]
        for reply in rounds[session]:
            if session == "direct":
                replies.append(reply)
            else:
                created = {"type": "response.created", "response": {"id": reply["id"], "status": "in_progress"}}
                completed = {"type": "response.completed", "response": reply}
                replies.append(b"".join(b"data: " + json.dumps(event).encode() + b"\n\n"
                                        for event in (created, completed)))
    replies.extend(response("resume-" + session, message("Verified 3.14.")) for session in sessions)
    paths = []
    with direct_provider(*replies, paths=paths) as (base, requests):
        for session in sessions:
            subprocess.run([*python, "-", base, session], input=program, text=True,
                           env=environment, cwd=tmp_path, timeout=30, check=True)
        for session in sessions:
            cli = subprocess.run([*python, "-m", "plaino.cli", "--model", "local", "--base-url", base + "/resume/v1",
                                  "--state", "turns.sqlite", "--session-id", session, "Repeat?"],
                                 env=environment, cwd=tmp_path, timeout=30, text=True, stdout=subprocess.PIPE,
                                 check=True)
            assert cli.stdout == "Verified 3.14.\n"
            print(session, cli.stdout, end="")

    assert paths == [f"/{route}/v1/responses" for route in (*sessions, "resume") for _ in range(2)]
    history = [{"role": "user", "content": "Which version?"}, {"role": "assistant", "content": "Verified 3.14."}]
    assert requests[4:] == [{"model": "local", "stream": False,
                             "input": [*history, {"role": "user", "content": "Repeat?"}]}] * 2
    evidence = {"kind": "evidence", "source": {"path": "version.txt", "revision": revision, "encoding": "utf-8",
                                               "bytes": 4, "characters": 4},
                "start": 0, "end": 4, "text": "3.14", "selected_bytes": 4}
    reads = (tmp_path / "reads.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line) for line in reads] == [[session, arguments] for session in sessions]
    with closing(sqlite3.connect(tmp_path / "grants.sqlite")) as grants:
        assert grants.execute("SELECT grant_id, call_id FROM plaino_grant_receipts ORDER BY rowid").fetchall() == [
            (session, "read-" + session) for session in sessions]
    database = tmp_path / "turns.sqlite"
    with closing(sqlite3.connect(database)) as turns:
        for index, session in enumerate(sessions):
            initial, continuation = requests[index * 2:index * 2 + 2]
            tool, = initial["tools"]
            assert tool["name"] == "read_file"
            common = {"model": "local", "stream": session == "stream", "tools": [tool]}
            assert initial == {**common, "input": history[:1]}
            result, = continuation["input"]
            assert continuation == {**common, "previous_response_id": session + "-first", "input": [result]}
            assert result == {"type": "function_call_output", "call_id": "read-" + session, "output": result["output"]}
            assert json.loads(result["output"]) == evidence
            first, resumed = [json.loads(row[0]) for row in turns.execute(
                "SELECT content FROM messages WHERE session_id=? ORDER BY message_id", (session,))]
            assert first["schema"] == "plaino.session.turn/1"
            assert first["messages"] == history and first["responses"] == rounds[session]
            assert resumed["messages"] == [{"role": "user", "content": "Repeat?"}, history[1]]
    artifact = checkout / ".state" / "atdd-verified-chat.sqlite"
    artifact.parent.mkdir(exist_ok=True)
    shutil.copyfile(database, artifact)


@pytest.mark.parametrize("instructions", [None, "", " \tUse e\u0301 and \U0001f680.\x00\nLiteral \\ud800\r "])
@pytest.mark.parametrize("instruction_type", [str, InstructionRule, InstructionText])
def test_explicit_instructions_survive_real_lookup_continuations_and_sqlite(tmp_path, instructions, instruction_type):
    from plaino.responses import ResponsesClient
    from plaino.store import TurnStore

    path, effects = tmp_path / "instructions.sqlite", []

    def lookup(order):
        effects.append(order)
        return {"order": order, "status": "shipped"}

    tools = registry(lookup)
    specifications = [{"type": "function", "name": "lookup", "description": "Look up an order",
                       "parameters": {"type": "object", "properties": {"order": {"type": "integer"}},
                                      "required": ["order"], "additionalProperties": False}, "strict": False}]
    initial = {"model": "lookup-model", "input": [{"role": "user", "content": "Compare orders 42 and 43."}],
               "tools": specifications}
    second = {"model": "lookup-model", "previous_response_id": "r1", "tools": specifications,
              "input": [{"type": "function_call_output", "call_id": "lookup-42",
                         "output": '{"order":42,"status":"shipped"}'}]}
    third = {"model": "lookup-model", "previous_response_id": "r2", "tools": specifications,
             "input": [{"type": "function_call_output", "call_id": "lookup-43",
                        "output": '{"order":43,"status":"shipped"}'}]}
    if instructions is not None:
        for expected in (initial, second, third):
            expected["instructions"] = instructions
    submitted = instruction_type(instructions) if instructions is not None else None
    with direct_provider(response("r1", call()), response("r2", call("lookup-43", arguments='{"order":43}')),
                         response("r3", message("Both shipped."))) as (base, requests):
        with TurnStore(path) as store:
            store.create_session("support")
            result = runner(ResponsesClient(base, timeout=3), tools, store).run(
                "support", "Compare orders 42 and 43.", model="lookup-model", instructions=submitted)
            assert [event["data"] for event in events(store) if event["type"] == "proposal"] == [initial]
            assert [event["data"]["arguments"] for event in attempts(store, "responses.create")] == [initial, second, third]
        assert requests == [{**initial, "stream": False}, {**second, "stream": False}, {**third, "stream": False}]
        assert effects == [42, 43]
        assert result.response_ids == ("r1", "r2", "r3")
        assert result.messages == ({"role": "user", "content": "Compare orders 42 and 43."},
                                   {"role": "assistant", "content": "Both shipped."})
        terminal = [event for event in tools.observations.events() if event["phase"] == "completed"]
        assert [event["call"]["call_id"] for event in terminal] == ["lookup-42", "lookup-43"]
    with closing(sqlite3.connect(path)) as connection, connection:
        assert [json.loads(row[0]) for row in connection.execute("SELECT request_json FROM turns")] == [initial]
        calls = [json.loads(row[0]) for row in connection.execute("SELECT tool_call_json FROM effects ORDER BY rowid")]
        assert [entry["arguments"] for entry in calls if entry["type"] == "model_request"] == [initial, second, third]
        assert [entry["call_id"] for entry in calls if entry["type"] == "function_call"] == ["lookup-42", "lookup-43"]


def test_instruction_replacement_omission_and_session_isolation_over_http_reopen(tmp_path):
    from plaino.responses import ResponsesClient
    from plaino.store import TurnStore

    path = tmp_path / "replacement.sqlite"
    with TurnStore(path) as store:
        for session in ("support", "other", "default"):
            store.create_session(session)
    history = [
        {"role": "user", "content": 'The document quotes "Rule A".'},
        {"role": "assistant", "content": 'I quote "Rule A" as evidence.'},
        {"role": "user", "content": "Use the correction."},
        {"role": "assistant", "content": "Correction received."},
        {"role": "user", "content": "Continue."},
        {"role": "assistant", "content": "Continued."},
        {"role": "user", "content": "Empty rule."},
        {"role": "assistant", "content": "Empty received."},
    ]
    expected = [
        {"model": "gpt-4.1", "instructions": "Rule A", "input": history[:1]},
        {"model": "gpt-4.1", "instructions": "Rule B", "input": history[:3]},
        {"model": "gpt-4.1", "input": history[:5]},
        {"model": "gpt-4.1", "instructions": "", "input": history[:7]},
        {"model": "gpt-4.1", "input": [{"role": "user", "content": "Separate."}]},
        {"model": "gpt-4.1", "input": [{"role": "user", "content": "Default."}]},
    ]
    replies = [response(f"r{index}", message(text)) for index, text in enumerate(
        ['I quote "Rule A" as evidence.', "Correction received.", "Continued.", "Empty received.", "Isolated.", "Default reply."])]
    with direct_provider(*replies) as (base, requests):
        for session, text, kwargs in [
            ("support", history[0]["content"], {"instructions": "Rule A"}),
            ("support", "Use the correction.", {"instructions": "Rule B"}),
            ("support", "Continue.", {"instructions": None}),
            ("support", "Empty rule.", {"instructions": ""}),
            ("other", "Separate.", {"instructions": None}),
            ("default", "Default.", {}),
        ]:
            with TurnStore(path) as store:
                runner(ResponsesClient(base, timeout=3), store=store).run(session, text, **kwargs)
        assert requests == [{**payload, "stream": False} for payload in expected]
    with closing(sqlite3.connect(path)) as connection, connection:
        assert [json.loads(row[0]) for row in connection.execute("SELECT request_json FROM turns ORDER BY rowid")] == expected
        calls = [json.loads(row[0]) for row in connection.execute("SELECT tool_call_json FROM effects ORDER BY rowid")]
        assert [entry["arguments"] for entry in calls] == expected
        publications = [json.loads(row[0]) for row in connection.execute(
            "SELECT content FROM messages WHERE session_id = 'support' ORDER BY message_id")]
        assert [message for receipt in publications for message in receipt["messages"]] == history
        other = json.loads(connection.execute("SELECT content FROM messages WHERE session_id = 'other'").fetchone()[0])
        assert other["messages"] == [{"role": "user", "content": "Separate."}, {"role": "assistant", "content": "Isolated."}]


@pytest.mark.parametrize("invalid", [False, 7, b"private-input", ["private-input"], {"private-input": 1},
                                     "private-high-\ud800", "private-low-\udfff", "private-pair-\ud83d\ude80",
                                     InstructionRule.INVALID, InstructionText("private-pair-\ud83d\ude80")])
def test_invalid_instructions_precede_clock_store_definitions_and_identity(tmp_path, invalid, caplog, capsys):
    from plaino.store import TurnStore

    with TurnStore(tmp_path / "admission.sqlite") as store:
        store.create_session("support")
        store.append_user_message("support", "Existing history quotes a rule.")
        before = store.messages("support"), events(store)
        touched, effects, statements = [], [], []
        tools = registry(lambda order: effects.append(order) or {"status": "shipped"})
        definitions = tools.specifications
        tools.specifications = lambda: touched.append("definitions") or definitions()
        client = Client(response("r1", call()), response("r2", message("Shipped.")))
        turn = runner(client, tools, store, clock=lambda: touched.append("clock") or 0)
        store._connection.set_trace_callback(statements.append)
        results = []
        category = ValueError if isinstance(invalid, str) else TypeError
        with pytest.raises(category) as caught:
            results.append(turn.run("support", "Lookup", instructions=invalid))
        assert type(caught.value) is category
        assert str(caught.value) == ("strings must contain only Unicode scalar values" if category is ValueError
                                     else "instructions must be a string or None")
        assert "private-" not in "".join(traceback.format_exception(caught.value))
        assert_private_diagnostics(caught.value, caplog, capsys)
        assert results == statements == touched == effects == client.requests == tools.observations.events() == []
        assert (store.messages("support"), events(store)) == before
        # The rejected submission did not consume the registry's lookup-42 identity.
        turn.run("support", "Lookup", instructions="Valid current rule")
        assert effects == [42]
        assert len(client.requests) == 2


def test_ambiguous_instruction_request_fences_changed_rule_until_explicit_reconciliation(tmp_path):
    from plaino.responses import ResponsesClient
    from plaino.store import TurnStore

    path = tmp_path / "unknown-instructions.sqlite"
    original = {"model": "gpt-4.1", "instructions": "Rule A", "input": [{"role": "user", "content": "First"}]}
    later = {"model": "gpt-4.1", "instructions": "Rule B", "input": [{"role": "user", "content": "Deliberate later turn"}]}
    with direct_provider(None, response("later", message("New answer"))) as (base, requests):
        with TurnStore(path) as store:
            store.create_session("support")
            with pytest.raises(TurnError):
                runner(ResponsesClient(base, timeout=3), store=store).run("support", "First", instructions="Rule A")
        with TurnStore(path) as store:
            recovered = store.recover("support")
            assert len(recovered) == 1
            unknown = recovered[0]
            assert unknown["request"] == unknown["effects"][0]["tool_call"]["arguments"] == original
            assert unknown["status"] == "needs_reconciliation"
            assert unknown["effects"][0]["status"] == "unknown"
            turn = runner(ResponsesClient(base, timeout=3), store=store)
            with pytest.raises(TurnError) as caught:
                turn.run("support", "Blocked", instructions="Rule B")
            assert caught.value.code == "needs_reconciliation"
            assert store.recover("support") == recovered
            assert requests == [{**original, "stream": False}]
            store.record_observation(unknown["turn_id"], unknown["effects"][0]["effect_id"],
                                     {"caller_lookup": "Earlier outcome established; allow new turn"})
            assert store.messages("support") == []
            assert len(requests) == 1
            result = turn.run("support", "Deliberate later turn", instructions="Rule B")
            assert result.messages == ({"role": "user", "content": "Deliberate later turn"},
                                       {"role": "assistant", "content": "New answer"})
        assert requests == [{**original, "stream": False}, {**later, "stream": False}]
    with closing(sqlite3.connect(path)) as connection, connection:
        assert [json.loads(row[0]) for row in connection.execute("SELECT request_json FROM turns ORDER BY rowid")] == [original, later]


def test_corrected_authority_is_prepared_locally_then_explicitly_submitted():
    from plaino.authority import Authority, adopt, propose
    from plaino.context import Record, Source, assemble, select
    from plaino.context_request import prepare_context_request

    former = Record(Source("support", "policy", "1", "user"), "Publish drafts.")
    corrected = Record(Source("support", "policy", "2", "user"), "Keep drafts private.")
    decision_record = Record(Source("support", "decision", "1", "user"), "Adopt this rule.")
    decision = select(decision_record, start=0, end=len(decision_record.text))
    authority = Authority("support")
    for record in (former, corrected):
        passage = select(record, start=0, end=len(record.text))
        authority = adopt(authority, propose(authority, "storage", passage), decision=decision, current_record=record)
    before = deepcopy((former, corrected, authority))
    client, store = Client(response("r1", message("Private."))), MemoryTurnStore()
    turn = runner(client, store=store)
    prepared = prepare_context_request("support", assemble(
        "support", instructions=authority.instructions, max_items=1, max_bytes=100),
        model="example-model", max_items=1, max_bytes=1000)
    assert prepared.payload == {"model": "example-model", "instructions": "Keep drafts private.", "input": []}
    assert client.requests == events(store) == []
    result = turn.run("support", "Where do drafts go?", model="example-model",
                      instructions=prepared.payload["instructions"])
    assert client.requests == [{"model": "example-model", "instructions": "Keep drafts private.",
                                "input": [{"role": "user", "content": "Where do drafts go?"}]}]
    assert result.messages == ({"role": "user", "content": "Where do drafts go?"}, {"role": "assistant", "content": "Private."})
    provenance, = prepared.provenance
    assert (provenance.source, provenance.start, provenance.end) == (corrected.source, 0, 20)
    assert (provenance.request_path, provenance.request_start, provenance.request_end) == (("instructions",), 0, 20)
    assert (former, corrected, authority) == before
    assert [change.proposal.passage.text for change in authority.history] == ["Publish drafts.", "Keep drafts private."]


def test_complete_prepared_submission_retains_basis_and_explicit_tool_continuation(tmp_path):
    from plaino.responses import ResponsesClient
    from plaino.store import TurnStore

    path = tmp_path / "prepared.sqlite"
    prepared, authority = prepared_drafts()
    effects = []
    tools = registry(lambda order: effects.append(order) or {"order": order, "status": "shipped"})
    definitions = [{"type": "function", "name": "lookup", "description": "Look up an order",
                    "parameters": {"type": "object", "properties": {"order": {"type": "integer"}},
                                   "required": ["order"], "additionalProperties": False}, "strict": False}]
    initial = {**expected_drafts(), "tools": definitions}
    continuation = {"model": "example-model", "previous_response_id": "r1",
                    "instructions": "Keep drafts private.", "tools": definitions,
                    "input": [{"type": "function_call_output", "call_id": "lookup-42",
                               "output": '{"order":42,"status":"shipped"}'}]}

    def clock():
        # Admission captured the mutable payload before clock/store/provider I/O.
        prepared.request.payload["instructions"] = "Changed after admission"
        prepared.request.payload["input"].clear()
        return 10.0

    with direct_provider(response("r1", call()), response("r2", message("Private.")),
                         response("r3", message("Still private."))) as (base, requests):
        with TurnStore(path) as store:
            store.create_session("support")
            store.append_user_message("support", "Unselected history must not be prepended")
            result = runner(ResponsesClient(base, timeout=3), tools, store, clock=clock).run(
                "support", "Where do drafts go?", model="example-model",
                prepared_context=prepared, authority=authority)
            assert result.messages == ({"role": "user", "content": "Where do drafts go?"},
                                       {"role": "assistant", "content": "Private."})
        with TurnStore(path) as store:
            turn = store.recover("support")[0]
            assert turn["request"] == {"schema": "plaino.session.proposal/1", "request": initial,
                                       "context": expected_drafts_basis()}
            assert [effect["tool_call"]["arguments"] for effect in turn["effects"]
                    if effect["tool_call"]["type"] == "model_request"] == [initial, continuation]
            runner(ResponsesClient(base, timeout=3), store=store).run("support", "Continue")
        assert requests == [{**initial, "stream": False}, {**continuation, "stream": False},
                            {"model": "gpt-4.1", "stream": False, "input": [
                                {"role": "user", "content": "Unselected history must not be prepended"},
                                {"role": "user", "content": "Where do drafts go?"},
                                {"role": "assistant", "content": "Private."},
                                {"role": "user", "content": "Continue"}]}]
        assert effects == [42]


def test_prepared_submission_rejects_stale_changed_and_mismatched_inputs_before_io(tmp_path):
    from dataclasses import replace
    from plaino.store import TurnStore

    prepared, authority = prepared_drafts()
    changed, foreign_authority = prepared_drafts(rule="Publish all drafts.")
    correction = Record(Source("project", "storage", "r2", "user"), "Keep accepted drafts private.")
    selected_correction = Passage(correction.source, 0, len(correction.text), correction.text)
    newer = adopt(authority, propose(authority, "storage", selected_correction),
                  decision=Passage(Source("project", "decision", "r2", "user"), 0, 6, "Adopt."),
                  current_record=correction)
    cases = [
        ({"authority": Authority("project")}, prepared),
        ({"authority": newer}, prepared),
        ({"authority": foreign_authority}, prepared),  # Same revision, different accepted rule.
        ({"session_id": "other"}, prepared),
        ({"user_input": "Different draft"}, prepared),
        ({"model": "other-model"}, prepared),
        ({"instructions": "Override"}, prepared),
        ({"authority": None}, prepared),
        ({"max_context_chars": 100}, prepared),
        ({}, replace(prepared, origins=("recent",) * 6)),
        ({}, replace(prepared, request=replace(prepared.request, provenance=()))),
    ]
    changed.request.payload["instructions"] = "Keep drafts private."
    cases.append(({}, changed))
    cyclic, _ = prepared_drafts()
    cyclic.request.payload["extension"] = cyclic.request.payload
    cases.append(({}, cyclic))
    current = prepared.plan.items[-1].passage
    duplicate = prepare_conversation_context(
        prepared.binding, authority=authority, current_input=current, recent=(current,),
        model="example-model", max_items=10, max_bytes=1000, max_request_bytes=10000)
    cases.append(({}, duplicate))

    def forbidden():
        pytest.fail("invalid preparation reached operational I/O")

    path = tmp_path / "rejected-prepared.sqlite"
    with TurnStore(path) as store:
        store.create_session("support")
        client = Client()
        direct = runner(client, store=store, clock=forbidden)
        for options, context in cases:
            args = {"session_id": "support", "user_input": "Where do drafts go?",
                    "model": "example-model", "prepared_context": context, "authority": authority}
            args.update(options)
            with pytest.raises((TypeError, ValueError)):
                direct.run(**args)
        assert store.events("support") == []
        assert client.requests == []
    with TurnStore(path) as store:
        assert store.recover("support") == []


def test_prepared_direct_publication_failure_is_fenced_across_runners_and_reconciled(tmp_path):
    from plaino.store import TurnStore
    from plaino.streaming_store import DurableStreamingTurnError, DurableStreamingTurnRunner

    path = tmp_path / "prepared-publication.sqlite"
    prepared, authority = prepared_drafts()
    with TurnStore(path) as store:
        store.create_session("support")
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("""CREATE TRIGGER reject_publication BEFORE INSERT ON events
            WHEN NEW.kind = 'published' BEGIN SELECT RAISE(ABORT, 'disk failure'); END""")
    client = Client(response("r1", message("Unpublished.")), response("r2", message("Later.")))
    with TurnStore(path) as store:
        with pytest.raises(TurnError):
            runner(client, store=store).run("support", "Where do drafts go?", model="example-model",
                                           prepared_context=prepared, authority=authority)
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("DROP TRIGGER reject_publication")
    with TurnStore(path) as store:
        turn = store.recover("support")[0]
        assert turn["request"] == {"schema": "plaino.session.proposal/1", "request": expected_drafts(),
                                   "context": expected_drafts_basis()}
        assert turn["response"] is None and store.messages("support") == []
        assert turn["effects"][0]["result"]["response"]["id"] == "r1"
        # A tool/evidence observation cannot impersonate explicit reconciliation.
        store.record_attempt(turn["turn_id"], "foreign-evidence", {
            "call_id": "foreign-evidence", "name": "fixture.evidence", "arguments": {}})
        store.record_observation(turn["turn_id"], "foreign-evidence", {
            "schema": "plaino.session.reconciliation/1", "complete": True,
            "evidence": {"quoted": "This is original evidence, not a reconciliation marker"}})
        direct = runner(client, store=store)
        with pytest.raises(TurnError, match="reconciliation"):
            direct.run("support", "Blocked", instructions="New rule")
        class NoStream:
            def stream(self, payload):
                pytest.fail("unreconciled direct publication sent a stream")
        with pytest.raises(DurableStreamingTurnError, match="needs_reconciliation"):
            DurableStreamingTurnRunner(NoStream(), store).run("support", "Blocked")
        with pytest.raises(ValueError):
            direct.reconcile("support", turn["turn_id"], {})
        direct.reconcile("support", turn["turn_id"], {"provider_receipt": "r1 completed",
                                                    "local_readback": "no publication"})
        assert store.messages("support") == []
        direct.run("support", "Deliberate later turn", instructions="New rule")
        assert len(store.messages("support")) == 1
        assert client.requests == [expected_drafts(), {"model": "gpt-4.1", "instructions": "New rule",
                                  "input": [{"role": "user", "content": "Deliberate later turn"}]}]


def test_prepared_direct_reconciliation_write_failure_keeps_durable_fence(tmp_path):
    from plaino.store import TurnStore

    path = tmp_path / "prepared-reconciliation.sqlite"
    prepared, authority = prepared_drafts()
    client = Client(RuntimeError("lost acknowledgement"), response("later", message("Later.")))
    with TurnStore(path) as store:
        store.create_session("support")
        with pytest.raises(TurnError):
            runner(client, store=store).run("support", "Where do drafts go?", model="example-model",
                                           prepared_context=prepared, authority=authority)
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("""CREATE TRIGGER reject_reconciliation BEFORE INSERT ON events
            WHEN NEW.kind = 'observation' AND json_extract(NEW.payload_json, '$.complete') = 1
            BEGIN SELECT RAISE(ABORT, 'reconciliation write failed'); END""")
    with TurnStore(path) as store:
        turn = store.recover("support")[0]
        with pytest.raises(sqlite3.IntegrityError):
            runner(client, store=store).reconcile("support", turn["turn_id"], {
                "provider_receipt": "Earlier outcome established; nothing remains running"})
    with TurnStore(path) as store:
        turn = store.recover("support")[0]
        assert [effect["status"] for effect in turn["effects"]] == ["observed", "unknown"]
        assert turn["request"]["context"] == expected_drafts_basis()
        with pytest.raises(TurnError, match="reconciliation"):
            runner(client, store=store).run("support", "Blocked")
        assert store.messages("support") == [] and client.requests == [expected_drafts()]
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("DROP TRIGGER reject_reconciliation")
    with TurnStore(path) as store:
        direct = runner(client, store=store)
        direct.reconcile("support", turn["turn_id"], {"durable_readback": "marker incomplete; no publication"})
        direct.run("support", "Deliberate later work")
        assert len(client.requests) == 2 and len(store.messages("support")) == 1


def test_representative_order_lookup_advertises_definitions_and_correlates_multiple_calls():
    store, effects = MemoryTurnStore(), []

    def lookup(order):
        assert attempts(store, "lookup")[-1]["data"]["arguments"] == json.dumps({"order": order}, separators=(",", ":"))
        model_evidence = [event for event in events(store) if event["type"] == "observation"]
        assert model_evidence[0]["data"]["response"]["id"] == "r1"
        effects.append(order)
        return {"status": "shipped", "order": order}

    tools = registry(lookup)
    client = Client(response("r1", call(), call("lookup-43", arguments='{"order":43}')),
                    response("r2", message("Both orders shipped.")))
    result = runner(client, tools, store).run("support", "Where are orders 42 and 43?")
    assert effects == [42, 43]
    assert client.requests[0]["tools"] == tools.specifications()
    assert client.requests[1]["tools"] == tools.specifications()
    assert client.requests[1]["previous_response_id"] == "r1"
    assert client.requests[1]["input"] == [
        {"type": "function_call_output", "call_id": "lookup-42", "output": '{"status":"shipped","order":42}'},
        {"type": "function_call_output", "call_id": "lookup-43", "output": '{"status":"shipped","order":43}'},
    ]
    assert result.response_ids == ("r1", "r2")
    assert result.telemetry["tool_calls"] == 2
    assert [event["type"] for event in events(store)] == [
        "proposal", "attempt", "observation", "attempt", "observation", "attempt",
        "observation", "attempt", "observation", "published",
    ]


def test_history_uses_published_text_and_detaches_result_evidence():
    store = MemoryTurnStore()
    result = runner(Client(response("r1", message("Shipped"))), store=store).run("support", "Where is order 42?")
    result.messages[-1]["content"] = "forged message"
    result.output[-1]["content"][0]["text"] = "forged evidence"
    result.responses[0]["output"][0]["content"][0]["text"] = "forged response"
    result.telemetry["response_ids"].clear()
    result.telemetry["usage"]["input_tokens"] = 999
    exposed = store.messages("support")
    exposed[0]["content"] = "forged history"
    exposed_events = store.events("support")
    exposed_events[-1]["data"]["messages"].clear()
    client = Client(response("r2", message("Tomorrow")))
    runner(client, store=store).run("support", "When will it arrive?")
    assert client.requests[0]["input"] == [
        {"role": "user", "content": "Where is order 42?"},
        {"role": "assistant", "content": "Shipped"},
        {"role": "user", "content": "When will it arrive?"},
    ]
    original = events(store)[-5]["data"]
    assert original["responses"][0]["output"][0]["content"][0]["text"] == "Shipped"
    assert original["telemetry"]["usage"]["input_tokens"] == 17


@pytest.mark.parametrize("missing", [False, True])
def test_direct_telemetry_sums_only_reported_usage_across_tool_continuations(missing):
    first = response("r1", call())
    first["usage"] = {"input_tokens": 10, "output_tokens": 0,
                      "input_tokens_details": {"cached_tokens": 8},
                      "private_metadata": "private-usage"}
    second = response("r2", message("private-response-text"))
    second["usage"] = {"output_tokens": 3, "input_tokens_details": {"cached_tokens": 0}}
    if not missing:
        second["usage"]["input_tokens"] = 20
    result = runner(Client(first, second), registry(),
                    clock=iter([20, 20, 24, 25, 26]).__next__).run("support", "private-prompt")
    assert result.telemetry["usage"] == {
        "input_tokens": None if missing else 30, "output_tokens": 3, "cached_tokens": 8}
    assert result.telemetry["time_to_first_response_seconds"] == 0
    assert result.telemetry["total_latency_seconds"] == 6
    assert result.telemetry["response_count"] == 2
    assert result.telemetry["tool_calls"] == 1
    assert result.telemetry["model"] == "gpt-4.1"
    encoded = json.dumps(result.telemetry, allow_nan=False)
    assert "private-" not in encoded
    assert "observed-model" not in encoded
    second["usage"]["output_tokens"] = 999
    assert result.telemetry["usage"]["output_tokens"] == 3


@pytest.mark.parametrize("invalid", [None, 0, 1, 0.0, "true", []])
def test_direct_usage_details_option_rejects_before_injected_boundary_access(invalid):
    class Boundary:
        def __getattribute__(self, name):
            pytest.fail(f"injected boundary accessed: {name}")

        def __call__(self):
            pytest.fail("clock called")

    boundary = Boundary()
    with pytest.raises(TypeError, match="^include_usage_details must be a bool$"):
        TurnRunner(boundary, boundary, boundary, clock=boundary, include_usage_details=invalid)


@pytest.mark.parametrize("options", [{}, {"include_usage_details": False}])
def test_default_direct_usage_ignores_detailed_fields_and_preserves_request(options):
    raw = response("r1", message("Hello"))
    raw["usage"].update(total_tokens=True, output_tokens_details="private-ignored-details")
    client = Client(raw)
    result = runner(client, **options).run("support", "Hi", model="requested-model")
    assert client.requests == [{"model": "requested-model", "input": [{"role": "user", "content": "Hi"}]}]
    assert result.telemetry["usage"] == {
        "input_tokens": 17, "output_tokens": 5, "cached_tokens": None}
    assert result.responses == (raw,)


@pytest.fixture
def order_session(tmp_path):
    from plaino.store import TurnStore

    open_store = partial(TurnStore, tmp_path / "orders.sqlite")
    with open_store() as store:
        store.create_session("support")
    effects = []
    return open_store, registry(lambda order: effects.append(order) or "shipped"), effects


def test_detailed_direct_usage_survives_real_tool_continuation_and_sqlite_reopen(order_session):
    from plaino.responses import ResponsesClient

    open_store, tools, effects = order_session
    first, second = response("r1", call()), response("r2", message("private-answer"))
    first["usage"] = {"input_tokens": 6, "output_tokens": 4, "total_tokens": 12,
                      "output_tokens_details": {"reasoning_tokens": 3, "private": "private-details"}}
    second["model"] = "observed-model-v2"
    second["usage"] = {"input_tokens": 7, "output_tokens": 1, "total_tokens": 8,
                       "output_tokens_details": {"reasoning_tokens": 0}, "private": "private-usage"}
    originals = deepcopy([first, second])
    with direct_provider(first, second) as (base, requests), open_store() as store:
        turns = runner(ResponsesClient(base, timeout=3), tools, store,
                       clock=iter(range(5)).__next__, include_usage_details=True)
        result = turns.run("support", "private-prompt", model="requested-model")
    expected_telemetry = {
        "model": "requested-model", "response_ids": ["r1", "r2"], "response_count": 2,
        "tool_calls": 1, "status": "completed", "timing_error": None,
        "time_to_first_response_seconds": 1.0, "total_latency_seconds": 4.0,
        "usage": {"input_tokens": 13, "output_tokens": 5, "cached_tokens": None,
                  "total_tokens": 20, "reasoning_tokens": 3},
    }
    assert result.telemetry == expected_telemetry
    assert "private-" not in json.dumps(result.telemetry)
    assert "observed-model" not in json.dumps(result.telemetry)
    assert result.responses == tuple(originals)
    assert requests == [
        {"model": "requested-model", "input": [{"role": "user", "content": "private-prompt"}],
         "tools": tools.specifications(), "stream": False},
        {"model": "requested-model", "previous_response_id": "r1", "tools": tools.specifications(),
         "input": [{"type": "function_call_output", "call_id": "lookup-42", "output": '"shipped"'}],
         "stream": False},
    ]
    assert effects == [42]
    result.telemetry["usage"]["total_tokens"] = 999
    result.responses[0]["usage"]["output_tokens_details"]["reasoning_tokens"] = 999
    first["usage"]["total_tokens"] = 999
    with open_store() as reopened:
        publication = json.loads(reopened.messages("support")[0]["content"])
        assert publication["responses"] == originals
        assert publication["telemetry"] == {**expected_telemetry, "total_latency_seconds": 3.0}
        observed = [event["data"]["response"] for event in events(reopened)
                    if event["type"] == "observation" and event["data"].get("type") == "model_response"]
        assert observed == originals
        assert len(attempts(reopened, "responses.create")) == 2
        assert len(attempts(reopened, "lookup")) == 1
        recovered, = reopened.recover("support")
        assert recovered["response"] == publication
        assert all(effect["status"] == "observed" for effect in recovered["effects"])


@pytest.mark.parametrize("first_details,second_details,expected", [
    ({}, {"total_tokens": 8, "output_tokens_details": {"reasoning_tokens": 0}}, (None, None)),
    ({"total_tokens": 12, "output_tokens_details": {"reasoning_tokens": 3}}, {}, (None, None)),
    ({"total_tokens": 12}, {"total_tokens": 8, "output_tokens_details": {"reasoning_tokens": 0}}, (20, None)),
    ({"output_tokens_details": {"reasoning_tokens": 3}},
     {"total_tokens": 8, "output_tokens_details": {"reasoning_tokens": 0}}, (None, 3)),
    ({"total_tokens": 12, "output_tokens_details": {"reasoning_tokens": 3}},
     {"output_tokens_details": {"reasoning_tokens": 0}}, (None, 3)),
    ({"total_tokens": 0, "output_tokens_details": {"reasoning_tokens": 0}},
     {"total_tokens": 0, "output_tokens_details": {"reasoning_tokens": 0}}, (0, 0)),
    ({"total_tokens": None, "output_tokens_details": None},
     {"total_tokens": 8, "output_tokens_details": {"reasoning_tokens": 0}}, (None, None)),
])
def test_detailed_direct_usage_aggregates_only_reported_counters(first_details, second_details, expected):
    first, second = response("r1", call()), response("r2", message("Reasoning tokens: 123"))
    first["usage"].update(first_details)
    second["usage"].update(second_details)
    result = runner(Client(first, second), registry(), include_usage_details=True).run("support", "Hi")
    assert result.telemetry["usage"] == {
        "input_tokens": 34, "output_tokens": 10, "cached_tokens": None,
        "total_tokens": expected[0], "reasoning_tokens": expected[1]}


def test_missing_middle_total_stays_unknown_across_reopen_and_default_followup(order_session):
    open_store, tools, effects = order_session
    first = response("r1", call())
    middle = response("r2", call("lookup-43", arguments='{"order":43}'))
    last = response("r3", message("Both shipped."))
    first["usage"].update(total_tokens=22, output_tokens_details={"reasoning_tokens": 3})
    middle["usage"]["output_tokens_details"] = {"reasoning_tokens": 0}
    last["usage"].update(total_tokens=22, output_tokens_details={"reasoning_tokens": 2})
    client = Client(first, middle, last)
    with open_store() as store:
        result = runner(client, tools, store, include_usage_details=True).run("support", "Orders 42 and 43?")
    expected = {"input_tokens": 51, "output_tokens": 15, "cached_tokens": None,
                "total_tokens": None, "reasoning_tokens": 5}
    assert result.telemetry["usage"] == expected
    assert [request.get("previous_response_id") for request in client.requests] == [None, "r1", "r2"]
    assert effects == [42, 43]

    with open_store() as reopened:
        published, = reopened.messages("support")
        assert json.loads(published["content"])["telemetry"]["usage"] == expected
        followup = Client(response("r4", message("Tomorrow.")))
        answer = runner(followup, store=reopened).run("support", "When will they arrive?")
        assert answer.telemetry["usage"] == {"input_tokens": 17, "output_tokens": 5, "cached_tokens": None}
        assert followup.requests == [{"model": "gpt-4.1", "input": [
            {"role": "user", "content": "Orders 42 and 43?"},
            {"role": "assistant", "content": "Both shipped."},
            {"role": "user", "content": "When will they arrive?"},
        ]}]
        assert reopened.messages("support")[0] == published


@pytest.mark.parametrize("stage,malformed", [
    ("first_tool", {"total_tokens": True}),
    ("next_tool", {"total_tokens": -1}),
    ("first_tool", {"total_tokens": 1.5}),
    ("answer", {"total_tokens": "private-count"}),
    ("next_tool", {"output_tokens_details": {"reasoning_tokens": False}}),
    ("first_tool", {"output_tokens_details": {"reasoning_tokens": -1}}),
    ("answer", {"output_tokens_details": {"reasoning_tokens": 1.5}}),
    ("first_tool", {"output_tokens_details": {"reasoning_tokens": "private-count"}}),
    ("first_tool", {"output_tokens_details": []}),
    ("next_tool", {"output_tokens_details": "private-container"}),
])
def test_invalid_detailed_usage_retains_sqlite_evidence_before_further_effects(order_session, stage, malformed):
    open_store, tools, effects = order_session
    replies = [response("r1", call("first"))]
    if stage != "first_tool":
        replies.append(response("r2", call("never") if stage == "next_tool" else message("Unpublished")))
    replies[-1]["usage"].update(malformed)
    originals = deepcopy(replies)
    expected_effects = [] if stage == "first_tool" else [42]
    client = Client(*replies)
    with open_store() as store, pytest.raises(TurnError) as caught:
        runner(client, tools, store, include_usage_details=True).run("support", "Hi")
    failure = caught.value
    assert failure.code == failure.result.telemetry["status"] == "invalid_usage"
    assert failure.result.responses == tuple(originals)
    assert failure.result.messages == ()
    assert failure.pending_observation is None
    assert effects == expected_effects
    assert len(client.requests) == len(originals)
    assert "private-" not in str(failure) + json.dumps(failure.result.telemetry)
    with open_store() as reopened:
        assert reopened.messages("support") == []
        assert events(reopened)[-1]["data"] == {"type": "model_response", "response": originals[-1]}
        assert len(attempts(reopened, "lookup")) == len(expected_effects)
        recovered, = reopened.recover("support")
        assert recovered["response"] is None
        assert all(effect["status"] == "observed" for effect in recovered["effects"])
        followup = Client(response("next", message("Next")))
        runner(followup, store=reopened).run("support", "New question")
        assert followup.requests[0]["input"] == [{"role": "user", "content": "New question"}]
        assert effects == expected_effects


def test_detailed_direct_usage_keeps_unknown_continuation_fenced_after_sqlite_reopen(order_session):
    from plaino.responses import ResponsesClient

    open_store, tools, effects = order_session
    first = response("r1", call())
    first["usage"].update(total_tokens=12, output_tokens_details={"reasoning_tokens": 3})
    with direct_provider(first, None) as (base, requests), open_store() as store:
        turns = runner(ResponsesClient(base, timeout=3), tools, store, include_usage_details=True)
        with pytest.raises(TurnError) as caught:
            turns.run("support", "Hi")
    assert len(requests) == 2
    assert effects == [42]
    assert caught.value.result.telemetry["status"] == "unknown"
    assert caught.value.result.telemetry["usage"] == {
        "input_tokens": 17, "output_tokens": 5, "cached_tokens": None,
        "total_tokens": 12, "reasoning_tokens": 3}
    with open_store() as reopened:
        assert reopened.messages("support") == []
        recovered, = reopened.recover("support")
        assert recovered["status"] == "needs_reconciliation"
        assert [effect["status"] for effect in recovered["effects"]] == ["observed", "observed", "unknown"]
        retry = Client(response("retry", message("Never")))
        with pytest.raises(TurnError) as retried:
            runner(retry, registry(lambda order: effects.append(order)), reopened,
                   include_usage_details=True).run("support", "Hi again")
        assert retried.value.code == "needs_reconciliation"
        assert retried.value.result.telemetry["usage"] == {
            "input_tokens": None, "output_tokens": None, "cached_tokens": None,
            "total_tokens": None, "reasoning_tokens": None}
        assert retry.requests == []
        assert effects == [42]


@pytest.mark.parametrize("usage", [None, {}, {"input_tokens": None, "input_tokens_details": None}])
def test_missing_provider_usage_remains_unknown(usage):
    raw = response("r1", message("Hello"))
    raw["usage"] = usage
    result = runner(Client(raw)).run("support", "Hi")
    assert result.telemetry["usage"] == {
        "input_tokens": None, "output_tokens": None, "cached_tokens": None}


@pytest.mark.parametrize("usage", [
    [], "private-malformed-usage", {"input_tokens_details": []},
    {"input_tokens": True}, {"input_tokens": -1}, {"output_tokens": 1.5},
    {"output_tokens": "3"}, {"input_tokens_details": {"cached_tokens": False}},
    {"input_tokens_details": {"cached_tokens": -2}},
])
def test_malformed_usage_stops_before_tools_and_preserves_original_observation(usage):
    raw = response("r1", call())
    raw["usage"] = usage
    effects, store = [], MemoryTurnStore()
    client = Client(raw)
    with pytest.raises(TurnError) as caught:
        runner(client, registry(lambda order: effects.append(order)), store,
               clock=iter([10, 11, 12]).__next__).run("support", "lookup")
    failure = caught.value
    assert failure.code == failure.result.telemetry["status"] == "invalid_usage"
    assert failure.result.responses == (raw,)
    assert failure.result.telemetry["response_count"] == 1
    assert failure.result.telemetry["time_to_first_response_seconds"] == 1
    assert failure.result.telemetry["total_latency_seconds"] == 2
    assert failure.pending_observation is None
    assert events(store)[-1]["data"]["response"] == raw
    assert effects == store.messages("support") == []
    assert len(client.requests) == 1
    assert "private-malformed-usage" not in str(failure)
    assert "private-malformed-usage" not in json.dumps(failure.result.telemetry)


@pytest.mark.parametrize("times,observed,published", [
    ([float("nan")], False, False),
    ([10, True], True, False),
    ([10, 9], True, False),
    ([10, float("inf")], True, False),
    ([10, "private-clock-value"], True, False),
    ([10, 10, 10**400], True, False),
    ([-1e308, 1e308], True, False),
    ([10, 11, 12, float("nan")], True, True),
])
def test_invalid_clock_is_visible_without_erasing_observations_or_publication(times, observed, published):
    raw, store = response("r1", message("Hello")), MemoryTurnStore()
    client = Client(raw)
    turn = runner(client, store=store, clock=iter(times).__next__)
    if published:
        result = turn.run("support", "Hi")
        assert result.telemetry["status"] == "completed"
        assert events(store)[-1]["type"] == "published"
    else:
        with pytest.raises(TurnError) as caught:
            turn.run("support", "Hi")
        result = caught.value.result
        assert caught.value.code == result.telemetry["status"] == "invalid_clock"
        assert store.messages("support") == []
    assert result.telemetry["timing_error"] == "invalid_clock"
    assert result.telemetry["total_latency_seconds"] is None
    assert len(client.requests) == int(observed)
    assert result.responses == ((raw,) if observed else ())
    if observed:
        assert events(store)[2]["data"]["response"] == raw
    json.dumps(result.telemetry, allow_nan=False)


@pytest.mark.parametrize("times,first,published,total", [
    ([2**53, 2**53 + 1, 2**53 + 2, 2**53 + 3], 1.0, 2.0, 3.0),
    ([-2**53 - 3, -2**53 - 2, -2**53 - 1, -2**53], 1.0, 2.0, 3.0),
    ([2**53 + 1, float(2**53 + 2), 2**53 + 3, float(2**53 + 4)], 1.0, 2.0, 3.0),
    ([float(2**53), 2**53 + 1, float(2**53 + 2), 2**53 + 3], 1.0, 2.0, 3.0),
    ([float(2**53), float(2**53 + 1), float(2**53 + 2), float(2**53 + 3)], 0.0, 2.0, 4.0),
    ([2**53 + 1] * 4, 0.0, 0.0, 0.0),
])
def test_direct_clock_preserves_represented_differences(times, first, published, total):
    samples, reads = iter(times), []

    def clock():
        reads.append(next(samples))
        return reads[-1]

    store = MemoryTurnStore()
    result = runner(Client(response("r1", message("A"))), store=store, clock=clock).run(
        "chat", "Q", model="m")
    assert result.telemetry["time_to_first_response_seconds"] == first
    assert result.telemetry["total_latency_seconds"] == total
    assert result.telemetry["timing_error"] is None
    receipt = json.loads(store.messages("chat")[0]["content"])
    assert receipt["telemetry"]["time_to_first_response_seconds"] == first
    assert receipt["telemetry"]["total_latency_seconds"] == published
    assert reads == times  # Start, response, submission, acknowledgement only.


@pytest.mark.parametrize("times", [
    [2**53 + 1, 2**53],
    [-2**53, -2**53 - 1],
    [2**53 + 1, float(2**53)],
])
def test_large_clock_regression_retains_response_before_rejecting_tools(times, caplog, capsys):
    raw = response("r1", call())
    client, effects, store = Client(raw), [], MemoryTurnStore()
    with pytest.raises(TurnError) as caught:
        runner(client, registry(lambda order: effects.append(order)), store,
               clock=iter(times).__next__).run("support", "Q", model="m")
    failure = caught.value
    assert failure.code == failure.result.telemetry["status"] == "invalid_clock"
    assert failure.result.telemetry["timing_error"] == "invalid_clock"
    assert failure.result.telemetry["time_to_first_response_seconds"] is None
    assert failure.result.telemetry["total_latency_seconds"] is None
    assert failure.result.telemetry["usage"] == {
        "input_tokens": 17, "output_tokens": 5, "cached_tokens": None}
    assert failure.result.responses == (raw,)
    assert failure.result.response_ids == ("r1",)
    assert failure.pending_observation is None
    assert [event["type"] for event in events(store)] == ["proposal", "attempt", "observation"]
    assert events(store)[-1]["data"] == {"type": "model_response", "response": raw}
    assert effects == store.messages("support") == []
    assert len(client.requests) == 1
    diagnostic = "".join(traceback.format_exception(failure)) + caplog.text
    captured = capsys.readouterr()
    assert all(str(sample) not in diagnostic + captured.out + captured.err for sample in times)


def test_large_clock_durations_survive_multiround_sqlite_publication(tmp_path):
    from plaino.store import TurnStore

    replies = [response("r1", call("first")), response("r2", call("second")),
               response("r3", message("A"))]
    client, effects = Client(*replies), []
    path = tmp_path / "clock.sqlite"
    with TurnStore(path) as store:
        store.create_session("support")
        result = runner(client, registry(lambda order: effects.append(order) or "shipped"), store,
                        clock=iter([2**53 + n for n in range(6)]).__next__).run(
                            "support", "Q", model="m", instructions="Use the current rule.")
    assert effects == [42, 42]
    assert [request.get("previous_response_id") for request in client.requests] == [None, "r1", "r2"]
    assert all(request["instructions"] == "Use the current rule." for request in client.requests)
    assert result.telemetry["time_to_first_response_seconds"] == 1.0
    assert result.telemetry["total_latency_seconds"] == 5.0
    with TurnStore(path) as reopened:
        receipt = json.loads(reopened.messages("support")[0]["content"])
        assert receipt["responses"] == replies
        assert receipt["telemetry"] == {**result.telemetry, "total_latency_seconds": 4.0}
        recovered, = reopened.recover("support")
        assert recovered["response"] == receipt
        assert [effect["call_id"] for effect in recovered["effects"]] == [
            f"{result.turn_id}:model:0", "first", f"{result.turn_id}:model:1", "second",
            f"{result.turn_id}:model:2"]
        assert all(effect["status"] == "observed" for effect in recovered["effects"])
        assert [effect["result"] for effect in recovered["effects"]][1::2] == [
            {"type": "function_call_output", "call_id": name, "output": '"shipped"'}
            for name in ("first", "second")]


@pytest.mark.parametrize("times", [
    [2**53, 2**53 + 1, 2**53],  # Later response, before its proposed tool.
    [2**53, 2**53 + 1, 2**53 + 2, 2**53 + 1],  # Publication submission.
])
def test_later_clock_regression_preserves_observed_effects_without_replay(tmp_path, times):
    from plaino.store import TurnStore

    first = response("r1", call("first"))
    second = response("r2", call("never") if len(times) == 3 else message("A"))
    client, effects = Client(first, second), []
    path = tmp_path / "rejected-clock.sqlite"
    with TurnStore(path) as store:
        store.create_session("support")
        with pytest.raises(TurnError) as caught:
            runner(client, registry(lambda order: effects.append(order) or "shipped"), store,
                   clock=iter(times).__next__).run("support", "Q", instructions="Current rule.")
    failure = caught.value
    assert failure.code == failure.result.telemetry["timing_error"] == "invalid_clock"
    assert failure.result.responses == (first, second)
    assert failure.result.telemetry["time_to_first_response_seconds"] == 1.0
    assert failure.result.telemetry["total_latency_seconds"] is None
    assert failure.result.telemetry["tool_calls"] == 1
    assert len(client.requests) == 2
    assert all(request["instructions"] == "Current rule." for request in client.requests)
    with TurnStore(path) as reopened:
        assert reopened.messages("support") == []
        recovered, = reopened.recover("support")
        assert recovered["status"] == "proposed"
        assert recovered["response"] is None
        assert [effect["call_id"] for effect in recovered["effects"]] == [
            f"{failure.result.turn_id}:model:0", "first", f"{failure.result.turn_id}:model:1"]
        assert all(effect["status"] == "observed" for effect in recovered["effects"])
        assert recovered["effects"][1]["result"] == {
            "type": "function_call_output", "call_id": "first", "output": '"shipped"'}
        assert recovered["effects"][2]["result"] == {"type": "model_response", "response": second}
        # Inspection cannot continue or replay the stopped turn. A new deliberate
        # question uses only published history, without resubmitting old calls.
        assert effects == [42]
        followup = Client(response("next", message("Next")))
        runner(followup, registry(lambda order: effects.append(order)), reopened).run(
            "support", "New question", instructions="Replacement rule.")
        assert followup.requests[0]["input"] == [{"role": "user", "content": "New question"}]
        assert followup.requests[0]["instructions"] == "Replacement rule."
        assert effects == [42]


@pytest.mark.parametrize("acknowledgement", [2**53, float("nan")])
def test_clock_acknowledgement_failure_keeps_sqlite_publication(tmp_path, acknowledgement):
    from plaino.store import TurnStore

    path = tmp_path / "acknowledgement.sqlite"
    raw = response("r1", message("A"))
    with TurnStore(path) as store:
        store.create_session("support")
        result = runner(Client(raw), store=store,
                        clock=iter([2**53, 2**53, 2**53 + 1, acknowledgement]).__next__).run("support", "Q")
    assert result.telemetry["status"] == "completed"
    assert result.telemetry["time_to_first_response_seconds"] == 0.0
    assert result.telemetry["total_latency_seconds"] is None
    assert result.telemetry["timing_error"] == "invalid_clock"
    with TurnStore(path) as reopened:
        receipt = json.loads(reopened.messages("support")[0]["content"])
        assert receipt["responses"] == [raw]
        assert receipt["telemetry"] == {
            **result.telemetry, "total_latency_seconds": 1.0, "timing_error": None}
        recovered, = reopened.recover("support")
        assert recovered["status"] == "published"
        assert recovered["response"] == receipt


@pytest.mark.parametrize("boundary", ["request", "observation", "publication"])
def test_boundary_exception_stays_primary_when_large_clock_regresses(boundary):
    original = OSError("private-boundary-error")

    class BrokenStore(MemoryTurnStore):
        def record_observation(self, *args):
            if boundary == "observation":
                raise original
            return super().record_observation(*args)

        def publish_turn(self, *args):
            raise original

    raw = response("r1", message("A"))
    client = Client(original if boundary == "request" else raw)
    times = ([2**53, 2**53 + 1, 2**53 + 2, 2**53 + 1] if boundary == "publication"
             else [2**53 + 1, 2**53])
    with pytest.raises(TurnError) as caught:
        runner(client, store=BrokenStore(), clock=iter(times).__next__).run("support", "Q")
    failure = caught.value
    assert failure.__cause__ is original
    assert failure.code == "boundary_error"
    assert failure.result.telemetry["status"] == "unknown"
    assert failure.result.telemetry["timing_error"] == "invalid_clock"
    assert failure.result.telemetry["total_latency_seconds"] is None
    assert failure.result.responses == (() if boundary == "request" else (raw,))
    assert len(client.requests) == 1
    assert "private-" not in json.dumps(failure.result.telemetry)


def test_clock_exception_does_not_mask_ambiguous_request_or_enable_retry():
    def broken_clock():
        yield 10
        raise RuntimeError("private-clock-error")

    store, client = MemoryTurnStore(), Client(TimeoutError("private-provider-error"))
    with pytest.raises(TurnError) as caught:
        runner(client, store=store, clock=broken_clock().__next__).run("support", "Hi")
    assert isinstance(caught.value.__cause__, TimeoutError)
    assert caught.value.result.telemetry["status"] == "unknown"
    assert caught.value.result.telemetry["timing_error"] == "invalid_clock"
    assert caught.value.result.telemetry["time_to_first_response_seconds"] is None
    assert "private-" not in json.dumps(caught.value.result.telemetry)
    retry = Client(response("r2", message("Hi")))
    with pytest.raises(TurnError) as retried:
        runner(retry, store=store).run("support", "Hi")
    assert retried.value.result.telemetry["status"] == "needs_reconciliation"
    assert retry.requests == store.messages("support") == []


@pytest.mark.parametrize("kind", ["unknown", "invalid_arguments"])
def test_registry_validates_and_returns_correlated_errors_without_hidden_retry(kind):
    effects = []

    def handler(order):
        effects.append(order)
        raise RuntimeError("private handler contents")

    proposed = call(name="missing") if kind == "unknown" else call(arguments='{"order":"bad"}') if kind == "invalid_arguments" else call()
    client, store = Client(response("r1", proposed), response("r2", message("Unable to look up order."))), MemoryTurnStore()
    runner(client, registry(handler), store).run("support", "Where is order 42?")
    observed = client.requests[1]["input"][0]
    assert observed["call_id"] == "lookup-42"
    assert json.loads(observed["output"])["error"]["code"] == ("unknown_tool" if kind == "unknown" else kind)
    assert "private handler contents" not in observed["output"]
    assert effects == ([42] if kind == "handler_error" else [])


@pytest.mark.parametrize("failure", ["handler_error", "invalid_result"])
@pytest.mark.parametrize("retry_in_batch", [False, True])
def test_ambiguous_charge_fences_changed_ids_and_retains_unresolved_effect(failure, retry_in_batch):
    effects, store = [], MemoryTurnStore()

    def charge(order):
        effects.append(order)
        if failure == "handler_error":
            raise TimeoutError("lost acknowledgement")
        return object()

    first, retry = call("charge-1"), call("charge-2")
    client = Client(response("r1", first, retry) if retry_in_batch else response("r1", first),
                    response("r2", retry), response("r3", message("Charged twice")))
    with pytest.raises(TurnError) as caught:
        runner(client, registry(charge), store).run("support", "Charge order 42 once")
    assert effects == [42]
    assert len(client.requests) == 1
    assert caught.value.code == "needs_reconciliation"
    assert store.messages("support") == []
    assert caught.value.pending_observation["dispatch"]["phase"] == "failed"
    assert caught.value.pending_observation["dispatch"]["handler_started"] is True
    evidence = events(store)[-1]["data"]
    assert evidence["phase"] == "failed"
    assert json.loads(evidence["result"]["output"])["error"]["code"] == failure
    retry_client = Client(response("new-turn", call("charge-3")))
    with pytest.raises(TurnError) as retried:
        runner(retry_client, registry(charge), store).run("support", "Retry with a new ID")
    assert retried.value.code == "needs_reconciliation"
    assert retry_client.requests == []
    assert effects == [42]


def test_successful_error_shaped_handler_data_continues_and_publishes():
    value = {"error": {"code": "handler_error", "message": "application data"}}
    client, store = Client(response("r1", call()), response("r2", message("Handled"))), MemoryTurnStore()
    result = runner(client, registry(lambda order: value), store).run("support", "lookup")
    assert json.loads(client.requests[1]["input"][0]["output"]) == value
    assert result.telemetry["status"] == "completed"
    assert events(store)[-1]["type"] == "published"


@pytest.mark.parametrize("connected", [False, True])
def test_missing_observer_wiring_never_implies_success(connected):
    effects, store = [], MemoryTurnStore()
    tools = registry(lambda order: effects.append(order) or "shipped")
    client = Client(response("r1", call()))
    with pytest.raises(TurnError) as caught:
        TurnRunner(client, tools, store,
                   tool_observations=ToolObservations() if connected else None).run("support", "lookup")
    assert caught.value.code == ("needs_reconciliation" if connected else "missing_tool_observations")
    assert effects == ([42] if connected else [])
    assert len(client.requests) == 1
    assert len(attempts(store, "lookup")) == int(connected)
    assert store.messages("support") == []


def test_caller_reconciliation_allows_explicit_new_admission():
    store, effects = MemoryTurnStore(), []

    def charge(order):
        effects.append(order)
        raise TimeoutError()

    with pytest.raises(TurnError) as caught:
        runner(Client(response("r1", call())), registry(charge), store).run("support", "charge once")
    pending = caught.value.pending_observation
    # Only caller-owned evidence may settle the original effect; the runner
    # neither infers settlement from failure nor retries the dispatch.
    store.record_observation(caught.value.result.turn_id, pending["effect_id"],
                             {"reconciled": True, "charged": True})
    client = Client(response("r2", message("Your charge was confirmed.")))
    runner(client, store=store).run("support", "Confirm the reconciled charge")
    assert len(client.requests) == 1
    assert effects == [42]


def test_terminal_observer_failure_preserves_unknown_attempt_and_original_fact():
    effects, store, observations = [], MemoryTurnStore(), ToolObservations()

    def observer(event):
        observations(event)
        if event["phase"] == "failed":
            raise OSError("terminal delivery lost")

    def charge(order):
        effects.append(order)
        raise TimeoutError()

    tools = ToolRegistry(observe=observer)
    tools.register("lookup", "Charge", {"type": "object"}, charge)
    with pytest.raises(TurnError) as caught:
        TurnRunner(Client(response("r1", call())), tools, store,
                   tool_observations=observations).run("support", "charge")
    assert caught.value.__cause__.observation["handler_started"] is True
    assert observations.events()[-1]["phase"] == "failed"
    assert effects == [42]
    assert events(store)[-1]["type"] == "attempt"
    assert store.messages("support") == []


@pytest.mark.parametrize("across_continuation", [False, True])
def test_duplicate_call_id_fences_dispatch_even_with_registry_without_deduplication(
        message_store, across_continuation):
    class DispatchBoundary:
        def __init__(self):
            self.effects = []
            self.observations = ToolObservations()

        def specifications(self):
            return registry().specifications()

        def dispatch(self, item):
            self.effects.append(item["call_id"])
            result = {"type": "function_call_output", "call_id": item["call_id"], "output": "true"}
            self.observations({"phase": "completed", "call": item,
                               "result": result, "handler_started": True})
            return result

    tools, store = DispatchBoundary(), message_store
    responses = [response("r1", call()), response("r2", call())] if across_continuation else [response("r1", call(), call())]
    original = deepcopy(responses)
    client = Client(*responses)
    with pytest.raises(TurnError) as caught:
        runner(client, tools, store).run("support", "lookup")
    assert caught.value.code == "duplicate_call"
    assert tools.effects == (["lookup-42"] if across_continuation else [])
    assert len(attempts(store, "lookup")) == int(across_continuation)
    assert len(client.requests) == len(attempts(store, "responses.create")) == len(responses)
    assert [event["data"]["response"] for event in events(store)
            if event["type"] == "observation" and event["data"].get("type") == "model_response"] == original
    assert [event["type"] for event in events(store)] == (
        ["proposal", "attempt", "observation", "attempt", "observation", "attempt", "observation"]
        if across_continuation else ["proposal", "attempt", "observation"])
    assert caught.value.result.responses == tuple(original)
    assert caught.value.result.messages == ()
    assert responses == original
    assert store.messages("support") == []


@pytest.mark.parametrize("cancel_at", ["before_request", "provider_returns", "first_tool_completes"])
@pytest.mark.parametrize("token_type", [threading.Event, CancellationToken])
def test_cancellation_fences_every_effect_that_has_not_started(cancel_at, token_type):
    cancelled, effects, store = token_type(), [], MemoryTurnStore()
    request_cancel = cancelled.request if isinstance(cancelled, CancellationToken) else cancelled.set

    class CancellingClient(Client):
        def create(self, payload):
            result = super().create(payload)
            if cancel_at == "provider_returns":
                request_cancel()
            return result

    def lookup(order):
        effects.append(order)
        request_cancel()
        return order

    if cancel_at == "before_request":
        request_cancel()
    client = CancellingClient(response("r1", call(), call("lookup-43", arguments='{"order":43}')))
    tools = registry(lookup)
    with pytest.raises(TurnError) as caught:
        runner(client, tools, store).run("support", "lookup", cancel=cancelled)
    assert caught.value.code == "cancelled"
    assert caught.value.result.telemetry["status"] == "cancelled"
    assert effects == ([42] if cancel_at == "first_tool_completes" else [])
    assert len(client.requests) == (0 if cancel_at == "before_request" else 1)
    expected = ([] if cancel_at == "before_request" else
                ["proposal", "attempt", "observation"] +
                (["attempt", "observation"] if cancel_at == "first_tool_completes" else []))
    assert [event["type"] for event in events(store)] == expected
    assert len(tools.observations.events()) == (2 if effects else 0)
    assert caught.value.result.messages == ()
    assert caught.value.pending_observation is None
    assert store.messages("support") == []
    if isinstance(cancelled, CancellationToken):
        assert not cancelled.snapshot().stopped  # The runner does not own the token.


def test_token_cancellation_from_text_response_prevents_publication():
    token, store = CancellationToken(), MemoryTurnStore()

    class CancellingClient(Client):
        def create(self, payload):
            raw = super().create(payload)
            token.request("private-cancellation-reason")
            return raw

    raw = response("r1", message("Unpublished"))
    client = CancellingClient(raw)
    with pytest.raises(TurnError) as caught:
        runner(client, store=store).run("support", "Hi", cancel=token)
    assert caught.value.code == caught.value.result.telemetry["status"] == "cancelled"
    assert "private-cancellation-reason" not in "".join(traceback.format_exception(caught.value))
    assert caught.value.result.responses == (raw,)
    assert caught.value.result.messages == ()
    assert len(client.requests) == 1
    assert [event["type"] for event in events(store)] == ["proposal", "attempt", "observation"]
    assert store.messages("support") == []


def test_checkpoint_takes_precedence_and_successful_token_does_not_require_cancellation():
    class Checkpoint(CancellationToken):
        def is_set(self):
            raise AssertionError("checkpoint must take precedence")

    token = Checkpoint()
    client = Client(response("r1", message("Accepted")))
    result = runner(client).run("support", "Hi", cancel=token)
    assert result.messages[-1] == {"role": "assistant", "content": "Accepted"}
    assert len(client.requests) == 1
    assert not token.snapshot().requested


@pytest.mark.parametrize("probe_name", ["checkpoint", "is_set"])
@pytest.mark.parametrize("definition", ["coroutine", "generator", "async_generator"])
def test_deferred_probe_definitions_reject_before_operational_access(probe_name, definition):
    entered, accessed = [], []

    async def coroutine():
        entered.append("coroutine")

    def generator():
        entered.append("generator")
        yield False

    async def async_generator():
        entered.append("async_generator")
        yield False

    class Boundary:
        def __getattr__(self, name):
            return lambda *args: accessed.append(name)

    cancel = type("Probe", (), {})()
    setattr(cancel, probe_name, {"coroutine": coroutine, "generator": generator,
                               "async_generator": async_generator}[definition])
    direct = TurnRunner(Boundary(), Boundary(), Boundary(), clock=lambda: accessed.append("clock"))
    with pytest.raises(TypeError, match="^cancellation probes must be synchronous$"):
        direct.run("support", "Hi", cancel=cancel)
    assert entered == accessed == []


def test_deferred_callable_and_partial_probe_definitions_are_not_entered():
    entered = []

    class Deferred:
        async def __call__(self):
            entered.append("callable")

    async def deferred():
        entered.append("partial")

    for probe in (Deferred(), partial(deferred)):
        cancel = type("Probe", (), {})()
        cancel.checkpoint = probe
        with pytest.raises(TypeError, match="^cancellation probes must be synchronous$"):
            runner(Client(), clock=lambda: pytest.fail("clock accessed")).run("support", "Hi", cancel=cancel)
    assert entered == []


def test_unsupported_cancellation_interfaces_use_payload_free_errors():
    class Unsupported:
        checkpoint = "private-probe-marker"
        is_set = 42

        def __repr__(self):
            return "private-probe-marker"

    for cancel in (Unsupported(), lambda: False):
        with pytest.raises(TypeError, match=r"^cancel must provide checkpoint\(\) or is_set\(\)$") as caught:
            runner(Client(), clock=lambda: pytest.fail("clock accessed")).run("support", "Hi", cancel=cancel)
        assert "private-probe-marker" not in str(caught.value)


@pytest.mark.parametrize("kind", ["coroutine", "generator", "async_generator", "awaitable"])
def test_deferred_probe_results_are_rejected_without_truth_testing_or_running(kind):
    entered = []

    async def coroutine():
        entered.append("coroutine")

    def generator():
        entered.append("generator")
        yield False

    async def async_generator():
        entered.append("async_generator")
        yield False

    class Awaitable:
        def __await__(self):
            entered.append("awaitable")
            yield False

        def __bool__(self):
            pytest.fail("deferred result truth-tested")

    value = {"coroutine": coroutine, "generator": generator,
             "async_generator": async_generator, "awaitable": Awaitable}[kind]()
    cancel = type("Probe", (), {"is_set": lambda self: value})()
    store, client = MemoryTurnStore(), Client()
    with pytest.raises(TurnError) as caught:
        runner(client, store=store, clock=lambda: pytest.fail("clock accessed")).run("support", "Hi", cancel=cancel)
    assert type(caught.value.__cause__) is TypeError
    assert str(caught.value.__cause__) == "cancellation probes must be synchronous"
    assert caught.value.result.telemetry["status"] == "unknown"
    assert events(store) == client.requests == entered == []
    assert store.messages("support") == []
    if kind == "coroutine":
        assert inspect.getcoroutinestate(value) == inspect.CORO_CLOSED


@pytest.mark.parametrize("attempt_name", ["responses.create", "lookup"])
def test_probe_failure_after_attempt_keeps_recovery_fence(attempt_name):
    entered, effects = [], []

    async def deferred():
        entered.append("deferred")

    class Probe:
        broken = False
        returned = None

        def checkpoint(self):
            if self.broken:
                self.returned = deferred()
                return self.returned

    probe = Probe()

    class AttemptStore(MemoryTurnStore):
        def record_attempt(self, turn_id, effect_id, proposed):
            super().record_attempt(turn_id, effect_id, proposed)
            if proposed["name"] == attempt_name:
                probe.broken = True

    store, client = AttemptStore(), Client(response("r1", call()))
    tools = registry(lambda order: effects.append(order))
    with pytest.raises(TurnError) as caught:
        runner(client, tools, store).run("support", "Hi", cancel=probe)
    assert caught.value.code == "boundary_error"
    assert type(caught.value.__cause__) is TypeError
    assert caught.value.pending_observation is None
    assert caught.value.result.messages == ()
    assert len(client.requests) == (0 if attempt_name == "responses.create" else 1)
    assert [event["type"] for event in events(store)] == (
        ["proposal", "attempt"] if attempt_name == "responses.create" else
        ["proposal", "attempt", "observation", "attempt"])
    retained = events(store)
    assert effects == entered == []
    assert tools.observations.events() == []
    assert inspect.getcoroutinestate(probe.returned) == inspect.CORO_CLOSED
    successor = Client()
    with pytest.raises(TurnError) as blocked:
        runner(successor, tools, store).run("support", "Retry")
    assert blocked.value.code == "needs_reconciliation"
    assert successor.requests == []
    assert events(store) == retained
    assert store.messages("support") == []


def test_cancelled_tool_turn_survives_sqlite_reopen_without_replaying_consequence(tmp_path):
    from plaino.store import TurnStore

    token, effects = CancellationToken(), []

    class CancellingStore(TurnStore):
        def record_attempt(self, turn_id, effect_id, proposed):
            result = super().record_attempt(turn_id, effect_id, proposed)
            if proposed.get("call_id") == "second":
                token.request()
            return result

    path = tmp_path / "cancelled.sqlite"
    client = Client(response("r1", message("Partial"), call(), call("second", arguments='{"order":43}')))
    tools = registry(lambda order: effects.append(order) or {"counted": order})
    with CancellingStore(path) as store:
        store.create_session("support")
        store.append_user_message("support", "Earlier canonical message")
        before = store.messages("support")
        with pytest.raises(TurnError) as caught:
            runner(client, tools, store).run("support", "Hi", cancel=token)
        assert caught.value.code == caught.value.result.telemetry["status"] == "cancelled"
        assert caught.value.result.messages == ()
        assert caught.value.pending_observation is None
        retained = events(store)
        assert [event["type"] for event in retained] == [
            "proposal", "attempt", "observation", "attempt", "observation", "attempt"]
        assert retained[4]["data"] == {
            "type": "function_call_output", "call_id": "lookup-42", "output": '{"counted":42}'}
        assert effects == [42]
        assert len(client.requests) == 1
        assert len(tools.observations.events()) == 2
        assert store.messages("support") == before
    with TurnStore(path) as reopened:
        recovery = reopened.recover("support")
        assert recovery[0]["status"] == "needs_reconciliation"
        assert [effect["status"] for effect in recovery[0]["effects"]] == ["observed", "observed", "unknown"]
        assert recovery[0]["response"] is None
        successor = Client(response("successor", call("different-call-id")))
        fresh_tools = registry(lambda order: effects.append(order))
        with pytest.raises(TurnError) as blocked:
            runner(successor, fresh_tools, reopened).run("support", "Retry")
        assert blocked.value.code == "needs_reconciliation"
        assert successor.requests == fresh_tools.observations.events() == []
        assert effects == [42]
        assert events(reopened) == retained
        assert reopened.messages("support") == before


def test_cancellation_probe_interrupt_propagates_unchanged():
    interrupt, store = KeyboardInterrupt(), MemoryTurnStore()

    class Probe:
        def checkpoint(self):
            raise interrupt

    with pytest.raises(KeyboardInterrupt) as caught:
        runner(Client(), store=store).run("support", "Hi", cancel=Probe())
    assert caught.value is interrupt
    assert events(store) == store.messages("support") == []


@pytest.mark.parametrize("status", ["incomplete", "queued", "in_progress", "failed", "cancelled", None])
def test_unfinished_responses_neither_publish_nor_dispatch(status):
    effects, store = [], MemoryTurnStore()
    raw = response("unfinished", message("Partial"), call(), status=status)
    with pytest.raises(TurnError) as caught:
        runner(Client(raw), registry(lambda order: effects.append(order)), store).run("support", "lookup")
    assert caught.value.code == "unfinished_response"
    assert caught.value.result.telemetry["status"] == (
        "provider_error" if status == "failed" else "cancelled" if status == "cancelled" else
        "invalid_response" if status is None else "incomplete")
    assert caught.value.result.telemetry["usage"] == {
        "input_tokens": 17, "output_tokens": 5, "cached_tokens": None}
    assert math.isfinite(caught.value.result.telemetry["total_latency_seconds"])
    assert (0 <= caught.value.result.telemetry["time_to_first_response_seconds"]
            <= caught.value.result.telemetry["total_latency_seconds"])
    assert caught.value.result.responses == (raw,)
    assert events(store)[-1]["data"]["response"] == raw
    assert effects == store.messages("support") == []


@pytest.mark.parametrize("malformed", [
    {"status": "completed", "output": []},
    {"id": "r", "status": "completed", "output": "wrong"},
    {"id": "r", "status": "completed", "output": [None]},
])
def test_invalid_provider_envelope_is_retained_without_publication(malformed):
    store = MemoryTurnStore()
    with pytest.raises(TurnError) as caught:
        runner(Client(malformed), store=store).run("support", "Hi")
    assert caught.value.code == "invalid_response"
    assert caught.value.result.telemetry["status"] == "invalid_response"
    assert events(store)[-1]["data"]["response"] == malformed
    assert store.messages("support") == []


@pytest.mark.parametrize("invalid_fields,missing", [
    pytest.param({"role": "user"}, None, id="role-user"),
    pytest.param({"role": "system"}, None, id="role-system"),
    pytest.param({"role": "tool"}, None, id="role-tool"),
    pytest.param({}, "role", id="role-missing"),
    pytest.param({"status": "in_progress"}, None, id="status-in-progress"),
    pytest.param({"status": "incomplete"}, None, id="status-incomplete"),
    pytest.param({"status": "failed"}, None, id="status-failed"),
    pytest.param({"status": None}, None, id="status-null"),
    pytest.param({}, "content", id="content-missing"),
    pytest.param({"content": None}, None, id="content-null"),
    pytest.param({"content": "private-content"}, None, id="content-string"),
    pytest.param({"content": {}}, None, id="content-object"),
    pytest.param({"content": [None]}, None, id="part-null"),
    pytest.param({"content": ["private-part"]}, None, id="part-string"),
    pytest.param({"content": [[{"type": "output_text", "text": "private-nested"}]]},
                 None, id="part-list"),
    *[pytest.param({"content": [{"type": kind}]}, None, id=f"{kind}-missing")
      for kind in ("output_text", "refusal")],
    *[pytest.param({"content": [{"type": kind, field: value}]}, None,
                  id=f"{kind}-{label}")
      for kind, field in (("output_text", "text"), ("refusal", "refusal"))
      for label, value in (("null", None), ("number", 7), ("bool", False),
                           ("list", []), ("object", {}))],
])
@pytest.mark.parametrize("call_position", ["no-call", "before-call", "after-call"])
def test_invalid_message_rejects_entire_response_before_tools(
        message_store, invalid_fields, missing, call_position):
    bad = message("private-message-payload")
    bad.update(deepcopy(invalid_fields))
    if missing:
        bad.pop(missing)
    items = ([bad] if call_position == "no-call" else
             [bad, call()] if call_position == "before-call" else [call(), bad])
    # A valid message must not hide a later invalid message or become history.
    raw = response("rejected", message("private-valid-message"), *items)
    original = deepcopy(raw)
    effects, store = [], message_store
    tools = registry(lambda order: effects.append(order) or {"order": order})
    client = Client(raw)
    with pytest.raises(TurnError) as caught:
        runner(client, tools, store).run("support", "lookup")

    failure = caught.value
    assert failure.code == failure.result.telemetry["status"] == "invalid_response"
    assert "private-" not in str(failure)
    assert failure.__cause__ is None
    assert failure.pending_observation is None
    assert effects == []
    assert tools.observations.events() == []
    assert attempts(store, "lookup") == []
    assert len(client.requests) == len(attempts(store, "responses.create")) == 1
    assert "previous_response_id" not in client.requests[0]
    assert [event["type"] for event in events(store)] == ["proposal", "attempt", "observation"]
    assert events(store)[-1]["data"] == {"type": "model_response", "response": original}
    assert store.messages("support") == []
    assert failure.result.messages == ()
    assert failure.result.responses == (original,)
    assert failure.result.output == tuple(original["output"])
    assert failure.result.telemetry["tool_calls"] == 0
    assert raw == original
    raw["output"].clear()
    assert failure.result.responses == (original,)
    failure.result.responses[0]["output"].clear()
    failure.result.output[0]["content"][0]["text"] = "forged"
    assert events(store)[-1]["data"] == {"type": "model_response", "response": original}


@pytest.mark.parametrize("status", [None, "completed"], ids=["omitted-status", "completed"])
def test_valid_assistant_parts_preserve_exact_history_and_evidence(message_store, status):
    items = [
        message("Hello \u2603\n"),
        {"type": "message", "role": "assistant", "content": [
            {"type": "refusal", "refusal": "Cannot do that."}]},
        message(""),
        {"type": "message", "role": "assistant", "content": [
            {"type": "refusal", "refusal": ""}]},
        {"type": "message", "role": "assistant", "content": [
            {"type": "output_text", "text": "Before "},
            {"type": "future_content", "text": "private-unknown-text", "name": "lookup"},
            {"type": "refusal", "refusal": "after"}]},
        {"type": "message", "role": "assistant", "content": [
            {"type": "future_content", "text": "private-unknown-only", "name": "lookup"}]},
        {"type": "message", "role": "assistant", "content": []},
        {"type": "future_output", "role": "user", "status": "in_progress",
         "content": "private-unknown-output", "name": "lookup", "arguments": "{}"},
    ]
    if status is not None:
        for item in items:
            if item["type"] == "message":
                item["status"] = status
    raw = response("valid", *items)
    original = deepcopy(raw)
    effects, store = [], message_store
    client = Client(raw)
    result = runner(client, registry(lambda order: effects.append(order)), store).run("support", "Hi")
    expected = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello \u2603\n"},
        {"role": "assistant", "content": "Cannot do that."},
        {"role": "assistant", "content": ""},
        {"role": "assistant", "content": ""},
        {"role": "assistant", "content": "Before after"},
    ]
    assert list(result.messages) == expected
    assert result.responses == (original,)
    assert result.output == tuple(original["output"])
    assert raw == original
    assert effects == attempts(store, "lookup") == []
    assert len(client.requests) == 1
    publication = json.loads(store.messages("support")[0]["content"])
    assert publication["messages"] == expected
    assert publication["responses"] == [original]
    raw["output"].clear()
    assert result.responses == (original,)
    result.responses[0]["output"].clear()
    result.output[0]["content"][0]["text"] = "forged evidence"
    result.messages[-1]["content"] = "forged history"
    assert json.loads(store.messages("support")[0]["content"])["responses"] == [original]
    followup = Client(response("followup", message("Next")))
    runner(followup, store=store).run("support", "Continue")
    assert followup.requests[0]["input"] == [*expected, {"role": "user", "content": "Continue"}]


def test_message_rejection_keeps_observed_effects_from_earlier_rounds(message_store):
    first = response("first", message("Checking"), call())
    bad = {**message("private-invalid-message"), "role": "user"}
    rejected = response("rejected", call("never-dispatch"), bad)
    effects, store = [], message_store
    client = Client(first, rejected)
    with pytest.raises(TurnError) as caught:
        runner(client, registry(lambda order: effects.append(order) or "shipped"), store).run(
            "support", "lookup")
    assert caught.value.code == "invalid_response"
    assert effects == [42]
    assert len(client.requests) == 2
    assert client.requests[1]["previous_response_id"] == "first"
    assert [event["data"]["name"] for event in events(store) if event["type"] == "attempt"] == [
        "responses.create", "lookup", "responses.create"]
    assert [event["data"] for event in events(store) if event["type"] == "observation"] == [
        {"type": "model_response", "response": first},
        {"type": "function_call_output", "call_id": "lookup-42", "output": '"shipped"'},
        {"type": "model_response", "response": rejected},
    ]
    assert [event["type"] for event in events(store)] == [
        "proposal", "attempt", "observation", "attempt", "observation", "attempt", "observation"]
    assert caught.value.result.responses == (first, rejected)
    assert caught.value.result.telemetry["tool_calls"] == 1
    assert caught.value.result.messages == ()
    assert store.messages("support") == []


def test_sqlite_reopen_retains_rejected_message_observation_without_history(tmp_path):
    from plaino.store import TurnStore

    path = tmp_path / "rejected.sqlite"
    raw = response("rejected", call(), {**message("private-rejected-text"), "status": "incomplete"})
    original = deepcopy(raw)
    effects, client = [], Client(raw)
    with TurnStore(path) as store:
        store.create_session("support")
        with pytest.raises(TurnError) as caught:
            runner(client, registry(lambda order: effects.append(order)), store).run(
                "support", "private-rejected-user-input")
        assert caught.value.code == "invalid_response"
    assert effects == []
    assert len(client.requests) == 1
    raw["output"].clear()
    caught.value.result.responses[0]["output"].clear()

    with TurnStore(path) as reopened:
        assert reopened.messages("support") == []
        assert [event["type"] for event in events(reopened)] == ["proposal", "attempt", "observation"]
        assert events(reopened)[-1]["data"] == {"type": "model_response", "response": original}
        recovered, = reopened.recover("support")
        assert recovered["response"] is None
        effect, = recovered["effects"]
        assert effect["tool_call"]["type"] == "model_request"
        assert effect["status"] == "observed"
        assert effect["result"] == {"type": "model_response", "response": original}
        assert attempts(reopened, "lookup") == []

        followup = Client(response("accepted", message("Published answer")))
        runner(followup, store=reopened).run("support", "New question")
        assert followup.requests[0]["input"] == [{"role": "user", "content": "New question"}]

    with TurnStore(path) as reopened:
        followup = Client(response("next", message("Next answer")))
        runner(followup, store=reopened).run("support", "Continue")
        assert followup.requests[0]["input"] == [
            {"role": "user", "content": "New question"},
            {"role": "assistant", "content": "Published answer"},
            {"role": "user", "content": "Continue"},
        ]


@pytest.mark.parametrize("invalid_fields,missing", [
    *[pytest.param({}, field, id=f"missing-{field}")
      for field in ("call_id", "name", "arguments")],
    *[pytest.param({field: value}, None, id=f"{field}-{label}")
      for field in ("call_id", "name")
      for label, value in (("empty", ""), ("blank", " \t\n"), ("null", None),
                           ("number", 7), ("bool", True), ("list", []), ("object", {}))],
    *[pytest.param({"arguments": value}, None, id=f"arguments-{label}")
      for label, value in (("null", None), ("number", 7), ("bool", False),
                           ("list", []), ("object", {"private-argument-marker": 42}))],
    *[pytest.param({"status": value}, None, id=f"status-{value}")
      for value in (None, "", "in_progress", "incomplete", "queued", "failed", "cancelled", 7)],
])
def test_invalid_call_envelope_rejects_entire_batch_before_effects(
        message_store, invalid_fields, missing):
    proposed = call("private-call-id", "private-tool-name", '{"private-argument-marker":42}')
    proposed.update(deepcopy(invalid_fields))
    if missing:
        proposed.pop(missing)
    raw = response("rejected", call("private-before"), proposed,
                   call("private-after", arguments='{"order":43}'))
    original = deepcopy(raw)
    effects, store = [], message_store
    tools = registry(lambda order: effects.append(order) or order)
    client = Client(raw)
    with pytest.raises(TurnError) as caught:
        runner(client, tools, store).run("support", "lookup")
    failure = caught.value
    assert failure.code == "invalid_call"
    assert "private-" not in str(failure)
    assert "lookup" not in str(failure)
    assert failure.__cause__ is failure.pending_observation is None
    assert effects == tools.observations.events() == []
    assert [event["data"] for event in events(store)
            if event["type"] == "attempt" and event["data"]["type"] == "function_call"] == []
    assert len(client.requests) == len(attempts(store, "responses.create")) == 1
    assert "previous_response_id" not in client.requests[0]
    assert [event["type"] for event in events(store)] == ["proposal", "attempt", "observation"]
    assert events(store)[-1]["data"] == {"type": "model_response", "response": original}
    assert store.messages("support") == []
    assert failure.result.messages == ()
    assert failure.result.responses == (original,)
    assert failure.result.output == tuple(original["output"])
    assert failure.result.telemetry["tool_calls"] == 0
    assert raw == original
    # In particular the provider item ID is never substituted for call_id.
    assert proposed["id"] == "provider-item"
    raw["output"].clear()
    assert failure.result.responses == (original,)
    failure.result.responses[0]["output"].clear()
    failure.result.output[0]["arguments"] = "forged arguments"
    assert events(store)[-1]["data"] == {"type": "model_response", "response": original}

    # Preflight must not consume the valid calls' registry or store identities.
    followup = Client(response("accepted", original["output"][0], original["output"][2]),
                      response("done", message("Looked up both orders")))
    result = runner(followup, tools, store).run("support", "Try valid calls deliberately")
    assert effects == [42, 43]
    assert result.telemetry["tool_calls"] == 2
    assert followup.requests[0]["input"] == [
        {"role": "user", "content": "Try valid calls deliberately"}]


@pytest.mark.parametrize("rejection", ["invalid_call", "duplicate_call"])
def test_later_bad_call_batch_keeps_earlier_observed_effects(message_store, rejection):
    first = response("first", call("private-earlier"))
    tail = (call("private-earlier") if rejection == "duplicate_call" else
            {**call("private-invalid"), "status": "in_progress"})
    rejected = response("rejected", call("private-new", arguments='{"order":43}'), tail)
    originals = deepcopy([first, rejected])
    effects, store = [], message_store
    tools = registry(lambda order: effects.append(order) or "shipped")
    client = Client(first, rejected)
    with pytest.raises(TurnError) as caught:
        runner(client, tools, store).run("support", "lookup")
    assert caught.value.code == rejection
    assert "private-" not in str(caught.value)
    assert effects == [42]
    assert len(client.requests) == 2
    assert client.requests[1]["previous_response_id"] == "first"
    assert [event["data"]["name"] for event in events(store) if event["type"] == "attempt"] == [
        "responses.create", "lookup", "responses.create"]
    assert [event["data"] for event in events(store) if event["type"] == "observation"] == [
        {"type": "model_response", "response": originals[0]},
        {"type": "function_call_output", "call_id": "private-earlier", "output": '"shipped"'},
        {"type": "model_response", "response": originals[1]},
    ]
    assert len(tools.observations.events()) == 2  # one attempted/completed dispatch
    assert caught.value.result.responses == tuple(originals)
    assert caught.value.result.telemetry["tool_calls"] == 1
    assert caught.value.result.messages == ()
    assert store.messages("support") == []
    assert [first, rejected] == originals
    later = Client(response("accepted", message("New answer")))
    runner(later, store=store).run("support", "New question")
    assert later.requests[0]["input"] == [{"role": "user", "content": "New question"}]
    assert effects == [42]


@pytest.mark.parametrize("earlier_round", [False, True])
@pytest.mark.parametrize("rejection", ["invalid_call", "duplicate_call"])
def test_sqlite_reopen_retains_preflight_rejection_and_only_published_history(
        tmp_path, earlier_round, rejection):
    from plaino.store import TurnStore

    path = tmp_path / "preflight.sqlite"
    first_call = call("private-first")
    first = response("first", first_call)
    tail = (deepcopy(first_call) if rejection == "duplicate_call" else
            {**call("private-invalid"), "arguments": {"private-argument-marker": 42}})
    rejected = response("rejected", call("private-new", arguments='{"order":43}')
                        if earlier_round else first_call, tail)
    originals = deepcopy([first, rejected] if earlier_round else [rejected])
    effects, client = [], Client(*originals)
    with TurnStore(path) as store:
        store.create_session("support")
        runner(Client(response("history", message("Published answer"))), store=store).run(
            "support", "Published question")
        published = store.messages("support")
        with pytest.raises(TurnError) as caught:
            runner(client, registry(lambda order: effects.append(order) or "shipped"), store).run(
                "support", "private-rejected-question")
        assert caught.value.code == rejection
        turn_id = caught.value.result.turn_id
    assert effects == ([42] if earlier_round else [])
    assert len(client.requests) == len(originals)
    # Detaching caller-visible evidence cannot change durable observations.
    original_observations = deepcopy(originals)
    for raw in originals:
        raw["output"].clear()
    for raw in caught.value.result.responses:
        raw["output"].clear()

    with TurnStore(path) as reopened:
        assert reopened.messages("support") == published
        rejected_events = [event for event in events(reopened) if event["turn_id"] == turn_id]
        assert [event["type"] for event in rejected_events] == (
            ["proposal", "attempt", "observation", "attempt", "observation", "attempt", "observation"]
            if earlier_round else ["proposal", "attempt", "observation"])
        assert [event["data"]["response"] for event in rejected_events
                if event["type"] == "observation" and event["data"].get("type") == "model_response"
                ] == original_observations
        recovered = next(turn for turn in reopened.recover("support") if turn["turn_id"] == turn_id)
        assert recovered["response"] is None
        assert [effect["status"] for effect in recovered["effects"]] == ["observed"] * (3 if earlier_round else 1)
        assert [effect["tool_call"]["type"] for effect in recovered["effects"]] == (
            ["model_request", "function_call", "model_request"] if earlier_round else ["model_request"])
        if earlier_round:
            assert recovered["effects"][1]["tool_call"] == first_call
            assert recovered["effects"][1]["result"] == {
                "type": "function_call_output", "call_id": "private-first", "output": '"shipped"'}
        retained_effects = deepcopy(recovered["effects"])
        retained_events = deepcopy(rejected_events)
        later = Client(response("accepted", message("New answer")))
        runner(later, store=reopened).run("support", "New question")
        assert later.requests[0]["input"] == [
            {"role": "user", "content": "Published question"},
            {"role": "assistant", "content": "Published answer"},
            {"role": "user", "content": "New question"},
        ]

    with TurnStore(path) as reopened:
        assert [event for event in events(reopened) if event["turn_id"] == turn_id] == retained_events
        recovered = next(turn for turn in reopened.recover("support") if turn["turn_id"] == turn_id)
        assert recovered["effects"] == retained_effects
        assert [json.loads(row["content"])["messages"] for row in reopened.messages("support")] == [
            [{"role": "user", "content": "Published question"},
             {"role": "assistant", "content": "Published answer"}],
            [{"role": "user", "content": "New question"},
             {"role": "assistant", "content": "New answer"}],
        ]
    assert effects == ([42] if earlier_round else [])


@pytest.mark.parametrize("arguments", ["", "{private-invalid-json", '{"order":"bad"}'])
def test_batch_preflight_leaves_argument_validation_and_exact_dispatch_order_to_registry(
        message_store, arguments):
    captured, effects = [], []
    observations = ToolObservations()

    class CapturingRegistry(ToolRegistry):
        def dispatch(self, item):
            captured.append(deepcopy(item))
            return super().dispatch(item)

    tools = CapturingRegistry(observe=observations)
    tools.observations = observations
    tools.register("lookup", "Look up order", {
        "type": "object", "properties": {"order": {"type": "integer"}}, "required": ["order"],
    }, lambda order: effects.append(order) or order)
    calls = [call("first", arguments=' { "order" : 42 } '),
             call("invalid-arguments", arguments=arguments),
             {**call("last", arguments='{"order":43}'), "status": "completed",
              "provider_metadata": {"private-marker": [1, 2]}}]
    raw = response("batch", *calls)
    original = deepcopy(raw)
    client = Client(raw, response("done", message("Processed")))
    result = runner(client, tools, message_store).run("support", "lookup")
    assert effects == [42, 43]
    assert captured == calls == original["output"]
    assert [event["data"] for event in attempts(message_store, "lookup")] == calls
    outputs = client.requests[1]["input"]
    assert [item["call_id"] for item in outputs] == ["first", "invalid-arguments", "last"]
    assert [json.loads(item["output"]) for item in (outputs[0], outputs[2])] == [42, 43]
    assert json.loads(outputs[1]["output"])["error"]["code"] == "invalid_arguments"
    assert [event["handler_started"] for event in observations.events()
            if event["phase"] in ("completed", "failed")] == [True, False, True]
    assert result.responses[0] == original == raw
    assert result.telemetry["tool_calls"] == 3


@pytest.mark.parametrize("rejection", ["invalid_call", "duplicate_call"])
def test_tool_round_limit_precedes_call_batch_preflight(message_store, rejection):
    bad = {**call(), "name": ""} if rejection == "invalid_call" else call()
    client, effects = Client(response("limited", call(), bad)), []
    with pytest.raises(TurnError) as caught:
        runner(client, registry(lambda order: effects.append(order)), message_store).run(
            "support", "lookup", max_tool_rounds=0)
    assert caught.value.code == "tool_limit"
    assert effects == attempts(message_store, "lookup") == []
    assert len(client.requests) == 1
    assert message_store.messages("support") == []


@pytest.mark.parametrize("with_message", [False, True])
def test_custom_tool_proposal_without_registry_never_publishes(message_store, with_message):
    raw = response("rejected", custom_call(),
                   *([message("Not a finished answer")] if with_message else []))
    original = deepcopy(raw)
    client = Client(raw)
    with pytest.raises(TurnError) as caught:
        TurnRunner(client, store=message_store).run("support", "Hi")

    failure = caught.value
    assert failure.code == "unsupported_tool"
    assert str(failure) == "custom tool proposals are not supported"
    assert failure.__cause__ is None
    assert failure.pending_observation is None
    assert failure.result.telemetry["status"] == "failed"
    assert failure.result.telemetry["tool_calls"] == 0
    assert failure.result.responses == (original,)
    assert failure.result.output == tuple(original["output"])
    assert failure.result.messages == ()
    assert len(client.requests) == 1
    assert [event["type"] for event in events(message_store)] == ["proposal", "attempt", "observation"]
    assert events(message_store)[-1]["data"] == {"type": "model_response", "response": original}
    assert message_store.messages("support") == []
    assert raw == original


@pytest.mark.parametrize("custom_first", [True, False])
def test_custom_tool_proposal_rejects_entire_batch_before_function_dispatch(message_store, custom_first):
    custom = custom_call("exact input: caf\u00e9 e\u0301 \U0001f680\n")
    text = message("Not a finished answer")
    items = [custom, text, call()] if custom_first else [call(), text, custom]
    raw = response("rejected", *items)
    original = deepcopy(raw)
    effects = []
    tools = registry(lambda order: effects.append(order) or "shipped")
    client = Client(raw)
    with pytest.raises(TurnError) as caught:
        runner(client, tools, message_store).run("support", "lookup")

    assert caught.value.code == "unsupported_tool"
    assert str(caught.value) == "custom tool proposals are not supported"
    assert caught.value.result.responses == (original,)
    assert caught.value.result.messages == ()
    assert caught.value.result.telemetry["tool_calls"] == 0
    assert effects == []
    assert tools.observations.events() == []
    assert len(client.requests) == 1
    assert "previous_response_id" not in client.requests[0]
    retained = events(message_store)
    assert [event["type"] for event in retained] == ["proposal", "attempt", "observation"]
    assert retained[1]["data"]["type"] == "model_request"
    assert retained[2]["effect_id"] == retained[1]["effect_id"]
    assert retained[2]["data"] == {"type": "model_response", "response": original}
    assert message_store.messages("support") == []
    assert raw == original
    raw["output"].clear()
    caught.value.result.responses[0]["output"].clear()
    assert events(message_store)[-1]["data"] == {"type": "model_response", "response": original}


@pytest.mark.parametrize("prepared", [False, True])
def test_custom_tool_rejection_over_http_retains_sqlite_evidence_and_prepared_fence(tmp_path, prepared):
    from plaino.responses import ResponsesClient
    from plaino.store import TurnStore

    path = tmp_path / "custom-proposal.sqlite"
    raw = response("rejected", call(), message("Not a finished answer"),
                   custom_call("exact input: caf\u00e9 e\u0301 \U0001f680\n"))
    original = deepcopy(raw)
    effects = []
    tools = registry(lambda order: effects.append(order) or "shipped")
    context, authority = prepared_drafts()
    kwargs = {"prepared_context": context, "authority": authority} if prepared else {}
    user_input = "Where do drafts go?" if prepared else "lookup"
    initial = expected_drafts() if prepared else {
        "model": "example-model", "input": [{"role": "user", "content": user_input}]}
    initial["tools"] = tools.specifications()
    proposal = {"schema": "plaino.session.proposal/1", "request": initial,
                "context": expected_drafts_basis()} if prepared else initial
    with direct_provider(raw) as (base, requests):
        with TurnStore(path) as store:
            store.create_session("support")
            with pytest.raises(TurnError) as caught:
                runner(ResponsesClient(base, timeout=3), tools, store).run(
                    "support", user_input, model="example-model", **kwargs)
            assert caught.value.code == "unsupported_tool"
            assert caught.value.result.responses == (original,)
            assert caught.value.result.messages == ()
        assert requests == [{**initial, "stream": False}]
    assert effects == []
    assert tools.observations.events() == []
    assert raw == original
    raw["output"].clear()
    caught.value.result.responses[0]["output"].clear()

    with TurnStore(path) as reopened:
        assert reopened.messages("support") == []
        retained = events(reopened)
        assert [event["type"] for event in retained] == ["proposal", "attempt", "observation"]
        assert retained[0]["data"] == proposal
        assert retained[1]["data"]["type"] == "model_request"
        assert retained[1]["data"]["arguments"] == initial
        assert retained[2]["data"] == {"type": "model_response", "response": original}
        recovered, = reopened.recover("support")
        assert recovered["response"] is None
        assert recovered["request"] == proposal
        effect, = recovered["effects"]
        assert effect["tool_call"] == retained[1]["data"]
        assert effect["status"] == "observed"
        assert effect["result"] == {"type": "model_response", "response": original}
        assert events(reopened) == retained  # Inspection does not reconcile or publish.
        if prepared:
            followup = Client(response("never-sent", message("Never published")))
            with pytest.raises(TurnError) as fenced:
                TurnRunner(followup, store=reopened).run("support", "Continue")
            assert fenced.value.code == "needs_reconciliation"
            assert followup.requests == []
            assert events(reopened) == retained


def test_non_function_items_do_not_dispatch_and_no_registry_is_implicit():
    client = Client(response("r1", {"type": "reasoning", "summary": [], "name": "lookup"}, message("Hello")))
    result = runner(client).run("support", "Hi")
    assert result.telemetry["tool_calls"] == 0
    assert result.messages == ({"role": "user", "content": "Hi"},
                               {"role": "assistant", "content": "Hello"})
    with pytest.raises(TurnError) as caught:
        runner(Client(response("r2", call()))).run("support", "lookup")
    assert caught.value.code == "missing_tools"


def test_model_timeout_retains_unknown_attempt_and_does_not_retry():
    client, store = Client(TimeoutError("lost acknowledgement")), MemoryTurnStore()
    with pytest.raises(TurnError) as caught:
        runner(client, store=store).run("support", "Hi")
    assert isinstance(caught.value.__cause__, TimeoutError)
    assert caught.value.result.telemetry["status"] == "unknown"
    assert caught.value.result.telemetry["time_to_first_response_seconds"] is None
    assert caught.value.result.telemetry["total_latency_seconds"] >= 0
    assert len(client.requests) == 1
    assert [event["type"] for event in events(store)] == ["proposal", "attempt"]
    assert store.messages("support") == []


def test_response_identity_and_output_survive_continuation_timeout():
    raw = response("response-before-loss", call())
    client, effects, store = Client(raw, TimeoutError("continuation lost")), [], MemoryTurnStore()
    with pytest.raises(TurnError) as caught:
        runner(client, registry(lambda order: effects.append(order)), store).run("support", "lookup")
    assert effects == [42]
    assert len(client.requests) == 2
    assert caught.value.result.response_ids == ("response-before-loss",)
    assert caught.value.result.output == (call(),)
    assert caught.value.result.responses == (raw,)
    assert caught.value.result.telemetry["status"] == "unknown"
    assert caught.value.result.telemetry["usage"] == {
        "input_tokens": 17, "output_tokens": 5, "cached_tokens": None}
    assert events(store)[2]["data"]["response"] == raw
    assert events(store)[-1]["data"]["arguments"]["previous_response_id"] == "response-before-loss"
    assert store.messages("support") == []


@pytest.mark.parametrize("status,terminal", [("failed", "provider_error"), ("cancelled", "cancelled")])
def test_client_provider_error_preserves_original_failed_response(status, terminal):
    class ProviderFailure(Exception):
        response = {"id": "failed-response", "status": "failed", "output": [],
                    "error": {"code": "provider_failure"}}

    failure, store = ProviderFailure(), MemoryTurnStore()
    failure.response = {**failure.response, "status": status}
    with pytest.raises(TurnError) as caught:
        runner(Client(failure), store=store).run("support", "Hi")
    assert caught.value.__cause__ is failure
    assert caught.value.result.telemetry["status"] == terminal
    assert caught.value.result.telemetry["usage"] == {
        "input_tokens": None, "output_tokens": None, "cached_tokens": None}
    assert caught.value.result.responses == (failure.response,)
    assert events(store)[-1]["data"]["response"] == failure.response
    assert store.messages("support") == []


@pytest.mark.parametrize("status,terminal", [("failed", "provider_error"), ("cancelled", "cancelled")])
def test_response_bearing_request_error_stays_primary_when_clock_regresses(status, terminal):
    from plaino.responses import ResponsesProviderError

    raw = response("failed-response", call(), status=status)
    original = ResponsesProviderError(response=raw)
    client, effects, store = Client(original), [], MemoryTurnStore()
    samples, reads = iter([2**53 + 1, 2**53, 2**53 + 2]), []

    def clock():
        reads.append(next(samples))
        return reads[-1]

    with pytest.raises(TurnError) as caught:
        runner(client, registry(lambda order: effects.append(order)), store, clock=clock).run(
            "support", "Q", model="m")

    failure = caught.value
    assert failure.code == "boundary_error"
    assert failure.__cause__ is original
    assert failure.result.telemetry == {
        "model": "m", "tool_calls": 0, "response_count": 1, "status": terminal,
        "response_ids": ["failed-response"], "time_to_first_response_seconds": None,
        "total_latency_seconds": None, "timing_error": "invalid_clock",
        "usage": {"input_tokens": 17, "output_tokens": 5, "cached_tokens": None},
    }
    assert failure.result.responses == (raw,)
    assert failure.result.response_ids == ("failed-response",)
    assert failure.result.output == (call(),)
    assert failure.result.messages == ()
    assert failure.pending_observation is None
    assert [event["type"] for event in events(store)] == ["proposal", "attempt", "observation"]
    attempt, observation = events(store)[1:]
    assert observation["effect_id"] == attempt["effect_id"]
    assert observation["data"] == {"type": "model_response", "response": raw}
    assert effects == store.messages("support") == []
    assert len(client.requests) == 1
    assert reads == [2**53 + 1, 2**53]  # A rejected clock is not sampled again.


@pytest.mark.parametrize("regressing_clock", [False, True], ids=["valid-clock", "regressing-clock"])
@pytest.mark.parametrize("status", ["failed", "cancelled"])
def test_provider_error_observation_write_failure_retains_unknown_and_recovery(tmp_path, status, regressing_clock):
    from plaino.responses import ResponsesProviderError
    from plaino.store import TurnStore

    write_failure = OSError("cannot retain provider observation")

    class BrokenObservationStore(TurnStore):
        def record_observation(self, turn_id, effect_id, result):
            raise write_failure

    raw = response("unwritten-response", call(), status=status)
    provider_failure = ResponsesProviderError(response=raw)
    client, effects = Client(provider_failure), []
    times = [2**53 + 1, 2**53] if regressing_clock else [10, 12, 15]
    path = tmp_path / "chat.sqlite"
    with BrokenObservationStore(path) as store:
        store.create_session("support")
        with pytest.raises(TurnError) as caught:
            runner(client, registry(lambda order: effects.append(order)), store,
                   clock=iter(times).__next__).run("support", "lookup")

    failure = caught.value
    assert failure.code == "boundary_error"
    assert failure.__cause__ is write_failure
    assert write_failure.__context__ is provider_failure
    assert failure.result.telemetry["status"] == "unknown"
    assert failure.result.telemetry["time_to_first_response_seconds"] == (None if regressing_clock else 2)
    assert failure.result.telemetry["total_latency_seconds"] == (None if regressing_clock else 5)
    assert failure.result.telemetry["timing_error"] == ("invalid_clock" if regressing_clock else None)
    assert failure.result.telemetry["response_count"] == 1
    assert failure.result.telemetry["tool_calls"] == 0
    assert failure.result.responses == (raw,)
    assert failure.result.messages == ()
    assert failure.pending_observation["result"] == {
        "type": "model_response", "response": raw}
    assert len(client.requests) == 1
    assert effects == []

    with TurnStore(path) as reopened:
        assert [event["type"] for event in events(reopened)] == ["proposal", "attempt"]
        recovered, = reopened.recover("support")
        assert recovered["status"] == "needs_reconciliation"
        effect, = recovered["effects"]
        assert effect["status"] == "unknown"
        assert effect["result"] is None
        assert effect["effect_id"] == failure.pending_observation["effect_id"]
        retry = Client(response("retry", message("Hello")))
        with pytest.raises(TurnError) as retried:
            runner(retry, store=reopened).run("support", "lookup")
        assert retried.value.result.telemetry["status"] == "needs_reconciliation"
        assert retry.requests == reopened.messages("support") == []


@pytest.mark.parametrize("boundary", ["attempt", "observation"])
def test_tool_store_failure_preserves_effect_boundary_without_continuation(boundary):
    class BrokenToolStore(MemoryTurnStore):
        def record_attempt(self, turn_id, effect_id, proposed):
            if boundary == "attempt" and proposed["name"] == "lookup":
                raise OSError("cannot retain attempt")
            return super().record_attempt(turn_id, effect_id, proposed)

        def record_observation(self, turn_id, effect_id, observed):
            if boundary == "observation" and observed.get("type") == "function_call_output":
                raise OSError("cannot retain tool result")
            return super().record_observation(turn_id, effect_id, observed)

    effects, store, client = [], BrokenToolStore(), Client(response("r1", call()))
    with pytest.raises(TurnError) as caught:
        runner(client, registry(lambda order: effects.append(order) or "shipped"), store).run("support", "lookup")
    assert effects == ([42] if boundary == "observation" else [])
    assert len(client.requests) == 1
    assert store.messages("support") == []
    if boundary == "observation":
        assert events(store)[-1]["type"] == "attempt"
        assert caught.value.pending_observation["result"] == {
            "type": "function_call_output", "call_id": "lookup-42", "output": '"shipped"',
        }


@pytest.mark.parametrize("boundary", ["begin_turn", "record_attempt", "record_observation", "publish_turn"])
def test_failed_store_boundary_stops_later_work_and_retains_unwritten_receipt(boundary):
    class BrokenStore(MemoryTurnStore):
        pass

    def fail(*args):
        raise OSError("injected store write failure")

    store, client = BrokenStore(), Client(response("r1", message("Hello")))
    setattr(store, boundary, fail)
    with pytest.raises(TurnError) as caught:
        runner(client, store=store).run("support", "Hi")
    assert isinstance(caught.value.__cause__, OSError)
    assert len(client.requests) == (1 if boundary in ("record_observation", "publish_turn") else 0)
    assert store.messages("support") == []
    if boundary == "record_observation":
        assert caught.value.pending_observation["result"]["response"]["id"] == "r1"
    if boundary == "publish_turn":
        assert caught.value.result.telemetry["status"] == "unknown"
        assert caught.value.pending_observation["publication"]["messages"][-1]["content"] == "Hello"


def test_attempt_and_observation_are_detached_json_snapshots():
    store = MemoryTurnStore()
    store.begin_turn("support", "turn", {"input": "lookup"})
    arguments = {"order": 42}
    proposed = {"call_id": "call", "name": "lookup", "arguments": arguments}
    store.record_attempt("turn", "effect", proposed)
    arguments.pop("order")
    observed = {"nested": {"status": "shipped"}}
    store.record_observation("turn", "effect", observed)
    observed["nested"].clear()
    assert events(store)[1]["data"]["arguments"] == {"order": 42}
    assert events(store)[2]["data"] == {"nested": {"status": "shipped"}}
    with pytest.raises(ValueError):
        store.record_attempt("turn", "effect-again", proposed)


@pytest.mark.parametrize("limit", [0, 1])
def test_tool_round_limit_stops_new_calls_after_observed_effect(limit):
    client, store, effects = Client(response("r1", call()), response("r2", call("again"))), MemoryTurnStore(), []
    with pytest.raises(TurnError) as caught:
        runner(client, registry(lambda order: effects.append(order)), store).run("support", "lookup", max_tool_rounds=limit)
    assert caught.value.code == "tool_limit"
    assert effects == ([42] if limit else [])
    assert len(client.requests) == limit + 1
    assert store.messages("support") == []


def test_interrupt_after_effect_is_not_replayed_or_published():
    effects, store = [], MemoryTurnStore()

    def interrupted(order):
        effects.append(order)
        raise KeyboardInterrupt()

    client = Client(response("r1", call()))
    with pytest.raises(KeyboardInterrupt):
        runner(client, registry(interrupted), store).run("support", "lookup")
    assert effects == [42]
    assert events(store)[-1]["type"] == "attempt"
    assert events(store)[-1]["data"]["name"] == "lookup"
    assert store.messages("support") == []


def test_mismatched_dispatch_correlation_is_observed_but_never_continued():
    class BadRegistry:
        observations = ToolObservations()

        def specifications(self):
            return registry().specifications()

        def dispatch(self, proposed):
            return {"type": "function_call_output", "call_id": "another-call", "output": "true"}

    store, client = MemoryTurnStore(), Client(response("r1", call()))
    with pytest.raises(TurnError) as caught:
        runner(client, BadRegistry(), store).run("support", "lookup")
    assert caught.value.code == "invalid_tool_output"
    assert caught.value.pending_observation["result"]["call_id"] == "another-call"
    assert events(store)[-1]["type"] == "attempt"
    assert len(client.requests) == 1


@pytest.mark.parametrize("changed", [
    {"name": "another_lookup"},
    {"arguments": '{"order":43}'},
    {"arguments": '{"order": 42}'},
], ids=["different-name", "different-arguments", "same-json-different-spelling"])
def test_terminal_call_mismatch_stays_unknown_across_sqlite_reopen(tmp_path, changed):
    from plaino.store import TurnStore

    path, effects, observations = tmp_path / "dispatch.sqlite", [], ToolObservations()

    def observe(event):
        if event["phase"] == "completed":
            event["call"].update(changed)
        observations(event)

    def lookup(order):
        effects.append(order)
        return {"status": "shipped"}

    tools = ToolRegistry(observe=observe)
    tools.register("lookup", "Look up an order", {"type": "object"}, lookup)
    proposed = call("lookup-1", arguments='{"order":42}')
    original = response("r1", proposed, message("Unpublished provider text"))
    client = Client(original, response("r2", message("Would continue on call ID alone")))
    with TurnStore(path) as store:
        store.create_session("support")
        with pytest.raises(TurnError) as caught:
            TurnRunner(client, tools, store, tool_observations=observations).run(
                "support", "Where is order 42?")
        assert caught.value.code == "needs_reconciliation"
        assert caught.value.result.telemetry["status"] == "needs_reconciliation"
        assert caught.value.result.responses == (original,)
        assert caught.value.result.messages == ()
        assert len(client.requests) == 1
        assert effects == [42]
        assert store.messages("support") == []
        terminal = observations.events()[-1]
        pending = caught.value.pending_observation
        assert pending == {"effect_id": attempts(store, "lookup")[0]["effect_id"],
                           "result": terminal["result"], "dispatch": terminal,
                           "needs_reconciliation": True}
        retained = events(store)

    with TurnStore(path) as reopened:
        assert events(reopened) == retained
        recovered = reopened.recover("support")[0]
        assert recovered["status"] == "needs_reconciliation"
        assert recovered["response"] is None
        model, attempted, evidence = recovered["effects"]
        assert model["result"] == {"type": "model_response", "response": original}
        assert attempted["tool_call"] == proposed
        assert attempted["status"] == "unknown" and attempted["result"] is None
        assert attempted["effect_id"] == pending["effect_id"]
        assert evidence["tool_call"]["type"] == "dispatch_observation"
        assert evidence["tool_call"]["arguments"] == {
            "effect_id": attempted["effect_id"], "observation": terminal}
        assert evidence["status"] == "observed" and evidence["result"] == terminal
        assert reopened.messages("support") == []

        successor = Client(response("r3", call("lookup-2")), response("r4", message("Shipped")))
        fresh_tools = registry(lookup)
        with pytest.raises(TurnError) as retried:
            runner(successor, fresh_tools, reopened).run("support", "Try a new call ID")
        assert retried.value.code == "needs_reconciliation"
        assert successor.requests == []
        assert effects == [42]
        assert events(reopened) == retained
        assert reopened.messages("support") == []

        reopened.record_observation(recovered["turn_id"], attempted["effect_id"],
                                    {"reconciled": True, "order": 42, "status": "shipped"})
        result = runner(successor, fresh_tools, reopened).run("support", "Deliberately look up again")
        assert result.telemetry["status"] == "completed"
        assert len(successor.requests) == 2
        assert effects == [42, 42]


def test_matching_executable_fields_allow_metadata_changes_and_host_denial():
    observations, effects, dispatched = ToolObservations(), [], []

    class HostRegistry:
        def specifications(self):
            return registry().specifications()

        def dispatch(self, proposed):
            dispatched.append(deepcopy(proposed))
            denied = proposed["call_id"] == "denied"
            if denied:
                output = '{"error":{"code":"host_denied"}}'
            else:
                effects.append(json.loads(proposed["arguments"])["order"])
                output = '{"status":"shipped"}'
            result = {"type": "function_call_output", "call_id": proposed["call_id"], "output": output}
            observed_call = {key: proposed[key] for key in ("call_id", "name", "arguments")}
            observed_call.update(id="host-item", status="host-metadata", metadata={"host": True})
            observations({"phase": "failed" if denied else "completed", "call": observed_call,
                          "result": result, "handler_started": not denied})
            return result

    proposed = [call("lookup-1"), call("denied", arguments='{"order":43}')]
    client = Client(response("r1", *proposed), response("r2", message("Order 42 shipped; order 43 denied.")))
    store = MemoryTurnStore()
    result = TurnRunner(client, HostRegistry(), store, tool_observations=observations).run(
        "support", "Look up both orders")
    assert dispatched == proposed
    assert effects == [42]
    assert len(client.requests) == 2
    assert client.requests[1]["input"] == [
        {"type": "function_call_output", "call_id": "lookup-1", "output": '{"status":"shipped"}'},
        {"type": "function_call_output", "call_id": "denied", "output": '{"error":{"code":"host_denied"}}'},
    ]
    assert result.telemetry["status"] == "completed"
    assert events(store)[-1]["type"] == "published"
    assert len(store.messages("support")) == 1


def test_real_prerequisite_http_registry_and_sqlite_roundtrip(tmp_path):
    ResponsesClient = pytest.importorskip("plaino.responses", reason="prerequisite not in this checkout").ResponsesClient
    Store = pytest.importorskip("plaino.store", reason="prerequisite not in this checkout").TurnStore
    requests, effects = [], []

    class Provider(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(request)
            raw = response("r1", call()) if len(requests) == 1 else response("r2", message("Order 42 shipped."))
            data = json.dumps(raw).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    path = tmp_path / "chat.sqlite"
    try:
        with Store(path) as store:
            store.create_session("support")
            client = ResponsesClient(f"http://127.0.0.1:{server.server_port}/v1", timeout=5)
            result = runner(client, registry(lambda order: effects.append(order) or {"status": "shipped"}), store).run("support", "Where is order 42?")
        with Store(path) as reopened:
            assert reopened.recover("support")[0]["status"] == "published"
            publication = json.loads(reopened.messages("support")[0]["content"])
            assert publication["responses"][0]["id"] == "r1"
            assert publication["telemetry"]["usage"] == {
                "input_tokens": 34, "output_tokens": 10, "cached_tokens": None}
            assert (0 <= publication["telemetry"]["time_to_first_response_seconds"]
                    <= publication["telemetry"]["total_latency_seconds"])
            followup = Client(response("r3", message("Tomorrow")))
            runner(followup, store=reopened).run("support", "When will it arrive?")
            assert followup.requests[0]["input"] == [
                {"role": "user", "content": "Where is order 42?"},
                {"role": "assistant", "content": "Order 42 shipped."},
                {"role": "user", "content": "When will it arrive?"},
            ]
        assert effects == [42]
        assert requests[0]["tools"][0]["name"] == "lookup"
        assert requests[1]["input"] == [{"type": "function_call_output", "call_id": "lookup-42", "output": '{"status":"shipped"}'}]
        assert requests[0]["stream"] is requests[1]["stream"] is False
        assert result.response_ids == ("r1", "r2")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_real_prerequisite_reopen_preserves_model_evidence_after_continuation_loss(tmp_path):
    Store = pytest.importorskip("plaino.store", reason="prerequisite not in this checkout").TurnStore
    path, effects = tmp_path / "chat.sqlite", []
    with Store(path) as store:
        store.create_session("support")
        with pytest.raises(TurnError):
            runner(Client(response("r1", call()), TimeoutError()), registry(lambda order: effects.append(order)), store).run("support", "lookup")
    with Store(path) as reopened:
        recovered = reopened.recover("support")[0]
        assert recovered["status"] == "needs_reconciliation"
        assert recovered["effects"][0]["result"]["response"]["id"] == "r1"
        assert recovered["effects"][0]["result"]["response"]["output"] == [call()]
        assert recovered["effects"][-1]["status"] == "unknown"
        assert reopened.messages("support") == []
    assert effects == [42]


@pytest.mark.parametrize("failure", ["handler_error", "invalid_result"])
def test_real_prerequisite_sqlite_reopen_fences_ambiguous_dispatch_with_changed_id(tmp_path, failure):
    Store = pytest.importorskip("plaino.store", reason="prerequisite not in this checkout").TurnStore
    path, effects = tmp_path / "charge.sqlite", []

    def charge(order):
        effects.append(order)
        if failure == "handler_error":
            raise TimeoutError()
        return object()

    with Store(path) as store:
        store.create_session("support")
        with pytest.raises(TurnError) as caught:
            runner(Client(response("r1", call("charge-1"))), registry(charge), store).run("support", "Charge once")
        assert caught.value.code == "needs_reconciliation"
    with Store(path) as reopened:
        recovered = reopened.recover("support")[0]
        assert recovered["status"] == "needs_reconciliation"
        assert recovered["response"] is None
        assert recovered["effects"][1]["call_id"] == "charge-1"
        assert recovered["effects"][1]["status"] == "unknown"
        assert recovered["effects"][-1]["result"]["phase"] == "failed"
        assert recovered["effects"][-1]["result"]["handler_started"] is True
        client = Client(response("r2", call("charge-2")))
        with pytest.raises(TurnError) as retried:
            runner(client, registry(charge), reopened).run("support", "retry")
        assert retried.value.code == "needs_reconciliation"
        assert client.requests == []
        assert reopened.messages("support") == []
    assert effects == [42]


def test_real_prerequisite_process_crash_preserves_attempt_and_prevents_replay(tmp_path):
    Store = pytest.importorskip("plaino.store", reason="prerequisite not in this checkout").TurnStore
    path, consequence = tmp_path / "chat.sqlite", tmp_path / "effects.txt"
    code = '''
import os, sys
from pathlib import Path
from plaino.session import ToolObservations, TurnRunner
from plaino.store import TurnStore
from plaino.tools import ToolRegistry
class Client:
    def create(self, payload):
        return {"id":"before-crash","status":"completed","output":[
            {"type":"function_call","call_id":"stable-charge","name":"charge","arguments":"{}"}]}
def charge():
    with Path(sys.argv[2]).open("a") as file:
        file.write("charged\\n")
        file.flush()
        os.fsync(file.fileno())
    os._exit(23)
observations = ToolObservations()
tools = ToolRegistry(observe=observations)
tools.register("charge", "Charge once", {"type":"object"}, charge)
with TurnStore(sys.argv[1]) as store:
    store.create_session("support")
    TurnRunner(Client(), tools, store, tool_observations=observations).run("support", "charge")
'''
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    process = subprocess.run([sys.executable, "-c", code, str(path), str(consequence)],
                             capture_output=True, timeout=15, env=environment)
    assert process.returncode == 23, process.stderr.decode(errors="replace")
    assert consequence.read_text() == "charged\n"
    with Store(path) as reopened:
        recovered = reopened.recover("support")[0]
        assert recovered["status"] == "needs_reconciliation"
        assert recovered["effects"][-1]["tool_call"]["call_id"] == "stable-charge"
        assert recovered["effects"][-1]["status"] == "unknown"
        assert recovered["effects"][0]["result"]["response"]["id"] == "before-crash"
        assert reopened.messages("support") == []
        effects = []
        tools = ToolRegistry()
        tools.register("charge", "Charge once", {"type": "object"}, lambda: effects.append("charged"))
        with pytest.raises(TurnError):
            runner(Client(response("new-response", call("stable-charge", "charge", "{}"))), tools, reopened).run("support", "retry")
        assert effects == []
    assert consequence.read_text() == "charged\n"


@pytest.mark.parametrize("as_key", [False, True])
def test_observer_rejects_every_surrogate_without_appending(as_key, caplog, capsys):
    observations = ToolObservations()
    original = {"phase": "completed", "extension": [""]}
    observations(original)
    for codepoint in range(0xD800, 0xE000):
        rejected = extension("private-scalar-" + chr(codepoint), as_key)
        before = deepcopy(rejected)
        with pytest.raises(ValueError) as caught:
            observations(rejected)
        assert str(caught.value) == "strings must contain only Unicode scalar values"
        assert_private_diagnostics(caught.value, caplog, capsys)
        assert observations.events() == [original]
        assert rejected == before
    observations({"phase": "completed", "extension": ["\U0001f680"]})
    assert observations.events() == [original, {"phase": "completed", "extension": ["\U0001f680"]}]


@pytest.mark.parametrize("boundary", ["begin_turn", "record_attempt", "record_observation", "publish_turn"])
@pytest.mark.parametrize("as_key", [False, True])
def test_memory_snapshot_rejection_preserves_state_and_identities(
        boundary, as_key, unusable_text, caplog, capsys):
    store = MemoryTurnStore()
    if boundary != "begin_turn":
        store.begin_turn("support", "turn", {"input": []})
    if boundary in ("record_observation", "publish_turn"):
        store.record_attempt("turn", "effect", call())
    if boundary == "publish_turn":
        store.record_observation("turn", "effect", {"settled": True})
    arguments = {"begin_turn": ("support", "turn"),
                 "record_attempt": ("turn", "effect"),
                 "record_observation": ("turn", "effect"),
                 "publish_turn": ("turn",)}[boundary]
    valid = call() if boundary == "record_attempt" else {"accepted": True}
    rejected = {**valid, **extension(unusable_text, as_key)}
    original = deepcopy(rejected)
    before_events, before_messages = events(store), store.messages("support")
    with pytest.raises(ValueError) as caught:
        getattr(store, boundary)(*arguments, rejected)
    assert str(caught.value) == "strings must contain only Unicode scalar values"
    assert_private_diagnostics(caught.value, caplog, capsys)
    assert events(store) == before_events
    assert store.messages("support") == before_messages
    assert rejected == original
    # The exact turn/effect/call identities remain available after rejection.
    getattr(store, boundary)(*arguments, valid)
    assert len(events(store)) == len(before_events) + 1
    assert events(store)[-1]["data"] == valid


@pytest.mark.parametrize("boundary,position", [
    ("begin_turn", 0), ("begin_turn", 1), ("record_attempt", 0),
    ("record_attempt", 1), ("record_observation", 0),
    ("record_observation", 1), ("publish_turn", 0),
])
def test_memory_identity_rejection_precedes_mutation(
        boundary, position, unusable_text, caplog, capsys):
    store = MemoryTurnStore()
    if boundary != "begin_turn":
        store.begin_turn("support", "turn", {})
    if boundary in ("record_observation", "publish_turn"):
        store.record_attempt("turn", "effect", call())
    if boundary == "publish_turn":
        store.record_observation("turn", "effect", {})
    valid = {"begin_turn": ["support", "turn", {}],
             "record_attempt": ["turn", "effect", call()],
             "record_observation": ["turn", "effect", {}],
             "publish_turn": ["turn", {}]}[boundary]
    rejected = deepcopy(valid)
    rejected[position] = unusable_text
    before = events(store), store.messages("support")
    with pytest.raises(ValueError) as caught:
        getattr(store, boundary)(*rejected)
    assert str(caught.value) == "strings must contain only Unicode scalar values"
    assert_private_diagnostics(caught.value, caplog, capsys)
    assert (events(store), store.messages("support")) == before
    assert store.events(unusable_text) == store.messages(unusable_text) == []
    getattr(store, boundary)(*valid)
    assert len(events(store)) == len(before[0]) + 1


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf"),
                                     ("tuple",), {1: "nonstring key"}, {"set"}, object()])
def test_session_snapshots_keep_strict_json_admission(invalid):
    store, observations = MemoryTurnStore(), ToolObservations()
    with pytest.raises(ValueError):
        store.begin_turn("support", "turn", {"extension": [invalid]})
    with pytest.raises(ValueError):
        observations({"extension": [invalid]})
    assert events(store) == store.messages("support") == observations.events() == []
    store.begin_turn("support", "turn", {"extension": [None, False, 0, 1.25, ""]})


@pytest.mark.parametrize("field", ["session_id", "user_input", "model"])
def test_request_text_rejected_before_any_injected_boundary(field, unusable_text, caplog, capsys):
    touched = []

    class RecordingStore(MemoryTurnStore):
        def events(self, session_id):
            touched.append("events")
            return super().events(session_id)

        def messages(self, session_id):
            touched.append("messages")
            return super().messages(session_id)

    store, client = RecordingStore(), Client(response("accepted", message("Hello")))
    tools = registry(lambda order: touched.append("handler"))
    tools.specifications = lambda: touched.append("specifications") or []
    arguments = {"session_id": "support", "user_input": "Hi", "model": "example"}
    arguments[field] = unusable_text
    with pytest.raises(ValueError) as caught:
        runner(client, tools, store).run(**arguments)
    assert str(caught.value) == "strings must contain only Unicode scalar values"
    assert_private_diagnostics(caught.value, caplog, capsys)
    assert touched == client.requests == []
    assert MemoryTurnStore.events(store, "support") == []
    assert MemoryTurnStore.messages(store, "support") == []
    arguments[field] = {"session_id": "support", "user_input": "Hi", "model": "example"}[field]
    runner(client, tools, store).run(**arguments)
    assert len(client.requests) == 1


@pytest.mark.parametrize("as_key", [False, True])
def test_supplied_tool_definitions_rejected_before_proposal_or_dispatch(
        as_key, unusable_text, caplog, capsys):
    effects, store = [], MemoryTurnStore()
    tools = registry(lambda order: effects.append(order))
    definitions = [{"type": "function", "name": "lookup", **extension(unusable_text, as_key)}]
    original = deepcopy(definitions)
    tools.specifications = lambda: definitions
    client = Client(response("accepted", message("Hello")))
    with pytest.raises(TurnError) as caught:
        runner(client, tools, store).run("support", "Hi")
    assert isinstance(caught.value.__cause__, ValueError)
    assert_private_diagnostics(caught.value, caplog, capsys)
    assert client.requests == effects == events(store) == store.messages("support") == []
    assert definitions == original


@pytest.mark.parametrize("as_key", [False, True])
@pytest.mark.parametrize("earlier_round", [False, True])
def test_unusable_response_leaves_unknown_attempt_and_retains_earlier_effects(
        message_store, as_key, earlier_round, unusable_text, caplog, capsys):
    first = response("first", call())
    rejected = response("rejected", call("never-dispatch"), message("Hello"))
    rejected.update(extension(unusable_text, as_key))
    original = deepcopy(rejected)
    client = Client(*([first] if earlier_round else []), rejected)
    effects, store = [], message_store
    tools = registry(lambda order: effects.append(order) or "shipped")
    with pytest.raises(TurnError) as caught:
        runner(client, tools, store).run("support", "lookup")
    assert isinstance(caught.value.__cause__, ValueError)
    assert_private_diagnostics(caught.value, caplog, capsys)
    assert caught.value.result.responses == ((first,) if earlier_round else ())
    assert caught.value.result.telemetry["status"] == "unknown"
    assert caught.value.result.messages == ()
    assert caught.value.pending_observation is None
    assert effects == ([42] if earlier_round else [])
    assert len(client.requests) == 1 + int(earlier_round)
    assert [event["type"] for event in events(store)] == (
        ["proposal", "attempt", "observation", "attempt", "observation", "attempt"]
        if earlier_round else ["proposal", "attempt"])
    assert [event["data"] for event in events(store) if event["type"] == "observation"] == (
        [{"type": "model_response", "response": first},
         {"type": "function_call_output", "call_id": "lookup-42", "output": '"shipped"'}]
        if earlier_round else [])
    assert rejected == original
    assert store.messages("support") == []
    before = events(store)
    retry = Client(response("retry", message("Hello")))
    with pytest.raises(TurnError) as retried:
        runner(retry, tools, store).run("support", "Try again deliberately")
    assert retried.value.code == "needs_reconciliation"
    assert retry.requests == []
    assert events(store) == before


def test_unusable_response_on_client_exception_suppresses_private_chain(caplog, capsys):
    error = RuntimeError("private-scalar-provider-diagnostic")
    error.response = response("bad", call(), message("private-scalar-\ud83d\ude80"))
    client, store = Client(error), MemoryTurnStore()
    with pytest.raises(TurnError) as caught:
        runner(client, registry(), store).run("support", "Hi")
    assert_private_diagnostics(caught.value, caplog, capsys)
    assert [event["type"] for event in events(store)] == ["proposal", "attempt"]
    assert store.messages("support") == []


@pytest.mark.parametrize("field", ["session_id", "user_input", "model", "definitions"])
def test_sqlite_reopen_after_request_rejection_has_no_turn_rows(
        tmp_path, field, unusable_text, caplog, capsys):
    from plaino.store import TurnStore

    path = tmp_path / "request-admission.sqlite"
    effects, client = [], Client(response("accepted", message("Hello")))
    tools = registry(lambda order: effects.append(order))
    arguments = {"session_id": "support", "user_input": "Hi", "model": "example"}
    if field == "definitions":
        definitions = [{"type": "function", **extension(unusable_text, True)}]
        tools.specifications = lambda: definitions
    else:
        arguments[field] = unusable_text
    with TurnStore(path) as store:
        store.create_session("support")
        with pytest.raises(TurnError if field == "definitions" else ValueError) as caught:
            runner(client, tools, store).run(**arguments)
    assert_private_diagnostics(caught.value, caplog, capsys)
    assert client.requests == effects == []
    # Inspect the database independently of session/store-derived views.
    with closing(sqlite3.connect(path)) as database, database:
        assert database.execute("SELECT session_id FROM sessions").fetchall() == [("support",)]
        assert database.execute("SELECT * FROM turns").fetchall() == []
        assert database.execute("SELECT * FROM effects").fetchall() == []
        assert database.execute("SELECT * FROM events").fetchall() == []
        assert database.execute("SELECT * FROM messages").fetchall() == []
    with TurnStore(path) as reopened:
        assert reopened.recover("support") == []
        runner(client, store=reopened).run("support", "Hi")
        assert len(client.requests) == 1


@pytest.mark.parametrize("as_key", [False, True])
def test_sqlite_reopen_after_unusable_response_retains_only_unknown_model_attempt(
        tmp_path, as_key, unusable_text, caplog, capsys):
    from plaino.store import TurnStore

    path = tmp_path / "response-admission.sqlite"
    rejected = response("rejected", call(), message("Hello"))
    rejected.update(extension(unusable_text, as_key))
    original = deepcopy(rejected)
    effects, client = [], Client(rejected)
    with TurnStore(path) as store:
        store.create_session("support")
        with pytest.raises(TurnError) as caught:
            runner(client, registry(lambda order: effects.append(order)), store).run("support", "Hi")
    assert_private_diagnostics(caught.value, caplog, capsys)
    assert rejected == original
    assert len(client.requests) == 1
    assert effects == []
    turn_id = caught.value.result.turn_id
    with closing(sqlite3.connect(path)) as database, database:
        turn, = database.execute("SELECT turn_id, request_json, response_json FROM turns").fetchall()
        assert turn[0] == turn_id
        assert turn[2] is None
        assert json.loads(turn[1]) == client.requests[0]
        effect, = database.execute("SELECT turn_id, tool_call_json, result_json FROM effects").fetchall()
        assert effect[0] == turn_id
        assert effect[2] is None
        assert json.loads(effect[1]) == {
            "type": "model_request", "call_id": f"{turn_id}:model:0",
            "name": "responses.create", "arguments": client.requests[0]}
        rows = database.execute("SELECT kind, payload_json FROM events ORDER BY event_id").fetchall()
        assert [row[0] for row in rows] == ["proposal", "attempt"]
        assert [json.loads(row[1]) for row in rows] == [client.requests[0], json.loads(effect[1])]
        assert database.execute("SELECT * FROM messages").fetchall() == []
    with TurnStore(path) as reopened:
        recovered, = reopened.recover("support")
        assert recovered["status"] == "needs_reconciliation"
        assert recovered["response"] is None
        effect, = recovered["effects"]
        assert effect["status"] == "unknown"
        assert effect["result"] is None
        retry = Client(response("retry", message("Hello")))
        with pytest.raises(TurnError) as retried:
            runner(retry, store=reopened).run("support", "Try again")
        assert retried.value.code == "needs_reconciliation"
        assert retry.requests == reopened.messages("support") == []
        # Only explicit caller-owned reconciliation can reopen admission.
        reopened.record_observation(turn_id, effect["effect_id"], {"reconciled": True})
        runner(retry, store=reopened).run("support", "New deliberate turn")
        assert retry.requests[0]["input"] == [{"role": "user", "content": "New deliberate turn"}]


def test_default_session_rejects_response_surrogate_pair_before_detachment():
    direct = TurnRunner(Client(response("bad", message("\ud83d\ude80"))))
    with pytest.raises(TurnError) as caught:
        direct.run("support", "Hi")
    assert caught.value.result.responses == ()
    assert [event["type"] for event in events(direct.store)] == ["proposal", "attempt"]
    assert direct.store.messages("support") == []


def test_memory_scalar_identities_and_observer_extensions_are_retained_exactly():
    store, observations = MemoryTurnStore(), ToolObservations()
    session_id, turn_id, effect_id = ("session-\U0001f680e\u0301\\uD800", "turn-\U0001f680e\u0301\\uD800",
                                      "effect-\U0001f680e\u0301\\uD800")
    observation = {"phase": "completed", "extension": {"\U0001f680e\u0301\\uD800": [""]}}
    observations(observation)
    assert observations.events() == [
        {"phase": "completed", "extension": {"\U0001f680e\u0301\\uD800": [""]}}]
    store.begin_turn(session_id, turn_id, {"input": ""})
    store.record_attempt(turn_id, effect_id, call())
    store.record_observation(turn_id, effect_id, observation)
    store.publish_turn(turn_id, {"output": ""})
    retained = store.events(session_id)
    assert [event["type"] for event in retained] == ["proposal", "attempt", "observation", "published"]
    assert all(event["session_id"] == session_id and event["turn_id"] == turn_id for event in retained)
    assert [event["effect_id"] for event in retained] == [None, effect_id, effect_id, None]
    assert retained[2]["data"] == observation
    assert json.loads(json.dumps(retained, ensure_ascii=False, allow_nan=False).encode("utf-8")) == retained


def test_valid_scalar_snapshots_keep_complete_evidence_and_history(message_store):
    text = "\U0001f680e\u0301\\uD800"
    observations, effects, store = ToolObservations(), [], message_store
    tools = ToolRegistry(observe=observations)
    tools.register("echo", "Copy \U0001f680e\u0301\\uD800", {
        "type": "object", "properties": {"text": {"type": "string"}},
        "required": ["text"], "additionalProperties": False,
    }, lambda text: effects.append(text) or text)
    definitions = [{"type": "function", "name": "echo", "description": "Copy \U0001f680e\u0301\\uD800",
                    "parameters": {"type": "object", "properties": {"text": {"type": "string"}},
                                   "required": ["text"], "additionalProperties": False}, "strict": False}]
    proposed = {"call_id": "call-\U0001f680e\u0301\\uD800", "name": "echo", "arguments": '{"text":""}'}
    first = {"id": "r-\U0001f680", "status": "completed", "model": "observed-e\u0301", "output": [
        {"type": "message", "role": "assistant", "content": [{
            "type": "output_text", "text": "\U0001f680e\u0301\\uD800", "annotations": [
                {"start_index": 0, "end_index": 1}, {"start_index": 1, "end_index": 3},
                {"start_index": 3, "end_index": 9}]}]},
        {"type": "function_call", "call_id": "call-\U0001f680e\u0301\\uD800", "name": "echo", "arguments": '{"text":""}'}],
        "extension": {"\U0001f680e\u0301\\uD800": ["", False, None, 0, 1.25]}}
    second = {"id": "r2", "status": "completed", "output": [
        {"type": "message", "role": "assistant", "content": [
            {"type": "output_text", "text": ""}, {"type": "refusal", "refusal": ""}]}]}
    originals = deepcopy([first, second])
    client = Client(first, second)
    result = TurnRunner(client, tools, store, tool_observations=observations).run(
        "support", text, model="model-\U0001f680e\u0301\\uD800")
    assert effects == [""]
    assert client.requests == [
        {"model": "model-\U0001f680e\u0301\\uD800", "input": [
            {"role": "user", "content": "\U0001f680e\u0301\\uD800"}], "tools": definitions},
        {"model": "model-\U0001f680e\u0301\\uD800", "previous_response_id": "r-\U0001f680", "input": [
            {"type": "function_call_output", "call_id": "call-\U0001f680e\u0301\\uD800", "output": '""'}], "tools": definitions}]
    assert list(result.responses) == originals == [first, second]
    assert observations.events() == [
        {"phase": "attempted", "call": proposed},
        {"phase": "completed", "call": proposed, "handler_started": True,
         "result": {"type": "function_call_output", "call_id": "call-\U0001f680e\u0301\\uD800", "output": '""'}}]
    expected_messages = [{"role": "user", "content": "\U0001f680e\u0301\\uD800"},
                         {"role": "assistant", "content": "\U0001f680e\u0301\\uD800"},
                         {"role": "assistant", "content": ""}]
    assert list(result.messages) == expected_messages
    assert [ord(char) for char in result.messages[1]["content"]] == [
        0x1F680, 0x65, 0x301, 0x5C, 0x75, 0x44, 0x38, 0x30, 0x30]
    publication = json.loads(store.messages("support")[0]["content"])
    assert publication["responses"] == originals
    assert publication["messages"] == expected_messages
    for retained in [client.requests, list(result.responses), observations.events(),
                     events(store), publication, store.messages("support")]:
        encoded = json.dumps(retained, ensure_ascii=False, allow_nan=False)
        assert json.loads(encoded.encode("utf-8", errors="strict")) == retained
    # Caller dictionaries and detached public results cannot rewrite retained evidence.
    first["extension"].clear()
    result.responses[0]["output"].clear()
    observed = observations.events()
    observed[-1]["call"].clear()
    assert json.loads(store.messages("support")[0]["content"])["responses"] == originals
    followup = Client(response("next", message("")))
    runner(followup, store=store).run("support", "")
    assert followup.requests == [{"model": "gpt-4.1", "input": [
        {"role": "user", "content": "\U0001f680e\u0301\\uD800"},
        {"role": "assistant", "content": "\U0001f680e\u0301\\uD800"},
        {"role": "assistant", "content": ""}, {"role": "user", "content": ""}]}]


# Raw member fragments deliberately bypass all JSON encoders.
INVALID_RECEIPT_MEMBERS = [
    pytest.param('"messages":[],"messages":[{"role":"assistant","content":"private-body-marker"}]', id="messages-first-empty"),
    pytest.param('"messages":[{"role":"assistant","content":"private-body-marker"}],"messages":[]', id="messages-last-empty"),
    pytest.param('"messages":[],"messages":[]', id="messages-equal"),
    pytest.param('"messages":[{"role":"user","role":"assistant","content":"private-body-marker"}]', id="role-user-assistant"),
    pytest.param('"messages":[{"role":"assistant","role":"user","content":"private-body-marker"}]', id="role-assistant-user"),
    pytest.param('"messages":[{"role":"assistant","role":"assistant","content":"private-body-marker"}]', id="role-equal"),
    pytest.param(r'"messages":[{"role":"user","ro\u006ce":"assistant","content":"private-body-marker"}]', id="role-escaped"),
    pytest.param('"messages":[{"role":"assistant","content":"","content":"private-body-marker"}]', id="content-first-empty"),
    pytest.param('"messages":[{"role":"assistant","content":"private-body-marker","content":""}]', id="content-last-empty"),
    pytest.param('"messages":[{"role":"assistant","content":"","content":""}]', id="content-equal"),
    pytest.param(r'"messages":[{"role":"assistant","content":"","con\u0074ent":"private-body-marker"}]', id="content-escaped"),
    pytest.param(r'"messages":[],"messa\u0067es":[]', id="messages-escaped"),
    pytest.param('"messages":[],"schema":"foreign"', id="known-schema-first"),
    pytest.param('"messages":[],"schema":"plaino.session.turn/1"', id="schema-equal"),
    pytest.param(r'"messages":[],"sch\u0065ma":"foreign"', id="schema-escaped"),
    pytest.param('"messages":[],"extension":{"private-body-marker":1,"private-body-marker":2}', id="extension-object"),
    pytest.param('"messages":[],"extension":[{"private-body-marker":1,"private-body-marker":1}]', id="extension-array-equal"),
    pytest.param('"messages":[],"extension":[[{"x":1,"x":2}]]', id="extension-nested-array"),
    pytest.param('"extension":"private-body-marker"', id="messages-missing"),
    pytest.param('"messages":null', id="messages-null"),
    pytest.param('"messages":{}', id="messages-object"),
    pytest.param('"messages":"private-body-marker"', id="messages-string"),
    pytest.param('"messages":[null]', id="element-null"),
    pytest.param('"messages":[[]]', id="element-array"),
    pytest.param('"messages":["private-body-marker"]', id="element-string"),
    pytest.param('"messages":[{"role":"assistant"}]', id="content-missing"),
    pytest.param('"messages":[{"role":"assistant","content":null}]', id="content-null"),
    pytest.param('"messages":[{"role":"assistant","content":42}]', id="content-number"),
    pytest.param('"messages":[{"content":"private-body-marker"}]', id="role-missing"),
    pytest.param('"messages":[{"role":"system","content":"private-body-marker"}]', id="role-system"),
    pytest.param('"messages":[{"role":"developer","content":"private-body-marker"}]', id="role-developer"),
    pytest.param('"messages":[{"role":"tool","content":"private-body-marker"}]', id="role-tool"),
    pytest.param('"messages":[{"role":"assistant","content":"valid prefix"},{"role":"user"}]', id="bad-after-valid-message"),
    pytest.param('"messages":[],"extension":NaN', id="nonfinite-nan"),
    pytest.param('"messages":[],"extension":[Infinity]', id="nonfinite-infinity"),
    pytest.param('"messages":[],"extension":{"number":-Infinity}', id="nonfinite-negative"),
    pytest.param('"messages":[],"extension":1e9999', id="nonfinite-overflow"),
    pytest.param(r'"messages":[{"role":"assistant","content":"private-body-marker-\ud800"}]', id="surrogate-content"),
    pytest.param(r'"messages":[],"extension":["private-body-marker-\udfff"]', id="surrogate-extension"),
    pytest.param(r'"messages":[],"extension":{"private-member-marker-\ud800":""}', id="surrogate-key"),
    pytest.param('"messages":[]', id="known-schema-last"),
    pytest.param('"messages":[]', id="decoder-exhaustion"),
    pytest.param('"messages":[],"extension":' + "9" * 10_000, id="integer-decoder-exhaustion"),
]


def corrupt_receipt(members, case):
    prefix = ('{"schema":"plaino.session.turn/1",'
              '"private-member-marker":{"identity":"private-identity-marker","body":"private-body-marker"},')
    if case == "known-schema-last":
        prefix = prefix.replace('"schema":"plaino.session.turn/1",',
                                '"schema":"foreign","schema":"plaino.session.turn/1",', 1)
    if case == "decoder-exhaustion":
        members = '"messages":[],"extension":' + "[" * 10_000 + "0" + "]" * 10_000
    return prefix + members + "}"


def receipt_database_snapshot(path):
    """Include schema, every owned row, sequence state and exact message bytes."""
    with closing(sqlite3.connect(path)) as connection, connection:
        return {
            "schema": connection.execute("SELECT * FROM sqlite_schema ORDER BY name").fetchall(),
            "rows": {name: connection.execute(f'SELECT * FROM "{name}" ORDER BY rowid').fetchall()
                     for name in ("sessions", "turns", "effects", "events", "messages", "sqlite_sequence")},
            "bytes": connection.execute(
                "SELECT message_id, CAST(content AS BLOB) FROM messages ORDER BY message_id"
            ).fetchall(),
        }


@pytest.mark.parametrize("members", INVALID_RECEIPT_MEMBERS)
def test_corrupt_published_receipt_rejects_before_new_direct_work(
        tmp_path, members, request, caplog, capsys):
    from plaino.responses import ResponsesClient
    from plaino.store import TurnStore

    path = tmp_path / "receipt.sqlite"
    with direct_provider(*(response(f"r{i}", message("Accepted")) for i in range(4))) as (base, posts):
        with TurnStore(path) as store:
            store.create_session("support")
            store.create_session("other")
            direct = runner(ResponsesClient(base, timeout=3), store=store)
            direct.run("support", "Earlier")
            direct.run("support", "Later")
        raw = corrupt_receipt(members, request.node.callspec.id)
        with closing(sqlite3.connect(path)) as connection, connection:
            connection.execute("UPDATE messages SET content=? WHERE message_id="
                               "(SELECT MAX(message_id) FROM messages WHERE session_id='support')", (raw,))
        before = receipt_database_snapshot(path)
        effects, returned = [], []
        tools = registry(lambda order: effects.append(order))
        with TurnStore(path) as store:
            with pytest.raises(TurnError) as caught:
                returned.append(runner(ResponsesClient(base, timeout=3), tools, store).run("support", "Blocked"))
            failure = caught.value
            assert failure.code == "boundary_error"
            assert failure.result.messages == failure.result.responses == failure.result.output == ()
            assert failure.pending_observation is None
            cause = failure.__cause__
            assert type(cause) is ValueError
            assert str(cause) == "invalid published conversation receipt"
            assert cause.__cause__ is None
            diagnostic = str(failure) + repr(failure) + str(cause) + repr(cause)
            diagnostic += "".join(traceback.format_exception(failure))
            captured = capsys.readouterr()
            diagnostic += caplog.text + captured.out + captured.err
            for marker in ("private-body-marker", "private-member-marker", "private-identity-marker"):
                assert marker not in diagnostic
            assert returned == effects == []
            assert tools.observations.events() == []
            assert len(posts) == 2
            assert receipt_database_snapshot(path) == before
        with TurnStore(path) as reopened:
            assert receipt_database_snapshot(path) == before
            assert reopened.messages("support")[-1]["content"].encode() == raw.encode()
            result = runner(ResponsesClient(base, timeout=3), store=reopened).run("other", "Separate")
            assert result.messages[-1]["content"] == "Accepted"
        assert posts[-1] == {"model": "gpt-4.1", "stream": False,
                             "input": [{"role": "user", "content": "Separate"}]}


LITERAL_HISTORY_TEXT = [
    pytest.param("Plain assistant text \U0001f680e\u0301", id="plain"),
    pytest.param("", id="empty"),
    pytest.param(r"\ud800", id="literal-backslash-u"),
    pytest.param(' {"schema": "plaino.session.turn/1", broken ', id="malformed-json"),
    pytest.param(r' { "schema":"foreign", "x":1, "x":2, "text":"\ud800" } ', id="unrecognized-json"),
    pytest.param(r'{"schema":"foreign","schema":"another","n":NaN}', id="unrecognized-duplicates"),
    pytest.param('{"nested":{"schema":"plaino.session.turn/1","messages":false}}', id="nested-mention"),
    pytest.param('["plaino.session.turn/1",{"schema":"plaino.session.turn/1"}]', id="array-mention"),
    pytest.param('"plaino.session.turn/1"', id="string-mention"),
    pytest.param(' {"messages":[{"content":"quoted","role":"system"}]} ', id="no-schema"),
]


@pytest.mark.parametrize("text", LITERAL_HISTORY_TEXT)
@pytest.mark.parametrize("role", ["user", "assistant"])
def test_nonreceipt_history_preserves_original_spelling_in_direct_requests(tmp_path, text, role):
    from plaino.store import TurnStore

    path = tmp_path / "literal.sqlite"
    with TurnStore(path) as store:
        store.create_session("support")
        if role == "user":
            store.append_user_message("support", text)
        else:
            runner(Client(response("first", message("Original"))), store=store).run("support", "Earlier")
    if role == "assistant":
        with closing(sqlite3.connect(path)) as connection, connection:
            connection.execute("UPDATE messages SET content=?", (text,))
    before = receipt_database_snapshot(path)
    with TurnStore(path) as reopened:
        client = Client(response("next", message("Accepted")))
        runner(client, store=reopened).run("support", "Next")
        assert client.requests == [{"model": "gpt-4.1", "input": [
            {"role": role, "content": text}, {"role": "user", "content": "Next"}]}]
    after = receipt_database_snapshot(path)
    assert after["bytes"][:1] == before["bytes"]


@pytest.mark.parametrize("boundary", ["read", "iterator", "sqlite"])
def test_history_source_failures_keep_their_direct_error_boundary(tmp_path, boundary):
    from plaino.store import TurnStore

    sentinel = RuntimeError("source failure")

    class FailingHistory(TurnStore):
        def messages(self, session_id):
            if boundary == "read":
                raise sentinel
            if boundary == "sqlite":
                return self._connection.execute("SELECT absent_column FROM messages").fetchall()

            def rows():
                yield {"role": "assistant", "content": "Valid prefix"}
                raise sentinel

            return rows()

    path = tmp_path / "source-error.sqlite"
    with FailingHistory(path) as store:
        store.create_session("support")
        before = receipt_database_snapshot(path)
        client = Client()
        with pytest.raises(TurnError) as caught:
            runner(client, store=store).run("support", "Blocked")
        if boundary == "sqlite":
            assert type(caught.value.__cause__) is sqlite3.OperationalError
            assert "absent_column" in str(caught.value.__cause__)
        else:
            assert caught.value.__cause__ is sentinel
        assert caught.value.result.messages == ()
        assert client.requests == []
        assert receipt_database_snapshot(path) == before


def test_preparation_returns_no_history_prefix_if_later_receipt_is_invalid():
    from plaino.session import prepare_conversation_history

    accepted = []
    rows = [
        {"role": "assistant", "content":
         '{"schema":"plaino.session.turn/1","messages":[{"role":"user","content":"Earlier"}]}'},
        {"role": "assistant", "content":
         '{"schema":"plaino.session.turn/1","messages":[{"role":"user"}]}'},
    ]
    with pytest.raises(ValueError, match="^invalid published conversation receipt$"):
        accepted.extend(prepare_conversation_history(iter(rows)))
    assert accepted == []
