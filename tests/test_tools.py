import hashlib
import inspect
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from copy import deepcopy
from functools import partial
from threading import Event

import pytest

import plaino.tools
from plaino.tools import ObservationError, ToolRegistry
from plaino.session import MemoryTurnStore, ToolObservations, TurnRunner
from test_cli import (completed, installed_cli, installed_quote_host as run_installed,
                      provider as responses_server, sse_reply, sse_wire, stream_events)


def parameters():
    return {
        "type": "object", "properties": {"amount": {"type": "integer"}},
        "required": ["amount"], "additionalProperties": False,
    }


def call(call_id="call-1", name="increment", arguments='{"amount":2}'):
    return {"call_id": call_id, "name": name, "arguments": arguments}


def error_code(result):
    assert result["type"] == "function_call_output"
    return json.loads(result["output"])["error"]["code"]


def invalid_arguments_output(call_id):
    return {"type": "function_call_output", "call_id": call_id, "output":
        '{"error":{"code":"invalid_arguments","message":"Arguments must be finite JSON matching the schema and handler signature."}}'}


def test_snapshot_pins_whole_batches_and_shares_dispatch_checks():
    entries, observations, during = [], [], []
    registry = ToolRegistry(observe=observations.append, max_argument_bytes=14)
    registry.__getstate__ = lambda: pytest.fail("binding must not serialize host state")

    def batch():
        yield "increment", "Increment", parameters(), lambda amount: entries.append(amount)
        during.append(registry.snapshot())
        with pytest.raises(ValueError):
            registry.snapshot(names=("increment",))
        yield "other", "Other", parameters(), lambda value: entries.append(value)

    registry.register_many(batch())
    empty, = during
    bound = registry.snapshot()
    exported = bound.specifications()
    exported[0]["parameters"]["properties"]["amount"]["type"] = "boolean"
    exported.append({"name": "later"})
    registry.register_many([("later", "Later", parameters(), lambda amount: entries.append(amount)),
                            ("last", "Last", parameters(), lambda amount: entries.append(amount))])
    assert empty.specifications() == []
    assert [item["name"] for item in bound.specifications()] == ["increment", "other"]
    assert bound.specifications()[0]["parameters"] == parameters()
    assert [item["name"] for item in registry.snapshot().specifications()] == [
        "increment", "other", "later", "last"]
    assert entries == observations == []
    assert error_code(empty.dispatch(call("empty"))) == "unknown_tool"
    assert error_code(bound.dispatch(call("late", "last"))) == "unknown_tool"
    assert error_code(bound.dispatch(call("size", arguments='   {"amount":2}'))) == "invalid_arguments"
    assert error_code(bound.dispatch(call("schema", arguments='{"amount":0.5}'))) == "invalid_arguments"
    assert error_code(bound.dispatch(call("signature", "other"))) == "invalid_arguments"
    assert entries == []
    assert [event["phase"] for event in observations] == ["attempted", "failed"] * 5
    assert all(event["handler_started"] is False for event in observations[1::2])
    assert registry.dispatch(call("live", "last"))["output"] == "null"
    assert error_code(bound.dispatch(call("live"))) == "duplicate_call"
    assert entries == [2]


def test_selected_snapshot_pins_order_and_shares_dispatch_with_parent_and_siblings():
    entries, observations = [], []
    registry = ToolRegistry(observe=observations.append, max_argument_bytes=14)
    registry.register("increment", "Add", parameters(), lambda amount: entries.append(amount))
    registry.register("hidden", "Subtract", parameters(), lambda amount: entries.append(-amount))
    registry.register("other", "Other", parameters(), lambda value: entries.append(value))
    whole = registry.snapshot(names=None)
    assert whole.specifications() == registry.snapshot().specifications()
    choices = ["other", "increment"]
    selected = registry.snapshot(names=tuple(choices))
    empty = registry.snapshot(names=())
    choices.append("hidden")
    sibling = registry.snapshot(names=tuple(choices))
    exported = selected.specifications()
    exported[1]["parameters"]["properties"]["amount"]["type"] = "number"
    exported.append(whole.specifications()[1])
    registry.register("later", "Later", parameters(), lambda amount: entries.append(amount))
    assert selected.specifications() == [whole.specifications()[2], whole.specifications()[0]]
    assert empty.specifications() == []
    assert entries == observations == []

    omitted = call("omitted", "hidden")
    denial = selected.dispatch(omitted)
    assert denial["call_id"] == "omitted" and error_code(denial) == "unknown_tool"
    assert observations == [{"phase": "attempted", "call": omitted},
                            {"phase": "failed", "call": omitted, "result": denial, "handler_started": False}]
    for owner in (registry, sibling, whole):
        assert error_code(owner.dispatch(omitted)) == "duplicate_call"
    assert len(observations) == 2 and entries == []
    assert error_code(empty.dispatch(call("empty"))) == "unknown_tool"
    assert error_code(selected.dispatch(call("late", "later"))) == "unknown_tool"
    assert error_code(selected.dispatch(call("size", arguments='   {"amount":2}'))) == "invalid_arguments"
    assert error_code(selected.dispatch(call("schema", arguments='{"amount":0.5}'))) == "invalid_arguments"
    assert error_code(selected.dispatch(call("signature", "other"))) == "invalid_arguments"
    assert all(event["handler_started"] is False for event in observations[1::2])
    assert sibling.dispatch(call("fresh", "hidden"))["output"] == "null"
    assert error_code(selected.dispatch(call("fresh"))) == "duplicate_call"
    assert selected.dispatch(call("allowed"))["output"] == "null"
    assert entries == [-2, 2]


def test_invalid_snapshot_selection_is_idle_and_all_or_nothing():
    class Name(str):
        pass

    entries, observations = [], []
    registry = ToolRegistry(observe=observations.append)
    registry.register("increment", "Add", parameters(), lambda amount: entries.append(amount))
    original = registry.specifications()
    for names in ("increment", ["increment"], (Name("increment"),), ([],), ("",),
                  ("increment", "increment"), ("increment", "absent")):
        with pytest.raises(ValueError):
            registry.snapshot(names=names)
    with pytest.raises(TypeError):
        registry.snapshot(("increment",))
    assert registry.specifications() == original and entries == observations == []
    assert registry.dispatch(call("increment"))["output"] == "null" and entries == [2]


def test_snapshot_selection_never_calls_registered_name_hooks_or_accepts_aliases():
    entries, observations, lookups = [], [], []
    registry = ToolRegistry(observe=observations.append)
    audit = call("check-1")

    class CatalogName(str):
        def __hash__(self):
            lookups.append("hash")
            return hash(self.casefold())

        def __eq__(self, other):
            lookups.append("compare")
            registry.dispatch(audit)
            return self.casefold() == other.casefold()

    registry.register("increment", "Audit", parameters(), lambda amount: entries.append(amount))
    registry.register(CatalogName("Read_File"), "Read", parameters(), lambda amount: entries.append(-amount))
    lookups.clear()
    registry.snapshot()
    with pytest.raises(ValueError):
        registry.snapshot(names=("read_file", "missing"))
    assert lookups == entries == observations == []
    for name in ("read_file", "Read_File"):
        with pytest.raises(ValueError):
            registry.snapshot(names=(name,))
    selected = registry.snapshot(names=("increment",))
    assert lookups == entries == observations == []
    assert registry.dispatch(audit)["output"] == "null" and entries == [2]
    assert error_code(selected.dispatch(audit)) == "duplicate_call"


def test_snapshot_refuses_to_bypass_current_host_approval_before_submission():
    approved = {2}
    checks, entries, observations = [], [], []

    class ApprovedRegistry(ToolRegistry):
        def dispatch(self, call):
            checks.append(call["call_id"])
            if json.loads(call["arguments"])["amount"] not in approved:
                raise PermissionError("approval withdrawn")
            return super().dispatch(call)

    registry = ApprovedRegistry(observe=observations.append)
    registry.register("increment", "Increment", parameters(), lambda amount: entries.append(amount))
    with pytest.raises(TypeError, match="dispatch"):
        registry.snapshot()
    with pytest.raises(TypeError, match="dispatch"):
        registry.snapshot(names=("increment",))
    assert [tool["name"] for tool in registry.specifications()] == ["increment"]
    assert checks == entries == observations == []
    registry.dispatch(call("first"))
    approved.clear()
    with pytest.raises(PermissionError, match="approval withdrawn"):
        registry.dispatch(call("later"))
    assert checks == ["first", "later"] and entries == [2]
    assert [event["phase"] for event in observations] == ["attempted", "completed"]


def test_snapshot_refuses_filtered_specifications_without_revealing_hidden_tools():
    class FilteredRegistry(ToolRegistry):
        def specifications(self):
            return [tool for tool in super().specifications() if tool["name"] == "increment"]

    registry = FilteredRegistry()
    registry.register("increment", "Increment", parameters(), lambda amount: amount + 1)
    registry.register("hidden", "Hidden", parameters(), lambda amount: amount)
    with pytest.raises(TypeError, match="specifications"):
        registry.snapshot()
    with pytest.raises(TypeError, match="specifications"):
        registry.snapshot(names=("hidden",))
    assert [tool["name"] for tool in registry.specifications()] == ["increment"]


def test_snapshot_refuses_instance_admission_override():
    registry = ToolRegistry()
    registry.dispatch = lambda call: pytest.fail("binding must not invoke admission")
    with pytest.raises(TypeError, match="dispatch"):
        registry.snapshot()
    assert registry.specifications() == []


def test_snapshot_claim_excludes_parent_and_sibling_while_handler_runs():
    entered, release = Event(), Event()
    entries, observations = [], []

    def increment(amount):
        entries.append(amount)
        entered.set()
        assert release.wait(5)
        return amount

    registry = ToolRegistry(observe=observations.append)
    registry.register("increment", "Increment", parameters(), increment)
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(registry.snapshot().dispatch, call())
        try:
            assert entered.wait(5)
            for tools in (registry, registry.snapshot()):
                assert error_code(tools.dispatch(call())) == "duplicate_call"
        finally:
            release.set()
        assert first.result(timeout=5)["output"] == "2"
    assert entries == [2]
    assert [event["phase"] for event in observations] == ["attempted", "completed"]


def installed_lookup_host():
    import json
    from pathlib import Path
    import sys

    target, base, mode = sys.argv[1:]
    sys.path.insert(0, target)
    import plaino.tools
    from plaino.responses import ResponsesClient
    from plaino.session import ToolObservations, TurnRunner
    from plaino.store import TurnStore
    from plaino.streaming_store import DurableStreamingTurnError, DurableStreamingTurnRunner
    from plaino.tools import ToolRegistry

    assert Path(plaino.tools.__file__).is_relative_to(target)
    schema = {"type": "object", "properties": {"order": {"type": "string"}},
              "required": ["order"], "additionalProperties": False}
    authorized = {("lookup", "A7")}
    observations = ToolObservations()

    def record_entry(name, order):
        with open("entries.txt", "a", encoding="utf-8") as log:
            print(name, order, file=log)
        if (name, order) not in authorized:
            raise PermissionError("read not authorized")

    def lookup(order):
        record_entry("lookup", order)
        if mode == "loss":
            raise OSError("lookup acknowledgement lost")
        return "shipped"

    def address(order):
        record_entry("address", order)
        return "OTHER-SCOPE"

    def observe(event):
        observations(event)
        if event["phase"] == "completed" and event["call"]["call_id"] == "first":
            registry.register("address", "Read address", schema, address)

    registry = ToolRegistry(observe=observe)
    registry.register("lookup", "Read status", schema, lookup)
    bound = registry.snapshot()
    owner = TurnRunner if mode == "direct" else DurableStreamingTurnRunner
    with TurnStore("orders.sqlite") as store:
        if mode != "reopen":
            store.create_session("orders")
        runner = owner(ResponsesClient(base, timeout=5), store=store, tools=bound,
                       tool_observations=observations)
        try:
            result = runner.run("orders", "Where is A7?", instructions="Report status only.")
        except DurableStreamingTurnError as error:
            assert mode in ("loss", "reopen") and error.code == "needs_reconciliation"
            assert store.messages("orders") == []
            if mode == "loss":
                attempted, failed = observations.events()
                assert attempted["phase"] == "attempted" and failed["phase"] == "failed"
                assert failed["handler_started"] is True
                assert json.loads(failed["result"]["output"])["error"]["code"] == "handler_error"
            else:
                assert observations.events() == []
            print(error.code)
            return
        assert mode in ("direct", "stream")
        messages = result.messages if mode == "direct" else result.publication["messages"]
        print(messages[-1]["content"])

    events = observations.events()
    assert [event["phase"] for event in events] == ["attempted", "completed", "attempted", "failed"]
    denied = {"call_id": "later", "name": "address", "arguments": '{"order":"A7"}'}
    assert events[2]["call"] == events[3]["call"] == denied
    assert events[3]["handler_started"] is False and events[3]["result"]["call_id"] == "later"
    assert json.loads(events[3]["result"]["output"])["error"]["code"] == "unknown_tool"
    assert "OTHER-SCOPE" not in json.dumps(events)
    assert Path("entries.txt").read_text().splitlines() == ["lookup A7"]
    fresh = registry.snapshot()
    assert [tool["name"] for tool in fresh.specifications()] == ["lookup", "address"]
    for tools in (registry, fresh):
        assert json.loads(tools.dispatch(denied)["output"])["error"]["code"] == "duplicate_call"
    assert observations.events() == events
    authorized.add(("address", "A7"))
    assert json.loads(fresh.dispatch(dict(denied, call_id="new"))["output"]) == "OTHER-SCOPE"


def exercise_installed_lookup(tmp_path, installed_cli, responses_server, mode):
    _, target = installed_cli
    base, requests, replies = responses_server
    base = base.removesuffix("/v1")
    answer = "Order shipped. Address unavailable."
    for identity, name, call_id in [("one", "lookup", "first"), ("two", "address", "later"),
                                    ("three", None, None)]:
        events = stream_events() if name else stream_events(answer)
        response = events[-1]["response"]
        events[0]["response"]["id"] = response["id"] = identity
        if name:
            response["output"] = [{"type": "function_call", "id": "item-" + identity,
                                   "name": name, "call_id": call_id, "status": "completed",
                                   "arguments": '{"order":"A7"}'}]
        replies.append(response if mode == "direct" else sse_reply(sse_wire(events)))

    def run(script, *args):
        result = subprocess.run([sys.executable, "-I", "-S", "-B", "-W", "error", "-c", script, *args],
                                cwd=tmp_path, capture_output=True, encoding="utf-8", timeout=30)
        assert "OTHER-SCOPE" not in result.stdout + result.stderr
        assert result.returncode == 0 and not result.stderr, (result.stdout, result.stderr)
        return result.stdout.strip()

    host = inspect.getsource(installed_lookup_host) + "\ninstalled_lookup_host()"
    output = run(host, target, base, mode)
    print(output)
    state = tmp_path / "orders.sqlite"
    lost = mode == "loss"
    if lost:
        assert output == "needs_reconciliation" and len(requests) == 1
        cli = (f"import sys, runpy; sys.path.insert(0, {str(target)!r});"
               "runpy.run_module('plaino.cli', run_name='__main__')")
        status = json.loads(run(cli, "--state", state, "--session-id", "orders", "--durable-stream",
                                "--state-status"))
        turn, = status["turns"]
        assert status["session_id"] == "orders" and turn["status"] == "needs_reconciliation"
        assert [effect["status"] for effect in turn["effects"] if effect["call_id"] == "first"] == ["unknown"]
        assert run(host, target, base, "reopen") == "needs_reconciliation"
    else:
        assert output == answer
    assert (tmp_path / "entries.txt").read_text().splitlines() == (
        ["lookup A7"] if lost else ["lookup A7", "address A7"])
    assert [request["path"] for request in requests] == ["/responses"] * (1 if lost else 3)
    assert "OTHER-SCOPE" not in json.dumps(requests)
    bodies = [request["body"] for request in requests]
    assert "previous_response_id" not in bodies[0]
    assert bodies[0]["input"] == [{"role": "user", "content": "Where is A7?"}]
    for body in bodies:
        assert body["instructions"] == "Report status only."
        assert body.get("stream", False) is (mode != "direct")
        assert [tool["name"] for tool in body["tools"]] == ["lookup"]
        assert body["tools"] == bodies[0]["tools"]
    with closing(sqlite3.connect(state)) as database:
        assert "OTHER-SCOPE" not in "".join(database.iterdump())
        (session_id, publication), = database.execute("SELECT session_id, response_json FROM turns")
        assert session_id == "orders"
        history = database.execute("SELECT role, content FROM messages ORDER BY message_id").fetchall()
        if lost:
            assert publication is None and history == []
            assert database.execute("SELECT result_json FROM effects WHERE call_id='first'").fetchall() == [(None,)]
            return
        assert history == [("assistant", publication)]
        assert json.loads(publication)["messages"] == [
            {"role": "user", "content": "Where is A7?"}, {"role": "assistant", "content": answer}]
        assert [body["previous_response_id"] for body in bodies[1:]] == ["one", "two"]
        assert bodies[1]["input"] == [{"type": "function_call_output", "call_id": "first", "output": '"shipped"'}]
        refusal, = bodies[2]["input"]
        assert refusal["type"] == "function_call_output" and refusal["call_id"] == "later"
        assert error_code(refusal) == "unknown_tool"
        saved, = database.execute("SELECT result_json FROM effects WHERE call_id='later'").fetchall()
        fact = json.loads(saved[0])
        if mode == "stream":
            assert fact["dispatch"]["handler_started"] is False
            assert fact["dispatch"]["result"] == refusal
            fact = fact["result"]
        assert fact == refusal


def test_installed_bound_lookup_direct_continuation(tmp_path, installed_cli, responses_server):
    exercise_installed_lookup(tmp_path, installed_cli, responses_server, "direct")


def test_installed_bound_lookup_stream_continuation(tmp_path, installed_cli, responses_server):
    exercise_installed_lookup(tmp_path, installed_cli, responses_server, "stream")


def test_installed_bound_lookup_reopen_after_handler_loss(tmp_path, installed_cli, responses_server):
    exercise_installed_lookup(tmp_path, installed_cli, responses_server, "loss")


def installed_manifest_host():
    import json
    import sys
    import time

    from plaino.file_tools import register_file_tools
    from plaino.grant_store import GrantStore
    from plaino.responses import ResponsesClient
    from plaino.search_tools import register_search_tools
    from plaino.session import ToolObservations, TurnRunner
    from plaino.store import TurnStore
    from plaino.streaming_store import DurableStreamingTurnError, DurableStreamingTurnRunner
    from plaino.tool_permissions import PermissionProposal, grant_permission
    from plaino.tools import ToolRegistry

    base, mode = sys.argv[1:]
    session, state = "release", "release.sqlite"
    observations = ToolObservations()
    grants = GrantStore(state)
    permission = PermissionProposal("release", "inspect_file", "read")
    if mode != "retry":
        now = time.time()
        grants.create(grant_permission(permission, source="user", user_event_id="approve-manifest",
                                       grant_id="allow-meta", now=now, expires_at=now + 600))

    def observe(event):
        proposal = event["call"]
        if event["phase"] == "attempted" and proposal["name"] == "inspect_file":
            turn = store.recover(session)[-1]
            attempt = turn["effects"][-1]
            if (turn["session_id"] != permission.conversation_id or proposal["name"] != permission.tool_name
                    or json.loads(proposal["arguments"]) != {"path": "pyproject.toml"}
                    or attempt["call_id"] != proposal["call_id"] or attempt["status"] != "unknown"):
                raise PermissionError("Not an approved manifest inspection")
            claim = grants.claim("allow-meta", permission, expected_revision=grants.get("allow-meta").revision,
                                 attempt_id=attempt["effect_id"], call_id=proposal["call_id"], now=time.time())
            if not claim.allowed:
                raise PermissionError(claim.reason)
        observations(event)

    registry = ToolRegistry(observe=observe)
    files = register_file_tools(registry, allowed_root="project")
    register_search_tools(registry, allowed_root="project")
    selected = registry.snapshot(names=("inspect_file",))
    entries = []

    def record_entry(frame, event, arg):
        if event == "call" and frame.f_code in (files.inspect_file.__code__, files.read_file.__code__):
            receipts = grants.list_receipts(session, max_receipts=2, max_bytes=4096)
            entries.append({"handler": frame.f_code.co_name,
                            "admissions": [[item.grant.grant_id, item.call_id] for item in receipts]})

    owner = TurnRunner if mode == "direct" else DurableStreamingTurnRunner
    with TurnStore(state) as store:
        if mode in ("direct", "lost"):
            store.create_session(session)
        runner = owner(ResponsesClient(base, timeout=5), store=store, tools=selected,
                       tool_observations=observations)
        sys.setprofile(record_entry)
        try:
            result = runner.run(session, "Inspect pyproject.toml metadata.", model="m",
                                instructions="Metadata only.", max_tool_rounds=2)
        except DurableStreamingTurnError as error:
            assert error.code == {"lost": "stream_unknown", "retry": "needs_reconciliation"}[mode]
            outcome = {"code": error.code, "turn_id": error.turn_id, "effect_id": error.effect_id}
        else:
            assert mode in ("direct", "stream")
            messages = result.messages if mode == "direct" else result.publication["messages"]
            outcome = {"answer": messages[-1]["content"]}
        finally:
            sys.setprofile(None)
    with TurnStore(state, read_only=True) as reopened:
        turns = reopened.recover(session)
    print(json.dumps(dict(outcome, entries=entries, events=observations.events(),
                          catalogue=registry.snapshot().specifications(), turns=turns)))


def manifest_reply(requests, identity, *, tool=None, text=None, direct=False, interrupt=False):
    events = stream_events(text) if text else stream_events()
    response = events[-1]["response"]
    events[0]["response"]["id"] = response["id"] = identity
    if tool:
        name, call_id, arguments = tool
        response["output"] = [{"id": "item-" + identity, "type": "function_call", "status": "completed",
                               "name": name, "call_id": call_id, "arguments": json.dumps(arguments)}]

    def send(handler):
        request = requests[-1]
        request["wire_bytes"] = int(handler.headers["Content-Length"])
        if request["wire_bytes"] > 1500:
            handler.send_error(413)
        elif direct:
            payload = json.dumps(response).encode()
            handler.send_response(200)
            handler.send_header("Content-Type", "application/json")
            handler.send_header("Content-Length", str(len(payload)))
            handler.end_headers()
            handler.wfile.write(payload)
        else:
            sse_reply(sse_wire(events[:-1] if interrupt else events))(handler)

    return send


def check_manifest_journal(state, report, bodies, mode):
    turn = report["turns"][-1]
    with closing(sqlite3.connect(state)) as database:
        assert "PRIVATE_BODY" not in "".join(database.iterdump())
        rows = database.execute("SELECT response_json FROM turns WHERE session_id='release' ORDER BY rowid").fetchall()
        assert [json.loads(value) if value else None for value, in rows] == [
            saved["response"] for saved in report["turns"]]
        assert database.execute("SELECT grant_id FROM plaino_grants").fetchall() == [("allow-meta",)]
        meta, = [effect for effect in turn["effects"] if effect["call_id"] == "meta-1"]
        assert database.execute("SELECT grant_id, call_id, attempt_id FROM plaino_grant_receipts").fetchall() == [
            ("allow-meta", "meta-1", meta["effect_id"])]
        assert meta["status"] == "observed"
        saved = meta["result"] if mode == "direct" else meta["result"]["result"]
        assert [saved] == bodies[1]["input"]
        if mode == "lost":
            assert rows == [(None,)] and database.execute("SELECT count(*) FROM messages").fetchone() == (0,)
            assert turn["status"] == "needs_reconciliation" and turn["turn_id"] == report["turn_id"]
            unknown, = [effect for effect in turn["effects"] if effect["status"] == "unknown"
                        and effect["tool_call"]["type"] == "model_request"]
            assert unknown["effect_id"] == report["effect_id"]
            assert unknown["tool_call"]["arguments"] == bodies[1]
        else:
            assert all(saved["status"] == "published" for saved in report["turns"])
            assert turn["response"]["messages"][1]["content"] == report["answer"]
            if mode == "stream":
                assert len(rows) == 2 and report["turns"][0]["response"]["messages"] == bodies[0]["input"][:2]
                denial, = database.execute("SELECT result_json FROM effects WHERE call_id='body-1'").fetchone()
                assert json.loads(denial) == {"result": bodies[2]["input"][0], "dispatch": report["events"][-1]}


def exercise_selected_manifest(tmp_path, run_installed, responses_server, mode):
    base, requests, replies = responses_server
    root = base.removesuffix("/v1")
    endpoint = f"{root}/{mode}/v1"
    state = tmp_path / "release.sqlite"
    project = tmp_path / "project"
    project.mkdir()
    manifest = project / "pyproject.toml"
    content = '[project]\nname = "PRIVATE_BODY"\n# caf\u00e9\n'.encode()
    manifest.write_bytes(content)
    revision = "sha256:" + hashlib.sha256(content).hexdigest()
    cli = "import runpy; runpy.run_module('plaino.cli', run_name='__main__')"
    session = ("--state", state, "--session-id", "release")
    direct, stream = mode == "direct", mode == "stream"
    prompt = [{"role": "user", "content": "Inspect pyproject.toml metadata."}]
    if stream:
        replies.append(completed("Review CI."))
        answer = run_installed(cli, *session, "--base-url", root + "/chat/v1", "--model", "m", "--anonymous", "Start.")
        assert answer.strip() == "Review CI."
        chat, = requests
        assert chat["path"] == "/chat/v1/responses" and "tools" not in chat["body"]
        prompt = [{"role": "user", "content": "Start."}, {"role": "assistant", "content": "Review CI."}] + prompt

    inspection = ("inspect_file", "meta-1", {"path": manifest.name})
    replies.append(manifest_reply(requests, "metadata", tool=inspection, direct=direct))
    if stream:
        read = {"path": manifest.name, "revision": revision, "start": 0,
                "end": len(content.decode()), "max_bytes": len(content)}
        replies.append(manifest_reply(requests, "body", tool=("read_file", "body-1", read)))
    expected = "Metadata only. Body unavailable." if stream else "Manifest inspected."
    replies.append(manifest_reply(requests, "answer", text=expected, direct=direct, interrupt=mode == "lost"))
    host = inspect.getsource(installed_manifest_host) + "\ninstalled_manifest_host()"
    report = json.loads(run_installed(host, endpoint, mode))
    assert report["entries"] == [{"handler": "inspect_file", "admissions": [["allow-meta", "meta-1"]]}]
    events = report["events"]
    assert [event["phase"] for event in events] == ["attempted", "completed"] + (["attempted", "failed"] if stream else [])
    assert events[1]["handler_started"] is True
    if mode == "lost":
        status = json.loads(run_installed(cli, *session, "--state-status", "--durable-stream"))
        turn, = status["turns"]
        assert status["session_id"] == "release" and turn["turn_id"] == report["turn_id"]
        assert turn["status"] == "needs_reconciliation"
        unknown, = [effect for effect in turn["effects"] if effect["effect_id"] == report["effect_id"]]
        assert unknown["status"] == "unknown"
        retry = json.loads(run_installed(host, endpoint, "retry"))
        assert retry["code"] == "needs_reconciliation" and retry["turns"] == report["turns"]
        assert retry["entries"] == retry["events"] == []
        print(retry["code"])
    else:
        assert report["answer"] == expected
        print(report["answer"])

    assert "PRIVATE_BODY" not in json.dumps([requests, report])
    tool_requests = requests[1:] if stream else requests
    assert [request["path"] for request in tool_requests] == [f"/{mode}/v1/responses"] * (3 if stream else 2)
    bodies = [request["body"] for request in tool_requests]
    assert bodies[0]["input"] == prompt and "previous_response_id" not in bodies[0]
    catalogue = report["catalogue"]
    assert [item["name"] for item in catalogue] == ["inspect_file", "read_file", "discover_files", "search_text"]
    for request in tool_requests:
        body = request["body"]
        assert body["tools"] == catalogue[:1] and body["instructions"] == "Metadata only."
        assert body["stream"] is not direct
        selected = request["wire_bytes"]
        assert selected == len(json.dumps(body, ensure_ascii=False, allow_nan=False).encode())
        full = len(json.dumps(dict(body, tools=catalogue), ensure_ascii=False, allow_nan=False).encode())
        assert selected <= 1500 < full
        print(f"{mode}: {selected} bytes selected vs {full} full")
    assert bodies[1]["previous_response_id"] == "metadata"
    metadata, = bodies[1]["input"]
    assert metadata == events[1]["result"] and metadata["call_id"] == "meta-1"
    assert metadata["type"] == "function_call_output"
    assert json.loads(metadata["output"]) == {"kind": "file_metadata", "source": {
        "path": manifest.name, "revision": revision, "encoding": "utf-8",
        "bytes": manifest.stat().st_size, "characters": len(content.decode())}}
    if stream:
        assert bodies[2]["previous_response_id"] == "body"
        denied, = bodies[2]["input"]
        assert denied["call_id"] == "body-1" and error_code(denied) == "unknown_tool"
        assert events[-1]["handler_started"] is False and events[-1]["result"] == denied
    check_manifest_journal(state, report, bodies, mode)


def test_installed_selected_manifest_direct(tmp_path, run_installed, responses_server):
    exercise_selected_manifest(tmp_path, run_installed, responses_server, "direct")


def test_installed_selected_manifest_reopen_stream(tmp_path, run_installed, responses_server):
    exercise_selected_manifest(tmp_path, run_installed, responses_server, "stream")


def test_installed_selected_manifest_interrupted(tmp_path, run_installed, responses_server):
    exercise_selected_manifest(tmp_path, run_installed, responses_server, "lost")


@pytest.mark.parametrize("invalid", [
    -1, True, False, 1.0, float("inf"), float("nan"), [], {}, object(),
    "FAKE_PRIVATE_ARGUMENT_MARKER",
    {"FAKE_PRIVATE_KEY_MARKER": "FAKE_PRIVATE_IDENTITY_MARKER"},
])
def test_argument_byte_configuration_rejects_invalid_values_without_payloads(invalid, capsys, caplog):
    observations = []
    with pytest.raises(ValueError) as failure:
        ToolRegistry(max_argument_bytes=invalid, observe=observations.append)
    assert str(failure.value) == "max_argument_bytes must be a nonnegative integer or None"
    diagnostics = repr(failure.value) + "".join(traceback.format_exception(failure.value))
    captured = capsys.readouterr()
    diagnostics += captured.out + captured.err + caplog.text
    for marker in ("FAKE_PRIVATE_ARGUMENT_MARKER", "FAKE_PRIVATE_KEY_MARKER",
                   "FAKE_PRIVATE_IDENTITY_MARKER"):
        assert marker not in diagnostics
    assert observations == []


@pytest.mark.parametrize("arguments,value", [
    ('{"value":""}', ""),
    ('{"value":"ASCII"}', "ASCII"),
    ('{"value":"\x7f\u0080\u07ff\u0800\uffff"}', "\x7f\u0080\u07ff\u0800\uffff"),
    ('{"value":"\U0001f642"}', "\U0001f642"),
    ('{"value":"e\u0301"}', "e\u0301"),
    (r'{"value":"\ud83d\ude42"}', "\U0001f642"),
    (r'{"value":"\u0061"}', "a"),
    (r'{"value":"\\u0061"}', r"\u0061"),
    (' \t\r\n{"value":"a"} \n', "a"),
])
@pytest.mark.parametrize("shortfall", [0, 1], ids=["exact-fit", "one-byte-over"])
def test_argument_byte_allowance_charges_original_text_and_preserves_facts(arguments, value, shortfall):
    effects, observations = [], []
    allowance = len(arguments.encode("utf-8")) - shortfall
    registry = ToolRegistry(max_argument_bytes=allowance, observe=observations.append)
    registry.register("collect", "Collect", {"type": "object"},
                      lambda **kwargs: effects.append(kwargs))
    proposal = call("original", "collect", arguments)
    original = deepcopy(proposal)
    result = registry.dispatch(proposal)
    if shortfall:
        assert result == invalid_arguments_output("original")
        assert effects == []
        terminal = "failed"
    else:
        assert result == {"type": "function_call_output", "call_id": "original", "output": "null"}
        assert effects == [{"value": value}]
        terminal = "completed"
    assert proposal == original
    assert observations == [
        {"phase": "attempted", "call": original},
        {"phase": terminal, "call": original, "result": result,
         "handler_started": not bool(shortfall)},
    ]
    retained = deepcopy(observations)
    before = deepcopy(effects)
    assert error_code(registry.dispatch(call("original", "collect", "{}"))) == "duplicate_call"
    assert effects == before
    assert observations == retained
    proposal["arguments"] = "edited draft"
    result["output"] = "edited result"
    observations[0]["call"]["arguments"] = "edited observation"
    assert observations[1] == retained[1]
    fresh = call("deliberate", "collect", "{}")
    fresh_result = registry.dispatch(fresh)
    assert fresh_result == {"type": "function_call_output", "call_id": "deliberate", "output": "null"}
    assert effects == before + [{}]
    assert observations[2:] == [
        {"phase": "attempted", "call": fresh},
        {"phase": "completed", "call": fresh, "result": fresh_result, "handler_started": True},
    ]


def test_actual_and_escaped_supplementary_scalars_have_different_byte_costs():
    actual = '{"value":"\U0001f642"}'
    escaped = r'{"value":"\ud83d\ude42"}'
    assert len(actual.encode("utf-8")) == 16
    assert len(escaped.encode("utf-8")) == 24
    effects, observations = [], []
    registry = ToolRegistry(max_argument_bytes=16, observe=observations.append)
    registry.register("collect", "Collect", {"type": "object"},
                      lambda value: effects.append(value))
    assert registry.dispatch(call("escaped", "collect", escaped)) == invalid_arguments_output("escaped")
    assert effects == []
    assert json.loads(registry.dispatch(call("actual", "collect", actual))["output"]) is None
    assert effects == ["\U0001f642"]
    assert [(event["phase"], event.get("handler_started")) for event in observations] == [
        ("attempted", None), ("failed", False), ("attempted", None), ("completed", True),
    ]


@pytest.mark.parametrize("configuration", [{}, {"max_argument_bytes": None}], ids=["default", "none"])
def test_unbounded_argument_text_preserves_large_whitespace_and_string_payloads(configuration):
    value = "\U0001f642" * 65537
    arguments = " " * 65537 + '{"value":"' + value + '"}'
    effects, observations = [], []
    registry = ToolRegistry(**configuration, observe=observations.append)
    registry.register("collect", "Collect", {"type": "object"},
                      lambda value: effects.append(value))
    proposal = call(name="collect", arguments=arguments)
    result = registry.dispatch(proposal)
    assert result == {"type": "function_call_output", "call_id": "call-1", "output": "null"}
    assert effects == [value]
    assert observations == [
        {"phase": "attempted", "call": proposal},
        {"phase": "completed", "call": proposal, "result": result, "handler_started": True},
    ]


@pytest.mark.parametrize("arguments", [
    "", "{", "  ", '{"value":}', '{"value":"\ud800"}', '{"\udfff":"value"}',
    '{"value":"\ud800\udc00"}',
])
def test_byte_admission_keeps_empty_malformed_and_raw_surrogate_arguments_invalid(arguments):
    effects, observations = [], []
    # surrogatepass is only an independent test allowance; admission must be strict.
    allowance = max(2, len(arguments.encode("utf-8", errors="surrogatepass")))
    registry = ToolRegistry(max_argument_bytes=allowance, observe=observations.append)
    registry.register("collect", "Collect", {"type": "object"},
                      lambda **kwargs: effects.append(kwargs))
    proposal = call("rejected", "collect", arguments)
    result = registry.dispatch(proposal)
    assert result == invalid_arguments_output("rejected")
    assert effects == []
    assert observations == [
        {"phase": "attempted", "call": proposal},
        {"phase": "failed", "call": proposal, "result": result, "handler_started": False},
    ]
    retained = deepcopy(observations)
    assert error_code(registry.dispatch(call("rejected", "collect", "{}"))) == "duplicate_call"
    assert observations == retained
    assert effects == []
    assert json.loads(registry.dispatch(call("fresh", "collect", "{}"))["output"]) is None
    assert effects == [{}]


@pytest.mark.parametrize("arguments", ["", "{}", " " * 1000])
def test_zero_argument_byte_allowance_rejects_without_effects_or_replay(arguments):
    effects, observations = [], []
    registry = ToolRegistry(max_argument_bytes=0, observe=observations.append)
    registry.register("collect", "Collect", {"type": "object"},
                      lambda **kwargs: effects.append(kwargs))
    proposal = call(name="collect", arguments=arguments)
    result = registry.dispatch(proposal)
    assert result == invalid_arguments_output("call-1")
    assert observations == [
        {"phase": "attempted", "call": proposal},
        {"phase": "failed", "call": proposal, "result": result, "handler_started": False},
    ]
    retained = deepcopy(observations)
    assert error_code(registry.dispatch(proposal)) == "duplicate_call"
    assert observations == retained
    assert effects == []


@pytest.mark.parametrize("arguments", [
    " " * 50 + "{}", '{"value":"' + "\U0001f642" * 20 + '"}',
    '{"value":"\ud800"}', None, {},
])
def test_rejected_byte_admission_never_enters_json_decoder(arguments, monkeypatch):
    effects, observations, decodes = [], [], []
    registry = ToolRegistry(max_argument_bytes=32, observe=observations.append)
    registry.register("collect", "Collect", {"type": "object"},
                      lambda **kwargs: effects.append(kwargs))

    def forbidden_decoder(*args, **kwargs):
        decodes.append(True)
        raise AssertionError("decoder must not receive rejected text")

    proposal = call(name="collect", arguments=arguments)
    with monkeypatch.context() as patch:
        patch.setattr("plaino.tools.json.loads", forbidden_decoder)
        result = registry.dispatch(proposal)
    assert result == invalid_arguments_output("call-1")
    assert decodes == effects == []
    assert observations == [
        {"phase": "attempted", "call": proposal},
        {"phase": "failed", "call": proposal, "result": result, "handler_started": False},
    ]
    retained = deepcopy(observations)
    assert error_code(registry.dispatch(proposal)) == "duplicate_call"
    assert observations == retained
    assert effects == []
    assert registry.dispatch(call("fresh", "collect", "{}")) == {
        "type": "function_call_output", "call_id": "fresh", "output": "null",
    }
    assert effects == [{}]


@pytest.mark.parametrize("name,code", [(None, "invalid_call"), ([], "invalid_call"),
                                       ("bad name", "invalid_call"), ("absent", "unknown_tool")])
def test_name_and_duplicate_precedence_survives_zero_byte_allowance(name, code):
    effects, observations = [], []
    registry = ToolRegistry(max_argument_bytes=0, observe=observations.append)
    registry.register("collect", "Collect", {"type": "object"},
                      lambda **kwargs: effects.append(kwargs))
    proposal = call(name=name, arguments=None)
    result = registry.dispatch(proposal)
    assert error_code(result) == code
    assert observations == [
        {"phase": "attempted", "call": proposal},
        {"phase": "failed", "call": proposal, "result": result, "handler_started": False},
    ]
    retained = deepcopy(observations)
    assert error_code(registry.dispatch(call(name="collect", arguments="{}"))) == "duplicate_call"
    assert observations == retained
    assert effects == []


@pytest.mark.parametrize("phase", ["attempted", "failed"])
def test_observer_failure_precedence_survives_argument_byte_rejection(phase):
    effects, observations = [], []

    def observe(event):
        observations.append(event)
        if event["phase"] == phase:
            raise OSError("observer unavailable")

    registry = ToolRegistry(max_argument_bytes=2, observe=observe)
    registry.register("collect", "Collect", {"type": "object"},
                      lambda **kwargs: effects.append(kwargs))
    proposal = call(name="collect", arguments=" {} ")
    with pytest.raises(ObservationError) as failure:
        registry.dispatch(proposal)
    assert failure.value.observation == observations[-1]
    assert failure.value.observation["phase"] == phase
    assert isinstance(failure.value.__cause__, OSError)
    expected = [{"phase": "attempted", "call": proposal}]
    if phase == "failed":
        expected.append({"phase": "failed", "call": proposal,
                         "result": invalid_arguments_output("call-1"), "handler_started": False})
    assert observations == expected
    retained = deepcopy(observations)
    assert error_code(registry.dispatch(proposal)) == "duplicate_call"
    assert observations == retained
    assert effects == []


def test_argument_admission_diagnostics_do_not_disclose_private_payloads(capsys, caplog):
    markers = ("FAKE_PRIVATE_ARGUMENT_MARKER", "FAKE_PRIVATE_KEY_MARKER",
               "FAKE_PRIVATE_IDENTITY_MARKER")
    arguments = json.dumps({markers[1]: [markers[0], markers[2]]})
    effects, observations = [], []
    registry = ToolRegistry(max_argument_bytes=2, observe=observations.append)
    registry.register("collect", "Collect", {"type": "object"},
                      lambda **kwargs: effects.append(kwargs))
    proposal = call(name="collect", arguments=arguments)
    result = registry.dispatch(proposal)
    assert result == invalid_arguments_output("call-1")
    captured = capsys.readouterr()
    diagnostics = str(result) + repr(result) + captured.out + captured.err + caplog.text
    assert all(marker not in diagnostics for marker in markers)
    assert observations == [
        {"phase": "attempted", "call": proposal},
        {"phase": "failed", "call": proposal, "result": result, "handler_started": False},
    ]
    assert effects == []


def test_argument_byte_admission_has_bounded_allocation_in_isolated_process(tmp_path):
    script = r'''
import json
from pathlib import Path
import sys
import tracemalloc
sys.path.insert(0, sys.argv[1])
from plaino.tools import ToolRegistry
assert Path(sys.modules["plaino.tools"].__file__).resolve() == Path(sys.argv[2])

effects, observations = [], []
arguments = '{"value":"' + "\U0001f642" * 2000000 + '"}'
registry = ToolRegistry(max_argument_bytes=len(arguments), observe=observations.append)
registry.register("collect", "Collect", {"type": "object"},
                  lambda **kwargs: effects.append(kwargs))
proposal = {"call_id": "large", "name": "collect", "arguments": arguments}
expected = {"type": "function_call_output", "call_id": "large", "output":
    '{"error":{"code":"invalid_arguments","message":"Arguments must be finite JSON matching the schema and handler signature."}}'}
tracemalloc.start()
result = registry.dispatch(proposal)
_, peak = tracemalloc.get_traced_memory()
tracemalloc.stop()
assert result == expected
assert effects == []
assert proposal["arguments"] == arguments
assert observations == [
    {"phase": "attempted", "call": proposal},
    {"phase": "failed", "call": proposal, "result": expected, "handler_started": False},
]
assert all(event["call"]["arguments"] == arguments for event in observations)
assert peak < 512 * 1024, peak
retained = list(observations)
duplicate = registry.dispatch(proposal)
assert json.loads(duplicate["output"])["error"]["code"] == "duplicate_call"
assert observations == retained
assert effects == []
assert registry.dispatch({"call_id": "fresh", "name": "collect", "arguments": "{}"}) == {
    "type": "function_call_output", "call_id": "fresh", "output": "null",
}
assert effects == [{}]
print(json.dumps({"peak_additional_bytes": peak}))
'''
    completed = subprocess.run(
        [sys.executable, "-I", "-c", script,
         str(Path(plaino.tools.__file__).resolve().parents[1]),
         str(Path(plaino.tools.__file__).resolve())],
        cwd=tmp_path, capture_output=True, text=True, timeout=60,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert completed.stderr == ""
    assert json.loads(completed.stdout)["peak_additional_bytes"] < 512 * 1024


def test_oversized_tool_arguments_continue_through_real_turn_runner():
    effects = []
    observations, store = ToolObservations(), MemoryTurnStore()
    registry = ToolRegistry(max_argument_bytes=2, observe=observations)
    registry.register("collect", "Collect", {"type": "object"},
                      lambda **kwargs: effects.append(kwargs))
    oversized = {"type": "function_call", **call("large", "collect", '{"value":"too large"}')}
    answer = {"type": "message", "role": "assistant", "content": [
        {"type": "output_text", "text": "No collection was performed."},
    ]}

    class DictionaryClient:
        def __init__(self):
            self.requests = []
            self.responses = iter([
                {"id": "r1", "status": "completed", "output": [oversized]},
                {"id": "r2", "status": "completed", "output": [answer]},
            ])

        def create(self, payload):
            self.requests.append(deepcopy(payload))
            return next(self.responses)

    client = DictionaryClient()
    result = TurnRunner(client, registry, store, tool_observations=observations).run(
        "collection", "Collect the proposed value")
    assert len(client.requests) == 2
    assert client.requests[1]["input"] == [invalid_arguments_output("large")]
    assert result.output == (oversized, answer)
    assert result.messages[-1] == {"role": "assistant", "content": "No collection was performed."}
    assert result.telemetry["status"] == "completed"
    assert result.telemetry["tool_calls"] == 1
    assert effects == []
    captured = {key: oversized[key] for key in ("call_id", "name", "arguments")}
    assert observations.events() == [
        {"phase": "attempted", "call": captured},
        {"phase": "failed", "call": captured, "result": invalid_arguments_output("large"),
         "handler_started": False},
    ]
    assert [event["type"] for event in store.events("collection")] == [
        "proposal", "attempt", "observation", "attempt", "observation",
        "attempt", "observation", "published",
    ]


def test_proposal_and_specification_do_not_execute_and_explicit_dispatch_is_correlated():
    effects = []
    observations = []
    registry = ToolRegistry(observe=observations.append)

    def increment(amount):
        assert observations[-1]["phase"] == "attempted"
        effects.append(amount)
        return {"total": sum(effects), "label": "caf\u00e9"}

    schema = parameters()
    registry.register("increment", "Increment the counter", schema, increment)
    proposal = call()
    assert registry.specifications() == [{
        "type": "function", "name": "increment", "description": "Increment the counter",
        "parameters": parameters(), "strict": False,
    }]
    assert effects == observations == []
    schema["properties"]["amount"]["type"] = "string"
    view = registry.specifications()
    view[0]["parameters"]["required"].clear()
    result = registry.dispatch(proposal)
    assert result == {
        "type": "function_call_output", "call_id": "call-1",
        "output": '{"total":2,"label":"caf\\u00e9"}',
    }
    assert effects == [2]
    assert [event["phase"] for event in observations] == ["attempted", "completed"]
    assert observations[0]["call"] == proposal
    assert observations[1]["result"] == result
    result["output"] = "changed by caller"
    proposal["arguments"] = "changed draft"
    assert json.loads(observations[1]["result"]["output"])["total"] == 2
    assert observations[0]["call"]["arguments"] == '{"amount":2}'


@pytest.mark.parametrize("name,description,handler", [
    ("", "description", lambda: None), ("with space", "description", lambda: None),
    ("x" * 65, "description", lambda: None), ("caf\u00e9", "description", lambda: None),
    (None, "description", lambda: None), ("valid", " ", lambda: None),
    ("valid", None, lambda: None), ("valid", "description", 42),
])
def test_invalid_definitions_are_not_published(name, description, handler):
    registry = ToolRegistry()
    with pytest.raises((ValueError, TypeError)):
        registry.register(name, description, parameters(), handler)
    assert registry.specifications() == []


@pytest.mark.parametrize("schema", [
    None, {}, {"type": "array", "items": {"type": "integer"}},
    {"type": "object", "properties": []},
    {"type": "object", "required": ["missing"]},
    {"type": "object", "required": [[], []]},
    {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a", "a"]},
    {"type": "object", "additionalProperties": {"type": "string"}},
    {"type": "object", "$ref": "unimplemented"},
    {"type": "object", "properties": {"a": {"type": ["string", "null"]}}},
    {"type": "object", "properties": {"a": {"type": "array"}}},
    {"type": "object", "properties": {"a": {"type": "string", "enum": []}}},
    {"type": "object", "properties": {"a": {"type": "string", "enum": [1]}}},
    {"type": "object", "description": 1},
    {"type": "object", "properties": {1: {"type": "string"}}},
])
def test_invalid_or_unsupported_schemas_fail_at_registration(schema):
    registry = ToolRegistry()
    with pytest.raises(ValueError, match="invalid parameters"):
        registry.register("invalid", "Invalid schema", schema, lambda **kwargs: None)
    assert registry.specifications() == []


def test_duplicate_registration_cannot_replace_the_original_handler():
    registry = ToolRegistry()
    registry.register("increment", "Original", parameters(), lambda amount: "original")
    with pytest.raises(ValueError, match="already registered"):
        registry.register("increment", "Replacement", parameters(), lambda amount: "replacement")
    assert json.loads(registry.dispatch(call())["output"]) == "original"


@pytest.mark.parametrize("surrogate", ["\ud800", "\udbff", "\udc00", "\udfff", "\ud800\udc00"])
@pytest.mark.parametrize("field", [
    "tool_description", "schema_description", "property_name", "required_name",
    "nested_description", "enum_value", "enum_key", "schema_keyword",
])
def test_non_scalar_definitions_reject_the_whole_batch_with_safe_diagnostics(surrogate, field):
    marker = "FAKE_PRIVATE_SCHEMA_MARKER"
    text = marker + surrogate
    variants = {
        "tool_description": {"type": "object"},
        "schema_description": {"type": "object", "description": text},
        "property_name": {"type": "object", "properties": {text: {"type": "string"}}},
        "required_name": {"type": "object", "required": [text]},
        "nested_description": {"type": "object", "properties": {
            "items": {"type": "array", "items": {"type": "string", "description": text}},
        }},
        "enum_value": {"type": "object", "enum": [{"nested": [{"value": text}]}]},
        "enum_key": {"type": "object", "enum": [{"nested": [{text: "value"}]}]},
        "schema_keyword": {"type": "object", text: "value"},
    }
    schema = variants[field]
    original = deepcopy(schema)
    effects = []
    registry = ToolRegistry()
    registry.register("existing", "Existing", parameters(), lambda amount: "original")
    before = registry.specifications()
    description = text if field == "tool_description" else "Invalid definition"
    with pytest.raises(ValueError) as failure:
        registry.register_many([
            ("first", "First", parameters(), lambda amount: effects.append(amount)),
            ("second", description, schema, lambda **kwargs: effects.append(kwargs)),
        ])
    expected = "strings must contain only Unicode scalar values"
    if field != "tool_description":
        expected = "invalid parameters: " + expected
    assert str(failure.value) == expected
    diagnostic = "".join(traceback.format_exception(failure.value))
    assert marker not in diagnostic
    assert text not in diagnostic
    assert repr(schema) not in diagnostic
    assert schema == original
    assert registry.specifications() == before
    assert effects == []
    assert error_code(registry.dispatch(call("absent", "first"))) == "unknown_tool"
    assert json.loads(registry.dispatch(call(name="existing"))["output"]) == "original"


def test_batch_registration_preserves_order_and_detaches_schemas_without_execution():
    effects = []
    registry = ToolRegistry()
    registry.register("existing", "Existing", parameters(), lambda amount: amount)
    schema = parameters()
    assert registry.register_many([
        ("first", "First", schema, lambda amount: effects.append(amount)),
        ("second", "Second", parameters(), lambda amount: amount * 2),
    ]) is None
    schema["properties"]["amount"]["type"] = "string"
    specs = registry.specifications()
    assert [spec["name"] for spec in specs] == ["existing", "first", "second"]
    specs[1]["parameters"]["required"].clear()
    assert effects == []
    assert error_code(registry.dispatch(call("missing", "first", "{}"))) == "invalid_arguments"
    assert json.loads(registry.dispatch(call("execute", "first"))["output"]) is None
    assert effects == [2]
    assert json.loads(registry.dispatch(call("second", "second"))["output"]) == 4


@pytest.mark.parametrize("invalid", [
    ("bad name", "Invalid", parameters(), lambda amount: amount),
    ("second", " ", parameters(), lambda amount: amount),
    ("second", "Invalid schema", {"type": "object", "$ref": "unsupported"}, lambda: None),
    ("second", "Invalid handler", parameters(), None),
    ("second", "Uninspectable handler", parameters(), int),
    ("first", "Duplicate in batch", parameters(), lambda amount: amount),
    ("existing", "Existing name", parameters(), lambda amount: "replacement"),
])
def test_failed_batch_preserves_all_existing_definitions_and_handlers(invalid):
    registry = ToolRegistry()
    registry.register("existing", "Existing", parameters(), lambda amount: "original")
    before = registry.specifications()
    with pytest.raises((ValueError, TypeError)):
        registry.register_many([
            ("first", "First", parameters(), lambda amount: amount), invalid,
        ])
    assert registry.specifications() == before
    assert json.loads(registry.dispatch(call(name="existing"))["output"]) == "original"
    assert error_code(registry.dispatch(call("absent", "first"))) == "unknown_tool"


def test_batch_iteration_failure_does_not_publish_earlier_definitions():
    registry = ToolRegistry()

    def definitions():
        yield "first", "First", parameters(), lambda amount: amount
        raise RuntimeError("definition source failed")

    with pytest.raises(RuntimeError, match="definition source failed"):
        registry.register_many(definitions())
    assert registry.specifications() == []
    registry.register_many([])
    assert registry.specifications() == []


def test_competing_single_registration_wins_without_partial_batch_publication():
    registry = ToolRegistry()
    preparing, release = Event(), Event()

    def definitions():
        yield "first", "First", parameters(), lambda amount: amount
        preparing.set()
        assert release.wait(5), "test did not release batch preparation"
        yield "second", "Second", parameters(), lambda amount: "batch"

    with ThreadPoolExecutor(max_workers=1) as executor:
        batch = executor.submit(registry.register_many, definitions())
        try:
            assert preparing.wait(5), "batch preparation did not start"
            assert registry.specifications() == []
            registry.register("second", "Competing", parameters(), lambda amount: "single")
            before = registry.specifications()
        finally:
            release.set()
        with pytest.raises(ValueError, match="already registered"):
            batch.result(timeout=5)
    assert registry.specifications() == before
    assert json.loads(registry.dispatch(call(name="second"))["output"]) == "single"
    assert error_code(registry.dispatch(call("absent", "first"))) == "unknown_tool"


@pytest.mark.parametrize("arguments", [
    None, {}, "", "{", "null", "[]", "2", '"text"',
    '{"amount":true}', '{"amount":2.0}', '{"amount":"2"}', '{}',
    '{"amount":2,"extra":3}', '{"amount":2,"amount":3}',
    '{"amount":NaN}', '{"amount":Infinity}', '{"amount":1e999}',
])
def test_invalid_arguments_retain_failure_without_effect_or_replay(arguments):
    effects = []
    observations = []
    registry = ToolRegistry(observe=observations.append)
    registry.register("increment", "Increment", parameters(), lambda amount: effects.append(amount))
    result = registry.dispatch(call(arguments=arguments))
    assert result["call_id"] == "call-1"
    assert error_code(result) == "invalid_arguments"
    assert effects == []
    assert [event["phase"] for event in observations] == ["attempted", "failed"]
    assert observations[-1]["handler_started"] is False
    assert observations[-1]["result"] == result
    assert error_code(registry.dispatch(call())) == "duplicate_call"
    assert effects == []
    assert len(observations) == 2


@pytest.mark.parametrize("bad_call,error", [
    (None, TypeError), ([], TypeError), ({}, ValueError),
    ({"call_id": None}, ValueError), ({"call_id": " "}, ValueError),
    ({"call_id": 1}, ValueError),
])
def test_uncorrelatable_calls_raise_before_observation(bad_call, error):
    observations = []
    registry = ToolRegistry(observe=observations.append)
    with pytest.raises(error):
        registry.dispatch(bad_call)
    assert observations == []


@pytest.mark.parametrize("surrogate", ["\ud800", "\udbff", "\udc00", "\udfff", "\ud800\udc00"])
def test_non_scalar_call_id_is_rejected_before_identity_reservation_or_observation(surrogate):
    identities_hashed = []

    class Identity(str):
        def __hash__(self):
            identities_hashed.append(self)
            return super().__hash__()

    marker = "FAKE_PRIVATE_IDENTITY_MARKER"
    identity = Identity(marker + surrogate)
    effects, observations = [], []
    registry = ToolRegistry(observe=observations.append)
    registry.register("increment", "Increment", parameters(), lambda amount: effects.append(amount))
    proposal = call(identity)
    for _ in range(2):
        with pytest.raises(ValueError) as failure:
            registry.dispatch(proposal)
        assert str(failure.value) == "strings must contain only Unicode scalar values"
        diagnostic = "".join(traceback.format_exception(failure.value))
        assert marker not in diagnostic
        assert identity not in diagnostic
    assert identities_hashed == []
    assert effects == observations == []
    assert proposal == call(identity)
    assert json.loads(registry.dispatch(call())["output"]) is None
    assert effects == [2]


@pytest.mark.parametrize("surrogate", [
    r"\ud800", r"\udbff", r"\udc00", r"\udfff", "\ud800", "\udfff",
])
@pytest.mark.parametrize("template", [
    '{"outer":[{"value":"%s"}]}',
    '{"outer":[{"%s":"value"}]}',
    '{"outer":["%s"]}',
])
def test_standalone_non_scalar_arguments_fail_without_handler_entry(surrogate, template):
    effects, observations = [], []
    registry = ToolRegistry(observe=observations.append)
    registry.register("collect", "Collect", {"type": "object"},
                      lambda **kwargs: effects.append(kwargs))
    arguments = template % surrogate
    proposal = call(name="collect", arguments=arguments)
    original = deepcopy(proposal)
    result = registry.dispatch(proposal)
    assert result["call_id"] == proposal["call_id"]
    assert error_code(result) == "invalid_arguments"
    assert effects == []
    assert observations == [
        {"phase": "attempted", "call": original},
        {"phase": "failed", "call": original, "result": result, "handler_started": False},
    ]
    assert proposal == original
    assert error_code(registry.dispatch(proposal)) == "duplicate_call"
    assert effects == []
    assert len(observations) == 2
    observations[0]["call"]["arguments"] = "observer mutation"
    proposal["arguments"] = "caller mutation"
    result["output"] = "caller mutation"
    assert observations[1]["call"]["arguments"] == arguments
    assert error_code(observations[1]["result"]) == "invalid_arguments"


@pytest.mark.parametrize("name,code", [(None, "invalid_call"), ([], "invalid_call"),
                                       ("bad name", "invalid_call"), ("absent", "unknown_tool")])
def test_unknown_or_invalid_names_have_correlated_retained_errors(name, code):
    observations = []
    registry = ToolRegistry(observe=observations.append)
    result = registry.dispatch(call(name=name))
    assert result["call_id"] == "call-1"
    assert error_code(result) == code
    assert observations[-1]["result"] == result
    registry.register("increment", "Increment", parameters(), lambda amount: amount)
    assert error_code(registry.dispatch(call())) == "duplicate_call"


def test_nested_schema_optional_arguments_and_provider_metadata():
    registry = ToolRegistry()
    registry.register("collect", "Collect labels", {
        "type": "object", "properties": {
            "labels": {"type": "array", "items": {"type": "string", "enum": ["a", "b"]}},
            "options": {"type": "object", "properties": {"enabled": {"type": "boolean"}},
                        "required": ["enabled"], "additionalProperties": False},
        }, "required": ["labels"], "additionalProperties": False,
    }, lambda labels, options=None: {"labels": labels, "options": options})
    proposed = call("collect-1", "collect", '{"labels":["a","b"]}')
    proposed.update(type="function_call", id="provider-item-id", status="completed")
    assert json.loads(registry.dispatch(proposed)["output"]) == {"labels": ["a", "b"], "options": None}
    for index, arguments in enumerate([
        '{"labels":["c"]}', '{"labels":[1]}',
        '{"labels":[],"options":{}}', '{"labels":[],"options":{"enabled":1}}',
    ]):
        assert error_code(registry.dispatch(call(str(index), "collect", arguments))) == "invalid_arguments"


def test_signature_mismatch_is_rejected_before_handler_entry():
    effects = []
    registry = ToolRegistry()
    registry.register("increment", "Increment", parameters(), lambda: effects.append(1))
    assert error_code(registry.dispatch(call())) == "invalid_arguments"
    assert effects == []


def test_handler_failure_preserves_effect_and_error_without_automatic_retry():
    effects = []
    observations = []
    registry = ToolRegistry(observe=observations.append)

    def fail(amount):
        effects.append(amount)
        raise OSError("private exception details")

    registry.register("increment", "Increment", parameters(), fail)
    result = registry.dispatch(call())
    assert error_code(result) == "handler_error"
    assert json.loads(result["output"])["error"]["exception_type"] == "OSError"
    assert "private exception details" not in json.dumps(observations)
    assert observations[-1]["handler_started"] is True
    assert observations[-1]["result"] == result
    assert error_code(registry.dispatch(call())) == "duplicate_call"
    assert effects == [2]
    assert len(observations) == 2
    assert error_code(registry.dispatch(call("deliberate-repeat"))) == "handler_error"
    assert effects == [2, 2]


@pytest.mark.parametrize("value", [object(), (1, 2), {1: "coerced key"}, {"nested": float("nan")},
                                  float("inf"), {1, 2}])
def test_invalid_results_retain_failure_after_the_effect(value):
    effects = []
    observations = []
    registry = ToolRegistry(observe=observations.append)

    def increment(amount):
        effects.append(amount)
        return value

    registry.register("increment", "Increment", parameters(), increment)
    result = registry.dispatch(call())
    assert error_code(result) == "invalid_result"
    assert observations[-1]["result"] == result
    assert observations[-1]["handler_started"] is True
    assert error_code(registry.dispatch(call())) == "duplicate_call"
    assert effects == [2]


def test_cyclic_result_is_a_retained_failure():
    value = []
    value.append(value)
    registry = ToolRegistry()
    registry.register("increment", "Increment", parameters(), lambda amount: value)
    assert error_code(registry.dispatch(call())) == "invalid_result"


def list_chain(count, leaf):
    for _ in range(count):
        leaf = [leaf]
    return leaf


@pytest.mark.parametrize("boundary", ["arguments", "result"])
@pytest.mark.parametrize("excess", [False, True], ids=["exact-limit", "one-excess"])
@pytest.mark.parametrize("shape", [
    "null-nodes", "empty-list-nodes", "empty-object-nodes", "key-nodes",
    "scalar-depth", "empty-list-depth", "empty-object-depth", "key-depth",
])
def test_dispatch_json_structural_limits_charge_every_occurrence(boundary, excess, shape):
    if shape.endswith("nodes"):
        if shape == "key-nodes":
            # Root + payload key + object + 99997 key/value pairs + tail key,
            # tail list and one null = 3 + 199994 + 3 = 200000 nodes.
            entries = {str(index): None for index in range(99997)}
            entries["tail"] = [None] * (1 + excess)
            value = {"payload": entries}
        else:
            # Root + payload key + list + 199997 leaves = 200000 nodes.
            # Empty containers count even though they have no children.
            leaves = {"null-nodes": lambda: None, "empty-list-nodes": list,
                      "empty-object-nodes": dict}
            value = {"payload": [leaves[shape]() for _ in range(199997 + excess)]}
    else:
        if shape == "key-depth":
            # Payload starts at depth 1; the innermost dict is at depth 63,
            # and its key and scalar value are both at depth 64.
            leaf, wrappers = {"leaf": None}, 62
        else:
            leaf = {"scalar-depth": None, "empty-list-depth": [], "empty-object-depth": {}}[shape]
            # Scalar leaves and empty containers at depth 64 are both legal.
            wrappers = 63
        value = {"payload": list_chain(wrappers + excess, leaf)}
    original = deepcopy(value)
    effects, observations = [], []
    registry = ToolRegistry(observe=observations.append)

    def collect(**kwargs):
        effects.append("entered")
        return value if boundary == "result" else {"accepted": True}

    registry.register("collect", "Collect nested evidence", {"type": "object"}, collect)
    arguments = json.dumps(value) if boundary == "arguments" else "{}"
    proposal = call("FAKE_PRIVATE_STRUCTURAL_CALL", "collect", arguments)
    result = registry.dispatch(proposal)
    assert result["call_id"] == proposal["call_id"]
    started = boundary == "result" or not excess
    assert effects == (["entered"] if started else [])
    if excess:
        assert error_code(result) == ("invalid_arguments" if boundary == "arguments" else "invalid_result")
    else:
        assert json.loads(result["output"]) == (value if boundary == "result" else {"accepted": True})
    assert observations == [
        {"phase": "attempted", "call": proposal},
        {"phase": "failed" if excess else "completed", "call": proposal,
         "result": result, "handler_started": started},
    ]
    retained = deepcopy(observations)
    assert error_code(registry.dispatch(proposal)) == "duplicate_call"
    assert observations == retained
    assert effects == (["entered"] if started else [])
    assert value == original


@pytest.mark.parametrize("shape", ["nodes", "depth"])
@pytest.mark.parametrize("excess", [False, True], ids=["exact-limit", "one-excess"])
def test_parameter_schema_structural_limits_are_applied_to_the_whole_value(shape, excess):
    # Root, type key/value, enum key/list, enum object, payload key/list = 8
    # nodes. For depth, enum object is at 2, payload at 3, scalar leaf at 64.
    payload = [None] * (199992 + excess) if shape == "nodes" else list_chain(61 + excess, None)
    schema = {"type": "object", "enum": [{"payload": payload}]}
    original = deepcopy(schema)
    effects = []
    registry = ToolRegistry()
    if excess:
        with pytest.raises(ValueError) as failure:
            registry.register("collect", "Collect", schema, lambda **kwargs: effects.append(kwargs))
        category = "node count" if shape == "nodes" else "depth"
        assert str(failure.value) == "invalid parameters: JSON value exceeds maximum " + category
        assert registry.specifications() == []
    else:
        registry.register("collect", "Collect", schema, lambda **kwargs: effects.append(kwargs))
        assert registry.specifications()[0]["parameters"] == original
    assert effects == []
    assert schema == original


def rejected_json_graph(shape):
    """Build compact hostile graphs and retain their original adjacency, not an expansion."""
    marker = "FAKE_PRIVATE_RESULT_MARKER"
    containers = []
    if shape == "nodes":
        value = [None] * 200000 + [marker]
        containers.append(value)
        category = "JSON value exceeds maximum node count"
    elif shape in ("depth", "shared-binary"):
        value = marker
        count = 65 if shape == "depth" else 17
        for _ in range(count):
            value = [value] if shape == "depth" else [value, value]
            containers.append(value)
        # Seventeen binary containers expand to 2**18 - 1 = 262143 nodes.
        category = "JSON value exceeds maximum " + ("depth" if shape == "depth" else "node count")
    else:
        value = [marker] if shape == "list-cycle" else {"FAKE_PRIVATE_KEY": marker}
        containers.append(value)
        if shape == "list-cycle":
            value.append(value)
        elif shape == "dict-cycle":
            value["loop"] = value
        else:
            items = [value]
            value["loop"] = items
            containers.append(items)
        category = "JSON value contains a cycle"
    return value, [(container, container.copy()) for container in containers], category


def assert_graph_unchanged(saved):
    # Shallow snapshots retain original identities, including cycles and sharing.
    for container, before in saved:
        if type(container) is dict:
            assert list(container) == list(before)
            assert all(container[key] is before[key] for key in before)
        else:
            assert len(container) == len(before)
            assert all(actual is expected for actual, expected in zip(container, before))


def assert_payload_free_diagnostics(error, caplog, capsys, *extra):
    diagnostics = list(extra)
    if error is not None:
        diagnostics.extend(traceback.format_exception(error))
        while error is not None:
            diagnostics.extend((str(error), repr(error)))
            error = error.__cause__ or error.__context__
    captured = capsys.readouterr()
    diagnostics.extend((caplog.text, captured.out, captured.err))
    for marker in ("FAKE_PRIVATE_KEY", "FAKE_PRIVATE_SCHEMA_DESCRIPTION",
                   "FAKE_PRIVATE_STRUCTURAL_CALL", "FAKE_PRIVATE_RESULT_MARKER"):
        assert all(marker not in diagnostic for diagnostic in diagnostics)


def test_excess_arguments_fail_before_entry_and_preserve_detached_original_facts(caplog, capsys):
    arguments = json.dumps({"FAKE_PRIVATE_KEY": [None] * 199998})  # 200001 nodes
    effects, observations = [], []
    registry = ToolRegistry(observe=observations.append)

    def collect(**kwargs):
        effects.append(kwargs)
        return {"nested": [kwargs, []]}

    registry.register("collect", "FAKE_PRIVATE_SCHEMA_DESCRIPTION", {"type": "object"}, collect)
    proposal = call("FAKE_PRIVATE_STRUCTURAL_CALL", "collect", arguments)
    result = registry.dispatch(proposal)
    assert result["call_id"] == proposal["call_id"]
    assert error_code(result) == "invalid_arguments"
    assert effects == []
    assert observations == [
        {"phase": "attempted", "call": proposal},
        {"phase": "failed", "call": proposal, "result": result, "handler_started": False},
    ]
    assert_payload_free_diagnostics(None, caplog, capsys, result["output"], repr(result["output"]))
    retained = deepcopy(observations)
    assert error_code(registry.dispatch(call(proposal["call_id"], "collect", "{}"))) == "duplicate_call"
    assert effects == []
    assert observations == retained
    accepted = registry.dispatch(call("fresh-valid", "collect", '{"items":[{"ok":true}]}'))
    assert json.loads(accepted["output"]) == {"nested": [{"items": [{"ok": True}]}, []]}
    assert effects == [{"items": [{"ok": True}]}]
    assert observations[:2] == retained
    proposal["arguments"] = "caller mutation"
    result["output"] = "caller mutation"
    observations[0]["call"]["arguments"] = "observer mutation"
    assert observations[1] == retained[1]


@pytest.mark.parametrize("first,second", [("depth", "nodes"), ("nodes", "dict-cycle"),
                                          ("dict-cycle", "depth")])
def test_registration_reports_the_first_structural_failure(first, second):
    early, saved, category = rejected_json_graph(first)
    late, later_saved, _ = rejected_json_graph(second)
    registry = ToolRegistry()
    schema = {"type": "object", "enum": [{"first": early, "second": late}]}
    with pytest.raises(ValueError) as failure:
        registry.register("collect", "Collect", schema, lambda **kwargs: kwargs)
    assert str(failure.value) == "invalid parameters: " + category
    assert registry.specifications() == []
    assert_graph_unchanged(saved + later_saved)


@pytest.mark.parametrize("position", [0, 1, 2], ids=["first", "middle", "last"])
@pytest.mark.parametrize("shape", ["nodes", "depth", "shared-binary", "dict-cycle", "list-cycle", "mixed-cycle"])
def test_structural_parameter_rejection_keeps_mixed_batches_atomic_and_diagnostics_safe(
    shape, position, caplog, capsys,
):
    value, saved, category = rejected_json_graph(shape)
    # An object enum with undeclared properties is supported; structure alone
    # rejects this otherwise valid schema, including the shared binary graph.
    schema = {"type": "object", "description": "FAKE_PRIVATE_SCHEMA_DESCRIPTION",
              "enum": [{"FAKE_PRIVATE_KEY": value}]}
    saved.extend((container, container.copy()) for container in (schema, schema["enum"], schema["enum"][0]))
    effects, observations = [], []
    registry = ToolRegistry(observe=observations.append)

    def existing(amount):
        effects.append(("existing", amount))
        return "original"

    def new(**kwargs):
        effects.append(("new", kwargs))
        return kwargs

    registry.register("existing", "Existing", parameters(), existing)
    before = registry.specifications()
    definitions = [("first", "First", {"type": "object"}, new),
                   ("second", "Second", {"type": "object"}, new)]
    definitions.insert(position, ("rejected", "FAKE_PRIVATE_SCHEMA_DESCRIPTION", schema, new))
    with pytest.raises(ValueError) as failure:
        registry.register_many(definitions)
    assert str(failure.value) == "invalid parameters: " + category
    assert_payload_free_diagnostics(failure.value, caplog, capsys)
    assert registry.specifications() == before
    assert effects == observations == []
    assert_graph_unchanged(saved)
    assert json.loads(registry.dispatch(call("existing-fresh", "existing"))["output"]) == "original"
    registry.register("first", "Deliberate valid registration", {"type": "object"}, new)
    assert json.loads(registry.dispatch(call("new-fresh", "first", '{"nested":[{},[]]}'))["output"]) == {
        "nested": [{}, []],
    }
    assert effects == [("existing", 2), ("new", {"nested": [{}, []]})]


@pytest.mark.parametrize("shape", ["nodes", "depth", "shared-binary", "dict-cycle", "list-cycle", "mixed-cycle"])
def test_structural_result_rejection_retains_effect_and_detached_facts_without_retry(shape, caplog, capsys):
    value, saved, _ = rejected_json_graph(shape)
    effects, observations = [], []
    registry = ToolRegistry(observe=observations.append)

    def increment(amount):
        effects.append(amount)
        return value

    registry.register("increment", "FAKE_PRIVATE_SCHEMA_DESCRIPTION", parameters(), increment)
    proposal = call("FAKE_PRIVATE_STRUCTURAL_CALL")
    result = registry.dispatch(proposal)
    assert result["call_id"] == proposal["call_id"]
    assert error_code(result) == "invalid_result"
    assert effects == [2]
    assert observations == [
        {"phase": "attempted", "call": proposal},
        {"phase": "failed", "call": proposal, "result": result, "handler_started": True},
    ]
    assert_payload_free_diagnostics(None, caplog, capsys, result["output"], repr(result["output"]))
    assert_graph_unchanged(saved)
    retained = deepcopy(observations)
    assert error_code(registry.dispatch(call(proposal["call_id"], arguments='{"amount":9}'))) == "duplicate_call"
    assert effects == [2]
    assert observations == retained
    # A later valid result and fresh identity do not alter the earlier facts.
    value = {"nested": [{}, [], {"ok": True}]}
    assert json.loads(registry.dispatch(call("deliberate-fresh", arguments='{"amount":3}'))["output"]) == value
    assert effects == [2, 3]
    assert observations[:2] == retained
    proposal["arguments"] = "caller mutation"
    result["output"] = "caller mutation"
    observations[0]["call"]["arguments"] = "observer mutation"
    assert observations[1] == retained[1]


def test_small_shared_subtrees_expand_into_equal_independent_json_occurrences():
    shared = [{"value": "kept"}, []]
    value = {"left": shared, "right": shared}
    schema = {"type": "object", "enum": [value]}
    effects = []
    registry = ToolRegistry()

    def echo(**kwargs):
        effects.append(kwargs)
        return value

    registry.register("echo", "Echo shared evidence", schema, echo)
    specification = registry.specifications()[0]["parameters"]
    expected = {"left": [{"value": "kept"}, []], "right": [{"value": "kept"}, []]}
    assert specification == {"type": "object", "enum": [expected]}
    assert specification["enum"][0]["left"] is not specification["enum"][0]["right"]
    output = registry.dispatch(call(name="echo", arguments=json.dumps(expected)))
    decoded = json.loads(output["output"])
    assert decoded == expected
    assert decoded["left"] is not decoded["right"]
    assert decoded["left"][0] is not decoded["right"][0]
    assert effects == [expected]
    assert effects[0]["left"] is not effects[0]["right"]
    assert value["left"] is value["right"] is shared
    assert shared == [{"value": "kept"}, []]
    decoded["left"][0]["value"] = "changed"
    assert decoded["right"] == [{"value": "kept"}, []]
    assert shared == [{"value": "kept"}, []]


def test_nested_json_admission_preserves_default_direct_tool_continuation():
    from plaino.session import ToolObservations, TurnRunner

    # A deterministic Responses protocol peer; the registry and direct runner
    # remain real. This verifies local continuation, not provider conformance.
    requests, effects = [], []
    raw_call = {"type": "function_call", "call_id": "nested-call", "name": "collect",
                "arguments": '{"labels":[{"text":"caf\\u00e9","selected":true}]}'}
    message = {"type": "message", "role": "assistant",
               "content": [{"type": "output_text", "text": "Collected."}]}
    responses = iter([
        {"id": "r1", "status": "completed", "output": [raw_call]},
        {"id": "r2", "status": "completed", "output": [message]},
    ])

    class Client:
        def create(self, payload):
            requests.append(deepcopy(payload))
            return next(responses)

    observations = ToolObservations()
    registry = ToolRegistry(observe=observations)

    def collect(labels):
        effects.append(deepcopy(labels))
        return {"collected": labels, "metadata": {"empty": [], "optional": None}}

    schema = {"type": "object", "properties": {
        "labels": {"type": "array", "items": {"type": "object", "properties": {
            "text": {"type": "string"}, "selected": {"type": "boolean"},
        }, "required": ["text", "selected"], "additionalProperties": False}},
    }, "required": ["labels"], "additionalProperties": False}
    registry.register("collect", "Collect selected labels", schema, collect)
    result = TurnRunner(Client(), registry, tool_observations=observations).run("direct", "Collect labels")
    assert effects == [[{"text": "caf\u00e9", "selected": True}]]
    assert requests[0]["tools"] == requests[1]["tools"] == registry.specifications()
    assert requests[0]["tools"][0]["parameters"] == schema
    assert requests[1]["previous_response_id"] == "r1"
    assert requests[1]["input"] == [{
        "type": "function_call_output", "call_id": "nested-call",
        "output": '{"collected":[{"text":"caf\\u00e9","selected":true}],"metadata":{"empty":[],"optional":null}}',
    }]
    assert result.response_ids == ("r1", "r2")
    assert result.messages[-1] == {"role": "assistant", "content": "Collected."}
    assert [event["phase"] for event in observations.events()] == ["attempted", "completed"]


@pytest.mark.parametrize("surrogate", ["\ud800", "\udbff", "\udc00", "\udfff", "\ud800\udc00"])
@pytest.mark.parametrize("location", ["value", "key"])
def test_non_scalar_results_retain_actual_failure_and_effect_without_retry(surrogate, location):
    value = {"nested": [{"value": surrogate} if location == "value" else {surrogate: "value"}]}
    original_value = deepcopy(value)
    effects, observations = [], []
    registry = ToolRegistry(observe=observations.append)

    def increment(amount):
        effects.append(amount)
        return value

    registry.register("increment", "Increment", parameters(), increment)
    proposal = call()
    result = registry.dispatch(proposal)
    assert result["call_id"] == proposal["call_id"]
    assert error_code(result) == "invalid_result"
    assert effects == [2]
    assert observations == [
        {"phase": "attempted", "call": proposal},
        {"phase": "failed", "call": proposal, "result": result, "handler_started": True},
    ]
    assert value == original_value
    assert error_code(registry.dispatch(proposal)) == "duplicate_call"
    assert effects == [2]
    assert len(observations) == 2
    proposal["arguments"] = "caller mutation"
    result["output"] = "caller mutation"
    assert observations[0]["call"]["arguments"] == '{"amount":2}'
    assert observations[1]["call"]["arguments"] == '{"amount":2}'
    assert error_code(observations[1]["result"]) == "invalid_result"


@pytest.mark.parametrize("arguments,decoded,encoded", [
    ('{"value":"\U0001f600"}', "\U0001f600", r'{"value":"\ud83d\ude00"}'),
    (r'{"value":"\ud834\uDD1E"}', "\U0001d11e", r'{"value":"\ud834\udd1e"}'),
    (r'{"value":"\ud800\udc00\uDBFF\uDFFF"}', "\U00010000\U0010ffff",
     r'{"value":"\ud800\udc00\udbff\udfff"}'),
    ('{"value":"e\u0301"}', "e\u0301", r'{"value":"e\u0301"}'),
    (r'{"value":"\\ud800"}', r"\ud800", r'{"value":"\\ud800"}'),
    ('{"value":""}', "", '{"value":""}'),
])
def test_scalar_unicode_preserves_definitions_arguments_results_and_observations(
    arguments, decoded, encoded,
):
    effects, observations = [], []
    registry = ToolRegistry(observe=observations.append)
    schema = {"type": "object", "properties": {
        "value": {"type": "string", "description": decoded, "enum": [decoded]},
    }, "required": ["value"]}
    original_schema = deepcopy(schema)

    def echo(value):
        effects.append(value)
        return {"value": value}

    registry.register("echo", "Echo " + decoded, schema, echo)
    proposal = call("identity-\U0001f600", "echo", arguments)
    result = registry.dispatch(proposal)
    assert result == {"type": "function_call_output", "call_id": proposal["call_id"], "output": encoded}
    assert json.loads(result["output"]) == {"value": decoded}
    assert effects == [decoded]
    assert schema == original_schema
    assert registry.specifications()[0]["parameters"] == original_schema
    assert proposal["arguments"] == arguments
    assert observations == [
        {"phase": "attempted", "call": proposal},
        {"phase": "completed", "call": proposal, "result": result, "handler_started": True},
    ]


def test_scalar_keys_survive_schema_snapshot_dispatch_and_result_encoding():
    value = {"": "e\u0301", r"\ud800": "\U0010ffff"}
    schema = {"type": "object", "properties": {
        "\U0001f600": {"type": "object", "enum": [value]},
    }, "required": ["\U0001f600"]}
    original_schema = deepcopy(schema)
    received = []
    registry = ToolRegistry()

    def echo(**kwargs):
        received.append(deepcopy(kwargs))
        return kwargs

    registry.register("echo", "Echo scalar keys", schema, echo)
    arguments = r'{"\uD83D\uDE00":{"":"e\u0301","\\ud800":"\uDBFF\uDFFF"}}'
    output = registry.dispatch(call(name="echo", arguments=arguments))
    assert output["output"] == r'{"\ud83d\ude00":{"":"e\u0301","\\ud800":"\udbff\udfff"}}'
    assert received == [{"\U0001f600": value}]
    assert schema == original_schema
    schema["properties"].clear()
    specifications = registry.specifications()
    assert specifications[0]["parameters"] == original_schema
    specifications[0]["parameters"]["required"].clear()
    assert registry.specifications()[0]["parameters"] == original_schema


@pytest.mark.parametrize("value", [None, False, 3, 2.5, "", [], {}, [1, "two", None], {"nested": [True]}])
def test_json_results_are_encoded_without_a_success_wrapper(value):
    registry = ToolRegistry()
    registry.register("increment", "Increment", parameters(), lambda amount: value)
    assert json.loads(registry.dispatch(call())["output"]) == value


@pytest.mark.parametrize("phase", ["attempted", "completed", "failed"])
def test_observer_failure_is_visible_and_does_not_replay_handler(phase):
    effects = []

    def observe(event):
        if event["phase"] == phase:
            event["call"]["arguments"] = "observer mutation"
            raise OSError("observer unavailable")

    registry = ToolRegistry(observe=observe)

    def increment(amount):
        effects.append(amount)
        if phase == "failed":
            raise RuntimeError("handler failed")
        return amount

    registry.register("increment", "Increment", parameters(), increment)
    with pytest.raises(ObservationError) as failure:
        registry.dispatch(call())
    observation = failure.value.observation
    assert observation["phase"] == phase
    assert observation["call"]["arguments"] == '{"amount":2}'
    assert isinstance(failure.value.__cause__, OSError)
    assert effects == ([] if phase == "attempted" else [2])
    if phase == "completed":
        assert json.loads(observation["result"]["output"]) == 2
    elif phase == "failed":
        assert error_code(observation["result"]) == "handler_error"
    assert error_code(registry.dispatch(call())) == "duplicate_call"
    assert effects == ([] if phase == "attempted" else [2])


def test_concurrent_duplicate_is_rejected_while_original_handler_is_running():
    entered, release = Event(), Event()
    effects = []
    registry = ToolRegistry()

    def increment(amount):
        effects.append(amount)
        entered.set()
        assert release.wait(5), "test did not release handler"
        return amount

    registry.register("increment", "Increment", parameters(), increment)
    with ThreadPoolExecutor(max_workers=1) as executor:
        original = executor.submit(registry.dispatch, call())
        try:
            assert entered.wait(5), "handler did not start"
            assert error_code(registry.dispatch(call())) == "duplicate_call"
        finally:
            release.set()
        assert json.loads(original.result(timeout=5)["output"]) == 2
    assert effects == [2]


def test_registry_instances_have_independent_call_id_scopes():
    registries = [ToolRegistry(), ToolRegistry()]
    for registry in registries:
        registry.register("increment", "Increment", parameters(), lambda amount: amount)
        assert json.loads(registry.dispatch(call())["output"]) == 2


def test_async_handlers_are_not_advertised():
    async def handler(amount):
        return amount

    registry = ToolRegistry()
    with pytest.raises(TypeError, match="synchronous"):
        registry.register("increment", "Increment", parameters(), handler)
    assert registry.specifications() == []


@pytest.fixture(params=["coroutine", "async_generator", "generator"])
def deferred_handlers(request):
    effects = []

    async def coroutine(amount):
        effects.append(amount)
        return amount

    async def async_generator(amount):
        effects.append(amount)
        yield amount

    def generator(amount):
        effects.append(amount)
        yield amount

    class Coroutine:
        async def __call__(self, amount):
            effects.append(amount)
            return amount

    class AsyncGenerator:
        async def __call__(self, amount):
            effects.append(amount)
            yield amount

    class Generator:
        def __call__(self, amount):
            effects.append(amount)
            yield amount

    functions = {"coroutine": coroutine, "async_generator": async_generator, "generator": generator}
    instances = {"coroutine": Coroutine(), "async_generator": AsyncGenerator(), "generator": Generator()}
    return functions[request.param], instances[request.param], effects


@pytest.mark.parametrize("form", [
    "function", "bound_method", "instance", "partial_function", "partial_bound_method", "partial_instance",
    "subclass", "subclass_bound_method", "partial_subclass", "inherited_subclass",
    "transparent_subclass",
])
@pytest.mark.parametrize("registration", ["single", "batch_first", "batch_last"])
def test_deferred_definitions_are_rejected_without_publication_or_execution(
    deferred_handlers, form, registration,
):
    function, instance, deferred_effects = deferred_handlers
    marker = "FAKE_PRIVATE_HANDLER_MARKER"
    function.__name__ = function.__qualname__ = marker
    instance.private = marker
    type(instance).__repr__ = lambda self: self.private
    def wrapped(amount):
        deferred_effects.append(("wrapped", amount))
        return amount

    class DeferredPartial(partial):
        __call__ = type(instance).__call__

    class InheritedPartial(DeferredPartial):
        pass

    class TransparentPartial(partial):
        pass

    subclass = DeferredPartial(wrapped)
    subclass.private = marker
    DeferredPartial.__repr__ = lambda self: self.private
    handlers = {
        "function": function, "bound_method": instance.__call__, "instance": instance,
        "subclass": subclass, "subclass_bound_method": subclass.__call__,
        "inherited_subclass": InheritedPartial(wrapped),
        "transparent_subclass": TransparentPartial(function),
    }
    handler = handlers[form.removeprefix("partial_")]
    if form.startswith("partial_"):
        handler = partial(handler, amount=2)

    effects, observations = [], []
    registry = ToolRegistry(observe=observations.append)
    registry.register("existing", "Existing", parameters(), lambda amount: effects.append(("existing", amount)))
    before = registry.specifications()
    invalid = ("deferred", "Deferred", parameters(), handler)
    valid = ("new", "New", parameters(), lambda amount: effects.append(("new", amount)))
    with pytest.raises(TypeError) as failure:
        if registration == "single":
            registry.register(*invalid)
        else:
            registry.register_many([invalid, valid] if registration == "batch_first" else [valid, invalid])
    assert str(failure.value) == "handler must be a synchronous callable"
    assert marker not in "".join(traceback.format_exception(failure.value))
    assert registry.specifications() == before == [{
        "type": "function", "name": "existing", "description": "Existing",
        "parameters": parameters(), "strict": False,
    }]
    assert deferred_effects == effects == observations == []
    assert json.loads(registry.dispatch(call(name="existing"))["output"]) is None
    assert effects == [("existing", 2)]
    assert deferred_effects == []
    assert [event["phase"] for event in observations] == ["attempted", "completed"]


@pytest.mark.parametrize("form", [
    "function", "bound_method", "instance", "partial_function", "partial_instance",
    "nested_partial", "transparent_subclass", "nested_transparent_subclass", "builtin",
])
def test_synchronous_handler_forms_remain_usable(form):
    effects, observations = [], []

    def __call__(amount):
        effects.append(amount)
        return amount * 2

    class Handler:
        def __call__(self, amount):
            return __call__(amount)

    class TransparentPartial(partial):
        pass

    instance = Handler()
    handlers = {
        "function": __call__, "bound_method": instance.__call__, "instance": instance,
        "partial_function": partial(__call__, amount=2),
        "partial_instance": partial(instance, amount=2), "builtin": pow,
        "nested_partial": partial(partial(__call__, amount=1), amount=2),
        "transparent_subclass": TransparentPartial(__call__),
        "nested_transparent_subclass": TransparentPartial(partial(__call__, amount=2)),
    }
    registry = ToolRegistry(observe=observations.append)
    registry.register("increment", "Increment", {"type": "object"}, handlers[form])
    assert [tool["name"] for tool in registry.specifications()] == ["increment"]
    assert effects == observations == []
    arguments = '{"base":2,"exp":2}' if form == "builtin" else '{"amount":2}'
    assert json.loads(registry.dispatch(call(arguments=arguments))["output"]) == 4
    assert effects == ([] if form == "builtin" else [2])
    assert [event["phase"] for event in observations] == ["attempted", "completed"]


@pytest.mark.parametrize("form", [
    "instance", "bound_method", "inherited", "outer", "outer_positional",
    "outer_keyword", "inherited_outer",
])
def test_partial_builtin_override_uses_effective_invocation_signature(form):
    underlying, observations = [], []

    def wrapped(amount):
        underlying.append(amount)
        return amount

    class BuiltinPartial(partial):
        __call__ = pow

    class InheritedBuiltinPartial(BuiltinPartial):
        pass

    cls = InheritedBuiltinPartial if form in ("inherited", "inherited_outer") else BuiltinPartial
    instance = cls(wrapped, 17, amount=19)
    instance.description = "Preserve the built-in override"
    partials = [instance]
    handler = instance.__call__ if form == "bound_method" else instance
    supplied = {"base": 2, "exp": 3}
    if form in ("outer", "outer_positional", "outer_keyword", "inherited_outer"):
        args = (2,) if form == "outer_positional" else ()
        keywords = {"exp": 2} if form == "outer_keyword" else {}
        handler = partial(instance, *args, **keywords)
        assert handler.func is instance
        partials.append(handler)
        if args:
            supplied.pop("base")
    state = [(item.func, item.args, dict(item.keywords), dict(item.__dict__)) for item in partials]
    assert handler(**supplied) == 8
    assert underlying == []
    registry = ToolRegistry(observe=observations.append)
    registry.register("power", "Compute a power", {"type": "object"}, handler)
    assert underlying == observations == []
    rejected = call("rejected", "power", '{"amount":2}')
    failure = registry.dispatch(rejected)
    assert failure == {"type": "function_call_output", "call_id": "rejected", "output":
        '{"error":{"code":"invalid_arguments","message":"Arguments must be finite JSON matching the schema and handler signature."}}'}
    assert observations == [
        {"phase": "attempted", "call": rejected},
        {"phase": "failed", "call": rejected, "result": failure, "handler_started": False},
    ]
    retained = deepcopy(observations)
    assert error_code(registry.dispatch(rejected)) == "duplicate_call"
    assert observations == retained
    proposal = call("valid", "power", json.dumps(supplied))
    result = registry.dispatch(proposal)
    assert result == {"type": "function_call_output", "call_id": "valid", "output": "8"}
    assert observations[2:] == [
        {"phase": "attempted", "call": proposal},
        {"phase": "completed", "call": proposal, "result": result, "handler_started": True},
    ]
    if form == "outer_keyword":
        assert registry.dispatch(call("bound", "power", '{"base":2}')) == {
            "type": "function_call_output", "call_id": "bound", "output": "4",
        }
    assert underlying == []
    assert [(item.func, item.args, item.keywords, item.__dict__) for item in partials] == state


@pytest.fixture(params=[
    "instance", "bound_method", "inherited", "outer", "outer_bound", "nested_outer",
    "stored_positional", "stored_keyword",
])
def label_override(request):
    underlying_entries, override_entries = [], []

    def wrapped(amount):
        underlying_entries.append(amount)
        return {"amount": amount}

    class LabelPartial(partial):
        def __call__(self, *, label):
            override_entries.append(label)
            return {"label": label, "source": "override"}

    class InheritedLabelPartial(LabelPartial):
        pass

    form = request.param
    cls = InheritedLabelPartial if form == "inherited" else LabelPartial
    args = (17,) if form == "stored_positional" else ()
    keywords = {"amount": 17} if form == "stored_keyword" else {}
    instance = cls(wrapped, *args, **keywords)
    # Python preserves an inner partial with instance state rather than
    # flattening it and discarding the override. Verify that real boundary.
    instance.description = "Label a result"
    partials = [instance]
    handler = instance.__call__ if form == "bound_method" else instance
    if form in ("outer", "outer_bound", "nested_outer"):
        handler = partial(instance, **({"label": "bound"} if form != "outer" else {}))
        assert handler.func is instance
        partials.append(handler)
        if form == "nested_outer":
            handler.description = "Preserve outer binding"
            outer = partial(handler)
            assert outer.func is handler
            partials.append(outer)
            handler = outer
    state = [(item.func, item.args, dict(item.keywords), dict(item.__dict__)) for item in partials]
    return handler, override_entries, underlying_entries, partials, state


def label_parameters():
    # Both inputs pass schema validation; the invocation signature decides
    # which can enter the handler. Neither is required to allow outer defaults.
    return {"type": "object", "properties": {
        "label": {"type": "string"}, "amount": {"type": "integer"},
    }, "additionalProperties": False}


def test_partial_override_dispatch_matches_valid_python_invocation(label_override):
    handler, overrides, underlying, partials, state = label_override
    assert handler(label="ready") == {"label": "ready", "source": "override"}
    assert overrides == ["ready"]
    assert underlying == []
    overrides.clear()
    observations = []
    registry = ToolRegistry(observe=observations.append)
    registry.register("label", "Label a result", label_parameters(), handler)
    assert overrides == underlying == observations == []
    proposal = call(name="label", arguments='{"label":"ready"}')
    result = registry.dispatch(proposal)
    assert result == {"type": "function_call_output", "call_id": "call-1",
                      "output": '{"label":"ready","source":"override"}'}
    assert observations == [
        {"phase": "attempted", "call": proposal},
        {"phase": "completed", "call": proposal, "result": result, "handler_started": True},
    ]
    assert overrides == ["ready"]
    assert underlying == []
    retained = deepcopy(observations)
    proposal["arguments"] = "edited draft"
    result["output"] = "edited output"
    assert observations == retained
    # An outer keyword supplies the override's default, and a supplied keyword
    # above replaces it exactly as Python does.
    if any(item.keywords.get("label") == "bound" for item in partials):
        assert registry.dispatch(call("bound-call", "label", "{}")) == {
            "type": "function_call_output", "call_id": "bound-call",
            "output": '{"label":"bound","source":"override"}',
        }
        assert overrides == ["ready", "bound"]
    assert [(item.func, item.args, item.keywords, item.__dict__) for item in partials] == state


def test_partial_override_rejects_wrapped_arguments_before_entry(label_override):
    handler, overrides, underlying, partials, state = label_override
    observations = []
    registry = ToolRegistry(observe=observations.append)
    registry.register("label", "Label a result", label_parameters(), handler)
    proposal = call("rejected", "label", '{"amount":2}')
    result = registry.dispatch(proposal)
    assert result == {"type": "function_call_output", "call_id": "rejected", "output":
        '{"error":{"code":"invalid_arguments","message":"Arguments must be finite JSON matching the schema and handler signature."}}'}
    assert observations == [
        {"phase": "attempted", "call": proposal},
        {"phase": "failed", "call": proposal, "result": result, "handler_started": False},
    ]
    assert overrides == underlying == []
    retained = deepcopy(observations)
    assert error_code(registry.dispatch(call("rejected", "label", '{"label":"retry"}'))) == "duplicate_call"
    assert observations == retained
    assert overrides == underlying == []
    proposal["arguments"] = "edited draft"
    result["output"] = "edited output"
    assert observations == retained
    assert registry.dispatch(call("deliberate", "label", '{"label":"fresh"}')) == {
        "type": "function_call_output", "call_id": "deliberate",
        "output": '{"label":"fresh","source":"override"}',
    }
    assert overrides == ["fresh"]
    assert underlying == []
    assert [(item.func, item.args, item.keywords, item.__dict__) for item in partials] == state


def test_partial_override_type_error_after_entry_retains_effects():
    overrides, underlying, observations = [], [], []

    def wrapped(amount):
        underlying.append(amount)
        return amount

    class FailingPartial(partial):
        def __call__(self, *, label):
            overrides.append(label)
            raise TypeError("failure inside entered override")

    registry = ToolRegistry(observe=observations.append)
    registry.register("label", "Label a result", label_parameters(), FailingPartial(wrapped))
    proposal = call(name="label", arguments='{"label":"ready"}')
    result = registry.dispatch(proposal)
    assert json.loads(result["output"]) == {"error": {
        "code": "handler_error", "message": "Handler raised an exception; effects may have occurred.",
        "exception_type": "TypeError",
    }}
    assert observations == [
        {"phase": "attempted", "call": proposal},
        {"phase": "failed", "call": proposal, "result": result, "handler_started": True},
    ]
    assert overrides == ["ready"]
    assert underlying == []


def test_partial_override_calls_continue_through_real_turn_runner(label_override):
    handler, overrides, underlying, _, _ = label_override
    observations, store = ToolObservations(), MemoryTurnStore()
    registry = ToolRegistry(observe=observations)
    registry.register("label", "Label a result", label_parameters(), handler)
    invalid = {"type": "function_call", **call("bad", "label", '{"amount":2}')}
    valid = {"type": "function_call", **call("good", "label", '{"label":"ready"}')}
    answer = {"type": "message", "role": "assistant", "content": [
        {"type": "output_text", "text": "The amount was rejected; the ready label was applied."},
    ]}

    class DictionaryClient:
        def __init__(self):
            self.requests = []
            self.responses = iter([
                {"id": "r1", "status": "completed", "output": [invalid]},
                {"id": "r2", "status": "completed", "output": [valid]},
                {"id": "r3", "status": "completed", "output": [answer]},
            ])

        def create(self, payload):
            self.requests.append(deepcopy(payload))
            return next(self.responses)

    client = DictionaryClient()
    result = TurnRunner(client, registry, store, tool_observations=observations).run(
        "labels", "Apply the ready label")
    assert client.requests[1]["input"] == [{
        "type": "function_call_output", "call_id": "bad", "output":
        '{"error":{"code":"invalid_arguments","message":"Arguments must be finite JSON matching the schema and handler signature."}}',
    }]
    assert client.requests[2]["input"] == [{
        "type": "function_call_output", "call_id": "good",
        "output": '{"label":"ready","source":"override"}',
    }]
    assert result.output == (invalid, valid, answer)
    assert result.messages[-1] == {
        "role": "assistant", "content": "The amount was rejected; the ready label was applied.",
    }
    assert result.telemetry["status"] == "completed"
    assert result.telemetry["tool_calls"] == 2
    assert overrides == ["ready"]
    assert underlying == []
    assert [(event["phase"], event.get("handler_started")) for event in observations.events()] == [
        ("attempted", None), ("failed", False), ("attempted", None), ("completed", True),
    ]


@pytest.mark.parametrize("form", ["instance", "bound_method", "partial_instance", "inherited_instance"])
@pytest.mark.parametrize("registration", ["single", "batch"])
def test_synchronous_partial_override_can_materialize_generator_results(form, registration):
    effects, observations = [], []

    def rows(amount):
        effects.append(("row", amount))
        yield {"amount": amount}

    class CollectRows(partial):
        def __call__(self, amount):
            effects.append(("collect", amount))
            return list(super().__call__(amount=amount))

    class InheritedCollectRows(CollectRows):
        pass

    instance = CollectRows(rows)
    # Keep the instance state so partial() preserves this callable rather than
    # flattening it to rows and discarding the materializing override.
    instance.description = "Collect rows"
    handlers = {
        "instance": instance, "bound_method": instance.__call__,
        "partial_instance": partial(instance, amount=2),
        "inherited_instance": InheritedCollectRows(rows),
    }
    registry = ToolRegistry(observe=observations.append)
    definition = ("increment", instance.description, parameters(), handlers[form])
    if registration == "single":
        registry.register(*definition)
    else:
        registry.register_many([definition])
    assert registry.specifications() == [{
        "type": "function", "name": "increment", "description": "Collect rows",
        "parameters": parameters(), "strict": False,
    }]
    assert effects == observations == []
    assert json.loads(registry.dispatch(call())["output"]) == [{"amount": 2}]
    assert effects == [("collect", 2), ("row", 2)]
    assert [event["phase"] for event in observations] == ["attempted", "completed"]


def test_caller_can_retain_attempt_and_failed_outcome_in_real_json_lines(tmp_path):
    journal = tmp_path / "observations.jsonl"
    effect_file = tmp_path / "effect.txt"

    def retain(observation):
        with journal.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(observation) + "\n")

    def increment(amount):
        effect_file.write_text(str(amount), encoding="utf-8")
        raise OSError("failed after writing")

    registry = ToolRegistry(observe=retain)
    registry.register("increment", "Increment", parameters(), increment)
    output = registry.dispatch(call())
    records = [json.loads(line) for line in journal.read_text(encoding="utf-8").splitlines()]
    assert [record["phase"] for record in records] == ["attempted", "failed"]
    assert records[-1]["result"] == output
    assert error_code(output) == "handler_error"
    assert effect_file.read_text(encoding="utf-8") == "2"
    retained = journal.read_bytes()
    assert error_code(registry.dispatch(call(arguments='{"amount":9}'))) == "duplicate_call"
    assert journal.read_bytes() == retained
    assert effect_file.read_text(encoding="utf-8") == "2"


def test_reentrant_dispatch_during_attempt_cannot_invoke_handler_twice():
    duplicates = []
    effects = []

    def observe(event):
        if event["phase"] == "attempted":
            duplicates.append(registry.dispatch(event["call"]))

    registry = ToolRegistry(observe=observe)
    registry.register("increment", "Increment", parameters(), lambda amount: effects.append(amount))
    assert json.loads(registry.dispatch(call())["output"]) is None
    assert error_code(duplicates[0]) == "duplicate_call"
    assert effects == [2]


def test_enum_uses_structural_json_equality_and_preserves_boolean_types():
    registry = ToolRegistry()
    registry.register("choose", "Choose", {
        "type": "object", "properties": {
            "value": {"type": "object", "enum": [{"a": 1, "b": [False]}]},
        }, "required": ["value"], "additionalProperties": False,
    }, lambda value: value)
    output = registry.dispatch(call("one", "choose", '{"value":{"b":[false],"a":1.0}}'))
    assert json.loads(output["output"]) == {"b": [False], "a": 1.0}
    output = registry.dispatch(call("two", "choose", '{"value":{"b":[0],"a":1}}'))
    assert error_code(output) == "invalid_arguments"


def test_coroutine_returned_by_sync_handler_is_rejected_without_running_it():
    effects = []

    async def deferred(amount):
        effects.append(amount)

    registry = ToolRegistry()
    registry.register("increment", "Increment", parameters(), lambda amount: deferred(amount))
    assert error_code(registry.dispatch(call())) == "invalid_result"
    assert effects == []


@pytest.mark.parametrize("deferred_handlers", ["coroutine", "async_generator", "generator"], indirect=True)
def test_sync_wrapper_keeps_its_effect_when_deferred_result_is_rejected(deferred_handlers, tmp_path):
    deferred, _, deferred_effects = deferred_handlers
    effect_file = tmp_path / "effects.txt"
    observations = []

    def increment(amount):
        with effect_file.open("a", encoding="utf-8") as stream:
            stream.write(f"{amount}\n")
        return deferred(amount)

    registry = ToolRegistry(observe=observations.append)
    registry.register("increment", "Increment", parameters(), increment)
    assert not effect_file.exists()
    assert observations == []
    result = registry.dispatch(call())
    assert error_code(result) == "invalid_result"
    assert effect_file.read_text(encoding="utf-8") == "2\n"
    assert deferred_effects == []
    assert [event["phase"] for event in observations] == ["attempted", "failed"]
    assert observations[-1]["handler_started"] is True
    assert observations[-1]["result"] == result
    retained = deepcopy(observations)
    assert error_code(registry.dispatch(call(arguments='{"amount":9}'))) == "duplicate_call"
    assert observations == retained
    assert effect_file.read_text(encoding="utf-8") == "2\n"
    assert deferred_effects == []


def test_async_callable_observer_cannot_silently_skip_retention():
    effects = []

    class Observer:
        async def __call__(self, observation):
            effects.append(observation)

    registry = ToolRegistry(observe=Observer())
    registry.register("increment", "Increment", parameters(), lambda amount: effects.append(amount))
    with pytest.raises(ObservationError) as failure:
        registry.dispatch(call())
    assert failure.value.observation["phase"] == "attempted"
    assert effects == []


def test_documented_example_runs():
    # Exercise the maintained public example rather than maintaining another copy.
    from pathlib import Path

    guide = Path(__file__).resolve().parents[1] / "docs" / "tools.md"
    for block in guide.read_text(encoding="utf-8").split("```python\n")[1:]:
        example = block.split("```", 1)[0]
        exec(compile(example, str(guide), "exec"), {})
