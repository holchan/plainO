"""Post-dispatch presentation and a host-owned, installed Responses loop."""

from contextlib import closing
from copy import deepcopy
from dataclasses import replace
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from threading import Thread
import time

from plaino.file_tools import register_file_tools
from plaino.grant_store import GrantStore
from plaino.responses import ResponsesClient
from plaino.store import TurnStore
from plaino.tool_permissions import PermissionProposal, grant_permission
from plaino.tool_views import ToolView
from plaino.tools import ToolRegistry


def observed_pair(presentation):
    events = []
    registry = ToolRegistry(observe=events.append)
    registry.register("lookup", "Look up text", {"type": "object"}, lambda key: key)
    view = ToolView(registry, ("lookup",), presentation=presentation)
    calls = []
    for identity, arguments in (("second", '{ "key":"two" }'), ("first", '{"key":"one"}')):
        function = {"name": "lookup", "arguments": arguments}
        if presentation == "responses":
            native = {"type": "function_call", "call_id": identity, "id": "item-" + identity,
                      "status": "completed", **function}
        else:
            native = {"type": "function", "id": identity, "function": function}
        proposal = view.normalize(native)
        calls.append(proposal)
        registry.dispatch(proposal.call)
    return registry, tuple(calls), events


def test_complete_set_is_detached_ordered_and_bounded_in_the_output_presentation():
    import pytest

    opaque = '{"error":"not settlement"}\n\x00\x7f\u00e9\U0001f642\\'
    for source in ("responses", "chat_completions"):
        registry, calls, events = observed_pair(source)
        terminals = events[3], events[1]
        terminals[0]["result"]["output"] = opaque
        before = deepcopy(events)
        for target in ("responses", "chat_completions"):
            view = ToolView(registry, ("lookup",), presentation=target)
            if target == "responses":
                expected = (
                    {"type": "function_call_output", "call_id": "second", "output": '"two"'},
                    {"type": "function_call_output", "call_id": "first", "output": opaque},
                )
            else:
                expected = (
                    {"role": "tool", "tool_call_id": "second", "content": '"two"'},
                    {"role": "tool", "tool_call_id": "first", "content": opaque},
                )
            size = len(json.dumps(expected, ensure_ascii=True, separators=(",", ":")).encode("ascii"))
            project = view.format_observed_results
            with pytest.raises(ValueError):
                project(calls, terminals, max_calls=2, max_bytes=size - 1)
            with pytest.raises(ValueError):
                project(calls, terminals, max_calls=1, max_bytes=size)
            actual = project(calls, terminals, max_calls=2, max_bytes=size)
            assert actual == expected
            actual[0].clear()
            assert project(calls, terminals, max_calls=2, max_bytes=size) == expected
            assert events == before


def test_only_complete_matching_active_observations_can_be_projected():
    import pytest

    registry, calls, events = observed_pair("responses")
    view = ToolView(registry, ("lookup",), presentation="chat_completions")
    inactive = ToolView(registry, (), presentation="responses")
    first, last = events[1], events[3]
    terminals = first, last
    limits = {"max_calls": 2, "max_bytes": 1024}
    for proposals, observations in (
        (list(calls), terminals), (calls, iter(terminals)), ((), ()),
        (calls, (first,)), (calls, (*terminals, first)), (calls, (first, first)),
        ((calls[0], calls[0]), terminals), ((calls[0], calls[1].call), terminals),
        (calls, (first, events[2])), (calls, (first, {**last, "phase": "failed"})),
        (calls, (first, {**last, "handler_started": 1})),
        (calls, (first, {**last, "call": {**last["call"], "name": "other"}})),
        (calls, (first, {**last, "call": {**last["call"], "arguments": '{ "key": "one" }'}})),
        (calls, (first, {**last, "call": {**last["call"], "call_id": "other"}})),
        (calls, (first, {**last, "result": first["result"]})),
        (calls, (first, {**last, "result": {**last["result"], "output": {}}})),
    ):
        with pytest.raises(ValueError):
            view.format_observed_results(proposals, observations, **limits)
    for altered in (replace(calls[1], presentation="chat_completions"),
                    replace(calls[1], arguments="{}"), replace(calls[1], call_id="item-first"),
                    replace(calls[1], _source_json=calls[0]._source_json),
                    replace(calls[1], _source_json="not JSON")):
        forged = {**last, "call": altered.call,
                  "result": {**last["result"], "call_id": altered.call_id}}
        with pytest.raises(ValueError):
            view.format_observed_results((calls[0], altered), (first, forged), **limits)
    with pytest.raises(ValueError):
        inactive.format_observed_results(calls, terminals, **limits)
    for invalid in (True, -1, 2.0, None):
        with pytest.raises(ValueError):
            view.format_observed_results(calls[:1], terminals[:1], max_calls=invalid, max_bytes=1024)
        with pytest.raises(ValueError):
            view.format_observed_results(calls[:1], terminals[:1], max_calls=1, max_bytes=invalid)
    assert view.format_result(last["result"]) == {
        "role": "tool", "tool_call_id": "first", "content": '"one"',
    }


def run_read_turn(base_url, session, identities):
    root = Path(session)
    reads = []
    terminals = []

    def observe(event):
        if event["phase"] == "attempted":
            return
        assert event["phase"] == "completed" and event["handler_started"] is True
        reads.append(json.loads(event["call"]["arguments"])["path"])
        if session == "unpaired" and event["call"]["call_id"] == identities[1]:
            return
        terminals.append(event)

    registry = ToolRegistry(observe=observe)
    files = register_file_tools(registry, allowed_root=root)
    view = ToolView(registry, ("read_file",), presentation="responses")
    scope = PermissionProposal(session, "read_file", "read")
    grants = GrantStore("reads.sqlite")
    approved = {}
    for identity, path in zip(identities, ("runtime.txt", "target.txt"), strict=True):
        source = files.inspect_file(path)["source"]
        approved[identity] = json.dumps({
            "path": path, "revision": source["revision"], "start": 0,
            "end": source["characters"], "max_bytes": 32,
        })
        now = time.time()
        grants.create(grant_permission(
            scope, source="user", user_event_id="approve-" + identity, grant_id="grant-" + identity,
            now=now, expires_at=now + 600, one_use=True,
        ))

    client = ResponsesClient(f"{base_url}/{session}/v1", timeout=5)
    request = {"model": "local", "input": "Runtime and target?", "tools": view.specifications()}
    turn_id = "turn-" + session
    with TurnStore("reads.sqlite") as store:
        store.create_session(session)
        store.append_user_message(session, request["input"])
        store.begin_turn(session, turn_id, request)
        response = client.create(request)
        assert response["status"] == "completed"
        calls = tuple(view.normalize(item) for item in response["output"])
        assert tuple(call.call_id for call in calls) == identities
        for call in calls:
            identity = call.call_id
            if call.name != "read_file" or call.arguments != approved[identity]:
                raise PermissionError("read differs from approved operation")
            attempt = "attempt-" + identity
            store.record_attempt(turn_id, attempt, call.call)
            grant_id = "grant-" + identity
            decision = grants.claim(
                grant_id, scope, expected_revision=grants.get(grant_id).revision,
                attempt_id=attempt, call_id=identity, now=time.time(),
            )
            if not decision.allowed:
                raise PermissionError(decision.reason)
            registry.dispatch(call.call)
            if terminals and terminals[-1]["call"] == call.call:
                result = terminals[-1]["result"]
                store.record_observation(turn_id, attempt, result)
                evidence = json.loads(result["output"])
                assert evidence["kind"] == "evidence"
                assert evidence["source"]["revision"] == json.loads(call.arguments)["revision"]

        try:
            outputs = view.format_observed_results(
                calls, tuple(reversed(terminals)), max_calls=2, max_bytes=2048,
            )
        except ValueError:
            if session != "unpaired":
                raise
            assert [event["call"]["call_id"] for event in terminals] == ["read-C"]
        else:
            assert session == "paired"
            chat = ToolView(registry, ("read_file",), presentation="chat_completions")
            assert chat.format_observed_results(
                calls, tuple(reversed(terminals)), max_calls=2, max_bytes=2048,
            ) == tuple({"role": "tool", "tool_call_id": identity, "content": result["output"]}
                       for identity, result in zip(identities, outputs, strict=True))
            answer = client.create({"model": "local", "previous_response_id": response["id"],
                                    "input": list(outputs)})
            assert answer["status"] == "completed"
            store.publish_turn(turn_id, answer)
            print(answer["output"][0]["content"][0]["text"])

    with TurnStore("reads.sqlite", read_only=True) as reopened:
        turn, = reopened.recover(session)
        assert turn["request"] == request
        assert [effect["tool_call"] for effect in turn["effects"]] == [call.call for call in calls]
        statuses = [effect["status"] for effect in turn["effects"]]
        if session == "paired":
            assert turn["status"] == "published" and turn["response"] == answer
            assert statuses == ["observed", "observed"]
        else:
            assert turn["status"] == "needs_reconciliation" and turn["response"] is None
            assert statuses == ["observed", "unknown"]
            assert turn["effects"][1]["result"] is None
            assert len(reopened.messages(session)) == 1
    reopened_grants = GrantStore("reads.sqlite")
    for identity in identities:
        grant_id = "grant-" + identity
        saved = reopened_grants.get(grant_id)
        receipt = reopened_grants.get_receipt("attempt-" + identity, identity)
        assert receipt.grant == saved.grant and receipt.revision == saved.revision == 2
        assert saved.grant.one_use and saved.grant.consumed_at == receipt.claimed_at
        assert not reopened_grants.claim(
            grant_id, scope, expected_revision=saved.revision, attempt_id="new-" + identity,
            call_id="new-" + identity, now=time.time(),
        ).allowed
    assert reads == ["runtime.txt", "target.txt"]


def install_wheel(directory):
    target = directory / "installed"
    root = Path(__file__).resolve().parents[1]
    pip = [sys.executable, "-B", "-m", "pip", "--no-cache-dir"]
    subprocess.run([*pip, "wheel", "--no-build-isolation", "--no-index", "--no-deps",
                    "--wheel-dir", str(directory), str(root)], cwd=directory, check=True, timeout=120)
    wheel, = directory.glob("*.whl")
    subprocess.run([*pip, "install", "--no-deps", "--no-index", "--target", str(target), str(wheel)],
                   cwd=directory, check=True, timeout=120)
    return target


def test_host_continues_only_with_correlated_read_results(tmp_path):
    target = install_wheel(tmp_path)
    requests = []
    replies = {}
    expected = {}
    for session, identities in (("paired", ("read-A", "read-B")), ("unpaired", ("read-C", "read-D"))):
        root = tmp_path / session
        root.mkdir()
        items = []
        for identity, filename, text in zip(identities, ("runtime.txt", "target.txt"),
                                            ("3.14", "staging"), strict=True):
            data = text.encode("ascii")
            (root / filename).write_bytes(data)
            revision = "sha256:" + hashlib.sha256(data).hexdigest()
            arguments = json.dumps({"path": filename, "revision": revision, "start": 0,
                                    "end": len(text), "max_bytes": 32})
            items.append({"type": "function_call", "id": "item-" + identity, "status": "completed",
                          "name": "read_file", "call_id": identity, "arguments": arguments})
            literal = (f'{{"kind":"evidence","source":{{"path":"{filename}","revision":"{revision}",'
                       f'"encoding":"utf-8","bytes":{len(data)},"characters":{len(text)}}},"start":0,'
                       f'"end":{len(text)},"text":"{text}","selected_bytes":{len(data)}}}')
            expected[identity] = {"type": "function_call_output", "call_id": identity, "output": literal}
        replies[f"/{session}/v1/responses"] = [
            {"id": "original-" + session, "status": "completed", "output": items},
        ]

    def message(text):
        return {"id": "final", "status": "completed", "output": [{
            "type": "message", "id": "msg", "role": "assistant", "status": "completed",
            "content": [{"type": "output_text", "text": text, "annotations": []}],
        }]}

    paired = "/paired/v1/responses"
    unpaired = "/unpaired/v1/responses"
    ordinary = "/ordinary/v1/responses"
    answer = message("Runtime 3.14, target staging.")
    replies[paired].append(answer)
    replies[ordinary] = [message("Hello!")]

    class Provider(BaseHTTPRequestHandler):
        def do_POST(self):
            requests.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            if not replies.get(self.path):
                self.send_error(400)
                return
            body = json.dumps(replies[self.path].pop(0)).encode("ascii")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with HTTPServer(("127.0.0.1", 0), Provider) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}"
            bootstrap = ("import runpy, sys; sys.path.insert(0, sys.argv.pop(1)); "
                         "runpy.run_path(sys.argv.pop(1), run_name='__main__')")
            host = subprocess.run([
                sys.executable, "-I", "-S", "-B", "-W", "error", "-c", bootstrap,
                str(target), str(Path(__file__).resolve()), url,
            ], cwd=tmp_path, text=True, capture_output=True, timeout=30)
            assert host.returncode == 0, host.stdout + host.stderr
            assert host.stderr == ""
            assert host.stdout == "Runtime 3.14, target staging.\nHello!\n"
            print(host.stdout, end="")
        finally:
            server.shutdown()
            thread.join(timeout=5)
            assert not thread.is_alive()

    assert [path for path, body in requests] == [paired, paired, unpaired, ordinary]
    initial = requests[0][1]
    tool, = initial["tools"]
    assert tool["type"] == "function" and tool["name"] == "read_file"
    assert initial == requests[2][1] == {"input": "Runtime and target?", "model": "local",
                                        "tools": [tool], "stream": False}
    assert requests[1][1] == {"model": "local", "previous_response_id": "original-paired",
                              "input": [expected["read-A"], expected["read-B"]], "stream": False}
    assert requests[3][1] == {"model": "local", "input": [{"role": "user", "content": "Hi"}],
                              "stream": False}
    with closing(sqlite3.connect(tmp_path / "reads.sqlite")) as database:
        turns = dict(database.execute("SELECT session_id, response_json FROM turns"))
        assert json.loads(turns["paired"]) == answer and turns["unpaired"] is None
        rows = database.execute("SELECT call_id, result_json FROM effects ORDER BY rowid").fetchall()
        assert [(identity, json.loads(result) if result else None) for identity, result in rows] == [
            ("read-A", expected["read-A"]), ("read-B", expected["read-B"]),
            ("read-C", expected["read-C"]), ("read-D", None),
        ]
        assert database.execute("SELECT count(*) FROM plaino_grant_receipts").fetchone() == (4,)


if __name__ == "__main__":
    import os
    import plaino
    from plaino.cli import main

    assert Path(plaino.__file__).resolve().is_relative_to(Path.cwd() / "installed")
    run_read_turn(sys.argv[1], "paired", ("read-A", "read-B"))
    run_read_turn(sys.argv[1], "unpaired", ("read-C", "read-D"))
    os.environ["LOCAL_FIXTURE_KEY"] = "loopback-only"
    raise SystemExit(main(["--model", "local", "--base-url", sys.argv[1] + "/ordinary/v1",
                           "--api-key-env", "LOCAL_FIXTURE_KEY", "Hi"]))
