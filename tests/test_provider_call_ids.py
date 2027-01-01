"""Scripted loopback services, real Responses transport, journal, grants and files."""

from contextlib import closing, contextmanager
from copy import deepcopy
from dataclasses import replace
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from threading import Thread

import pytest

from plaino.composition import preview_direct_request
from plaino.file_tools import ScopedFiles
from plaino.grant_store import GrantStore
from plaino.provider_call_ids import ScopedCallProvider
from plaino.providers import (ProviderCapabilities, ResponsesProvider, SnapshotLimits,
                              UnsupportedCapability, _snapshot)
from plaino.responses import (ResponsesClient, ResponsesProtocolError,
                              ResponsesProviderError, ResponsesTransportError)
from plaino.session import ToolObservations, TurnError, TurnRunner
from plaino.store import TurnStore
from plaino.tool_permissions import grant_permission
from plaino.world_tools import GrantSelection, WorldTool, WorldTools


CAPABILITIES = ProviderCapabilities(message_roles={"user"}, instructions=True,
                                    function_calls=True, usage=True)
DIALOGUE = replace(CAPABILITIES, message_roles={"user", "assistant"})
PARAMETERS = {
    "type": "object", "properties": {
        "path": {"type": "string"}, "revision": {"type": "string"},
        "start": {"type": "integer"}, "end": {"type": "integer"}, "max_bytes": {"type": "integer"},
    }, "required": ["path", "revision", "start", "end", "max_bytes"], "additionalProperties": False,
}
SPEC = {"type": "function", "name": "read_file", "description": "Read pinned text",
        "parameters": PARAMETERS, "strict": False}


def proposal(service, args):
    return {"id": service + "-parent", "status": "completed", "output": [{
        "type": "function_call", "name": "read_file", "call_id": "call_0", "id": "item-0",
        "status": "completed", "arguments": json.dumps(args, indent=1),
    }], "usage": {"input_tokens": 7, "output_tokens": 4}, "extra": {"trace": [service]}}


def final(service, text):
    return {"id": service + "-final", "status": "completed", "output": [{
        "type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}],
    }]}


@contextmanager
def services(replies):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, body))
            queue = replies.get(self.path)
            if not queue:
                self.send_error(400)
                return
            reply = queue.pop(0)
            if reply is None:
                self.close_connection = True
                return
            data = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, args=(0.02,))
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", requests
        finally:
            server.shutdown()
            thread.join()


def pinned(root, service, version):
    raw = f"python={version}\n".encode()
    path = service + ".txt"
    (root / path).write_bytes(raw)
    revision = "sha256:" + hashlib.sha256(raw).hexdigest()
    return {"path": path, "revision": revision, "start": 7, "end": 11, "max_bytes": 4}


def wire_pair(service, args, version):
    evidence = {"kind": "evidence", "source": {
        "path": args["path"], "revision": args["revision"], "encoding": "utf-8",
        "bytes": 12, "characters": 12}, "start": 7, "end": 11, "text": version, "selected_bytes": 4}
    common = {"model": "fixture", "instructions": "Quote " + service, "tools": [SPEC], "stream": False}
    path = f"/{service}/v1/responses"
    return [(path, {**common, "input": [{"role": "user", "content": "Read version"}]}),
            (path, {**common, "previous_response_id": service + "-parent", "input": [{
                "type": "function_call_output", "call_id": "call_0",
                "output": json.dumps(evidence, separators=(",", ":")),
            }]})]


def host(base, service, session, journal, root, reads, *, approve=None, grant_id=None,
         scoped=True, capabilities=CAPABILITIES):
    files = ScopedFiles(root)
    grants = GrantStore(root / "grants.sqlite")
    observations = ToolObservations()
    provider = ResponsesProvider(ResponsesClient(f"{base}/{service}/v1", timeout=3),
                                 capabilities=capabilities)
    if scoped:
        provider = ScopedCallProvider(provider, service)

    def read(**args):
        result = files.read_file(**args)
        reads.append((session, args, result))
        return result

    tool = WorldTool("read_file", "Read pinned text", PARAMETERS, "read", "files:" + str(root),
                     lambda **args: None, read)
    selection = {}
    tools = WorldTools(session_id=session, store=journal, grants=grants, tools=[tool],
                       observations=observations, select_grant=lambda call: selection[call["call_id"]],
                       clock=lambda: 110)
    if approve is not None:
        grant = grant_permission(tools.proposal("read_file", approve), source="user",
                                 user_event_id="approve-" + (grant_id or session),
                                 grant_id=grant_id or "grant-" + session,
                                 now=100, expires_at=200, one_use=True)
        grants.create(grant)
        grant_id = grant.grant_id
    if grant_id is not None:
        identity = provider.journal_call_id("call_0") if scoped else "call_0"
        selection[identity] = GrantSelection(grant_id, 1)
    return TurnRunner(provider, tools, journal, tool_observations=observations)


def rows(path, statement):
    with closing(sqlite3.connect(path)) as database:
        return database.execute(statement).fetchall()


@pytest.fixture(scope="module")
def installed(tmp_path_factory):
    root = Path(__file__).resolve().parents[1]
    work = tmp_path_factory.mktemp("scoped-wheel")
    assert not work.resolve().is_relative_to(root)
    target = work / "installed"
    pip = [sys.executable, "-B", "-m", "pip", "--no-cache-dir"]
    subprocess.run([*pip, "wheel", "--no-index", "--no-deps", "--no-build-isolation",
                    "--wheel-dir", work, root], cwd=work, check=True, timeout=60)
    wheel, = work.glob("*.whl")
    subprocess.run([*pip, "install", "--no-index", "--no-deps", "--no-compile", "--target", target, wheel],
                   cwd=work, check=True, timeout=60)
    return target


def saved_state(journal):
    grants = journal.with_name("grants.sqlite")
    return [rows(journal, "SELECT * FROM " + table + " ORDER BY rowid")
            for table in ("events", "turns", "messages", "effects")] + [
        rows(grants, "SELECT * FROM plaino_grants ORDER BY grant_id"),
        rows(grants, "SELECT * FROM plaino_grant_receipts ORDER BY grant_id")]


def release_host(journal, base, service, pin, scoped):
    reads = []
    question = "Read version" if service == "east" else "What changed?"
    options = {"model": "fixture", "instructions": "Quote " + service}
    with TurnStore(journal) as store:
        if service == "east":
            store.create_session("release")
        runner = host(base, service, "release", store, journal.parent, reads, approve=pin,
                      grant_id="west" if service == "retry" else service, scoped=scoped,
                      capabilities=DIALOGUE)
        before = saved_state(journal)
        if service == "west":
            restricted = host(base, service, "release", store, journal.parent, reads)
            with pytest.raises(UnsupportedCapability, match="message_roles"):
                preview_direct_request(restricted, "release", question, **options)
        preview = preview_direct_request(runner, "release", question, **options)
        assert saved_state(journal) == before and reads == []
        detached = deepcopy(preview)
        preview["input"][0]["content"] = "not sent"
        preview["tools"].clear()
        try:
            result = runner.run("release", question, **options)
        except TurnError as error:
            if service == "retry":
                assert error.code == "needs_reconciliation"
            else:
                assert service == "west" and isinstance(error.__cause__, ResponsesTransportError)
            return detached, reads, error.code
        return detached, reads, result.messages[-1]["content"]


WEST_ID = "plaino:v1:77657374:63616c6c5f30"


def release_lookup(journal, installed, *, scoped_east=False, lose_answer=False):
    root = journal.parent
    versions = {"east": "3.13", "west": "3.14"}
    pins = {name: pinned(root, name, version) for name, version in versions.items()}
    replies = {f"/{name}/v1/responses": [proposal(name, pins[name]), final(name, version)]
               for name, version in versions.items()}
    if lose_answer:
        replies["/west/v1/responses"][-1] = None

    def run(*args):
        return json.loads(subprocess.check_output(
            [sys.executable, "-P", "-s", "-B", "-W", "error", *args], cwd=root, timeout=30,
            env=dict(os.environ, PYTHONPATH=str(installed), PYTHONOPTIMIZE="0")))

    def ask(name, scoped):
        return run("-c", """
import json, os, plaino, runpy, sys
from pathlib import Path
assert Path(plaino.__file__).resolve().is_relative_to(Path(os.environ['PYTHONPATH']).resolve())
host = runpy.run_path(sys.argv[1])['release_host']
print(json.dumps(host(Path(sys.argv[2]), *json.loads(sys.argv[3]))))
""", Path(__file__).resolve(), journal, json.dumps([base, name, pins.get(name), scoped]))

    expected_posts, answers, reads = [], [], []
    with services(replies) as (base, requests):
        for name, version in versions.items():
            preview, observed, answer = ask(name, scoped_east or name == "west")
            pair = wire_pair(name, pins[name], version)
            if name == "west":
                pair[0][1]["input"].extend([{"role": "assistant", "content": "3.13"},
                                             {"role": "user", "content": "What changed?"}])
            expected_posts.extend(pair)
            assert preview == {key: value for key, value in pair[0][1].items() if key != "stream"}
            assert requests == expected_posts
            output = pair[1][1]["input"][0]
            assert observed == [["release", pins[name], json.loads(output["output"])]]
            reads.extend(observed)
            answers.append(answer)

        if lose_answer:
            before = saved_state(journal)
            status = run("-m", "plaino.cli", "--state-status", "--state", journal, "--session-id", "release")
            assert status["session_id"] == "release"
            assert [turn["status"] for turn in status["turns"]] == ["published", "needs_reconciliation"]
            effects = status["turns"][1]["effects"]
            assert [effect["status"] for effect in effects] == ["observed", "observed", "observed", "unknown"]
            assert effects[1]["call_id"] == WEST_ID
            assert effects[2]["call_id"] == effects[1]["effect_id"] + ":world-admission"
            assert effects[-1]["call_id"] == status["turns"][1]["turn_id"] + ":model:1"
            _, retried, blocked = ask("retry", True)
            assert blocked == "needs_reconciliation" and not retried
            assert requests == expected_posts and saved_state(journal) == before

    check_release_records(journal, pins, versions, expected_posts, scoped_east, lose_answer)
    return answers, reads


def check_release_records(journal, pins, versions, expected_posts, scoped_east, lose_answer):
    root = journal.parent
    east_id = "plaino:v1:65617374:63616c6c5f30" if scoped_east else "call_0"
    calls = rows(journal, """SELECT effect_id,call_id,tool_call_json,result_json FROM effects
        WHERE json_extract(tool_call_json,'$.type')='function_call' ORDER BY rowid""")
    receipts = rows(root / "grants.sqlite", """SELECT grant_id,attempt_id,call_id,revision
        FROM plaino_grant_receipts ORDER BY grant_id""")
    assert rows(root / "grants.sqlite", "SELECT grant_id,revision FROM plaino_grants ORDER BY grant_id") == [
        ("east", 2), ("west", 2)]
    turns = rows(journal, "SELECT request_json,response_json FROM turns WHERE session_id='release' ORDER BY rowid")
    for index, (name, identity, call, receipt, turn) in enumerate(zip(
            versions, (east_id, WEST_ID), calls, receipts, turns, strict=True)):
        attempt, recorded_id, raw, result = call
        assert recorded_id == identity and receipt == (name, attempt, identity, 2)
        native = proposal(name, pins[name])
        assert json.loads(raw) == {**native["output"][0], "call_id": identity}
        expected = expected_posts[2 * index + 1][1]["input"][0]
        assert json.loads(result) == {**expected, "call_id": identity}
        initial = expected_posts[2 * index][1]
        assert json.loads(turn[0]) == {key: value for key, value in initial.items() if key != "stream"}
        if lose_answer and name == "west":
            assert turn[1] is None
            continue
        published = json.loads(turn[1])
        assert published["messages"][-1] == {"role": "assistant", "content": versions[name]}
        first, last = published["responses"]
        if identity == "call_0":
            assert first == native and last == final(name, versions[name])
        else:
            assert first["provider_namespace"] == last["provider_namespace"] == name
            assert first["native_call_ids"] == {identity: "call_0"}
            assert first["provider_evidence"] == native
            assert last["provider_evidence"] == final(name, versions[name])


def test_installed_reopen_responses_read_with_published_text(tmp_path, installed):
    answers, _ = release_lookup(tmp_path / "release.sqlite", installed)
    assert answers == ["3.13", "3.14"]
    print("release: " + " -> ".join(answers))


def test_installed_continue_already_scoped_dialogue(tmp_path, installed):
    answers, _ = release_lookup(tmp_path / "scoped.sqlite", installed, scoped_east=True)
    assert answers == ["3.13", "3.14"]


def test_installed_reopened_scoped_answer_loss(tmp_path, installed):
    journal = tmp_path / "lost.sqlite"
    answers, reads = release_lookup(journal, installed, lose_answer=True)
    assert answers == ["3.13", "boundary_error"]
    unknown, = rows(journal, "SELECT tool_call_json FROM effects WHERE result_json IS NULL")
    call = json.loads(unknown[0])
    assert call["type"] == "model_request"
    assert call["arguments"]["previous_response_id"] == "west-parent"
    assert call["arguments"]["input"] == [{"type": "function_call_output", "call_id": WEST_ID,
                                        "output": json.dumps(reads[1][2], separators=(",", ":"))}]
    west_reads = sum(args["path"] == "west.txt" for _, args, _ in reads)
    assert west_reads == 1
    print(f"release: needs_reconciliation; west reads={west_reads}")


def test_two_services_reuse_call_zero(tmp_path):
    journal = tmp_path / "provider-switch.sqlite"
    cases = [("A", "east", "3.13"), ("B", "west", "3.14")]
    pins = {service: pinned(tmp_path, service, version) for session, service, version in cases}
    reads = []
    replies = {f"/{service}/v1/responses": [proposal(service, pins[service]), final(service, version)]
               for session, service, version in cases}
    with services(replies) as (base, requests):
        for session, service, version in cases:
            with TurnStore(journal) as store:
                store.create_session(session)
                runner = host(base, service, session, store, tmp_path, reads, approve=pins[service])
                result = runner.run(session, "Read version", model="fixture", instructions="Quote " + service)
                assert result.response_ids == (service + "-parent", service + "-final")
                assert result.messages[-1] == {"role": "assistant", "content": version}
    assert requests == [request for session, service, version in cases
                        for request in wire_pair(service, pins[service], version)]
    assert [(session, args, result["text"]) for session, args, result in reads] == [
        (session, pins[service], version) for session, service, version in cases]
    effects = rows(journal, """SELECT session_id, effect_id, call_id, tool_call_json, result_json
        FROM turns JOIN effects USING(turn_id) WHERE json_extract(tool_call_json,'$.type')='function_call'
        ORDER BY session_id""")
    assert len({entry[2] for entry in effects}) == 2
    models = rows(journal, """SELECT session_id, result_json FROM turns JOIN effects USING(turn_id)
        WHERE json_extract(tool_call_json,'$.type')='model_request' ORDER BY session_id,effects.rowid""")
    publications = rows(journal, "SELECT session_id, response_json FROM turns ORDER BY session_id")
    assert len(models) == 4
    receipts = rows(tmp_path / "grants.sqlite", """SELECT attempt_id, call_id, grant_id, revision, claimed_at
        FROM plaino_grant_receipts ORDER BY grant_id""")
    for index, (case, effect, publication, receipt) in enumerate(zip(
            cases, effects, publications, receipts, strict=True)):
        session, service, version = case
        owner, attempt, journal_id, call, result = effect
        assert owner == session == publication[0]
        assert receipt == (attempt, journal_id, "grant-" + session, 2, 110)
        assert journal_id == f"plaino:v1:{service.encode().hex()}:63616c6c5f30"
        native = proposal(service, pins[service])
        assert json.loads(call) == {**native["output"][0], "call_id": journal_id}
        expected = wire_pair(service, pins[service], version)[1][1]["input"][0]
        assert json.loads(result) == {**expected, "call_id": journal_id}
        first, last = [json.loads(row[1])["response"] for row in models[index * 2:index * 2 + 2]]
        assert first["provider_namespace"] == last["provider_namespace"] == service
        assert first["native_call_ids"] == {journal_id: "call_0"}
        assert first["provider_evidence"] == native
        assert first["usage"] == native["usage"]
        assert last["provider_evidence"] == final(service, version)
        published = json.loads(publication[1])
        assert published["responses"] == [first, last]
        assert published["messages"] == [{"role": "user", "content": "Read version"},
                                         {"role": "assistant", "content": version}]
    print(f"east={reads[0][2]['text']} west={reads[1][2]['text']} native=call_0 reads={len(reads)}")


def test_unknown_followup_blocks_switch(tmp_path):
    journal = tmp_path / "unknown.sqlite"
    args = pinned(tmp_path, "east", "3.13")
    reads = []
    with services({"/east/v1/responses": [proposal("east", args), None]}) as (base, requests):
        with TurnStore(journal) as store:
            store.create_session("A")
            east = host(base, "east", "A", store, tmp_path, reads, approve=args)
            with pytest.raises(TurnError) as lost:
                east.run("A", "Read version", model="fixture", instructions="Quote east")
            assert isinstance(lost.value.__cause__, ResponsesTransportError)
            followup = store.recover("A")[0]["effects"][-1]["tool_call"]["arguments"]
            with pytest.raises(ValueError):
                east.client.create(followup)
        before = rows(journal, "SELECT * FROM events")
        with TurnStore(journal) as reopened:
            west = host(base, "west", "A", reopened, tmp_path, reads)
            with pytest.raises(TurnError) as stopped:
                west.run("A", "Read again", model="fixture")
            assert stopped.value.code == "needs_reconciliation"
    assert requests == wire_pair("east", args, "3.13")
    assert len(reads) == 1 and reads[0][2]["text"] == "3.13"
    assert rows(journal, "SELECT * FROM events") == before
    assert rows(journal, "SELECT response_json FROM turns") == [(None,)]
    assert rows(journal, "SELECT json_extract(tool_call_json,'$.type') FROM effects WHERE result_json IS NULL") == [("model_request",)]
    grants = tmp_path / "grants.sqlite"
    assert rows(grants, "SELECT grant_id, revision FROM plaino_grants") == [("grant-A", 2)]
    assert rows(grants, "SELECT grant_id FROM plaino_grant_receipts") == [("grant-A",)]
    print(f"{stopped.value.code} reads={len(reads)}")


class ScriptedProvider:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []

    def create(self, request):
        self.requests.append(deepcopy(request))
        return deepcopy(self.responses.pop(0))


def direct(script):
    return ResponsesProvider(script, capabilities=CAPABILITIES, snapshot_limits=SnapshotLimits())


def test_initial_dialogue_is_bounded_detached_and_literal():
    client = ScriptedProvider(final("west", "done"))
    roles = {"user", "assistant", "developer", "system"}
    provider = ResponsesProvider(client, capabilities=replace(DIALOGUE, message_roles=roles))
    adapter = ScopedCallProvider(provider, "west")
    assert adapter.capabilities == DIALOGUE
    user = {"role": "user", "content": " Read\n"}
    assistant = {"type": "message", "role": "assistant", "content": ' {"type":"function_call"}\n'}
    payload = {"model": "fixture", "input": [user, assistant, {**user, "content": "new?"}],
               "instructions": "current", "tools": [deepcopy(SPEC)]}
    expected = deepcopy(payload)
    preview = adapter.validate_request(payload)
    assert preview == expected
    preview["input"][1]["content"] = "changed"
    preview["tools"][0]["parameters"].clear()
    assert payload == expected and not client.requests
    for limit in (SnapshotLimits(max_bytes=len(json.dumps(payload)) - 1),
                  SnapshotLimits(max_occurrences=10), SnapshotLimits(max_depth=2)):
        bounded = ResponsesProvider(client, capabilities=DIALOGUE, snapshot_limits=limit)
        with pytest.raises(ValueError, match="snapshot allowances"):
            ScopedCallProvider(bounded, "west").create(payload)
    for invalid in ([], [user, assistant], [{**assistant, "id": "old"}, user],
                    [{**user, "role": "developer"}, user], [{**user, "role": "system"}, user],
                    [{**user, "content": [{"type": "input_image"}]}], [user, {"role": "user"}],
                    [{"type": "function_call_output", "call_id": "old", "output": "3.13"}, user],
                    [{**assistant, "type": "function_call"}, user]):
        with pytest.raises(UnsupportedCapability, match="initial_history"):
            adapter.create({**payload, "input": invalid})
    assert client.requests == []
    adapter.create(payload)
    with pytest.raises(ValueError, match="already started"):
        adapter.create(payload)
    assert client.requests == [expected]


def functions(*identities):
    return {"id": "parent", "status": "completed", "output": [
        {"type": "function_call", "name": "read_file", "call_id": identity,
         "id": "item-" + identity, "status": "completed", "arguments": "{  }"}
        for identity in identities
    ]}


def test_reversible_mapping_preserves_original_reply_and_is_injective():
    east = ScopedCallProvider(direct(ScriptedProvider(functions("call_0"))), "east")
    west = ScopedCallProvider(direct(ScriptedProvider(functions("call_0"))), "west")
    source = {"model": "fixture", "input": "read", "tools": [SPEC]}
    east_reply = east.create(source)
    west_reply = west.create(source)
    east_id = east.journal_call_id("call_0")
    west_id = west.journal_call_id("call_0")
    assert east_id != west_id
    assert east.journal_call_id("call_0") == east_id
    assert east_reply["output"][0]["call_id"] == east_id
    assert east_reply["native_call_ids"] == {east_id: "call_0"}
    assert east_reply["provider_evidence"] == functions("call_0")
    assert east_reply["provider_evidence"]["output"][0]["id"] == "item-call_0"
    assert east_reply["provider_evidence"]["output"][0]["arguments"] == "{  }"
    assert west_reply["output"][0]["call_id"] == west_id


def test_duplicate_native_ids_rejected_before_runner_can_dispatch():
    client = ScriptedProvider(functions("call_0", "call_0"))
    adapter = ScopedCallProvider(direct(client), "east")
    with pytest.raises(ResponsesProtocolError, match="Duplicate native call_id"):
        adapter.create({"model": "fixture", "input": "read", "tools": [SPEC]})
    assert len(client.requests) == 1
    with pytest.raises(ValueError, match="no matching pending parent"):
        adapter.create({"model": "fixture", "previous_response_id": "parent", "input": []})


@pytest.mark.parametrize("parent,outputs", [
    ("foreign", [{"type": "function_call_output", "call_id": "plaino:v1:65617374:63616c6c5f30", "output": "x"}]),
    ("parent", []),
    ("parent", [
        {"type": "function_call_output", "call_id": "plaino:v1:77657374:61", "output": "x"},
        {"type": "function_call_output", "call_id": "plaino:v1:65617374:62", "output": "y"},
    ]),
    ("parent", [
        {"type": "function_call_output", "call_id": "plaino:v1:65617374:62", "output": "b"},
        {"type": "function_call_output", "call_id": "plaino:v1:65617374:61", "output": "a"},
    ]),
    ("parent", [
        {"type": "function_call_output", "call_id": "plaino:v1:65617374:61", "output": "a"},
        {"type": "function_call_output", "call_id": "plaino:v1:65617374:61", "output": "b"},
    ]),
])
def test_malformed_or_mismatched_output_is_rejected_before_submission(parent, outputs):
    client = ScriptedProvider(functions("a", "b"))
    adapter = ScopedCallProvider(direct(client), "east")
    adapter.create({"model": "fixture", "input": "read", "tools": [SPEC]})
    with pytest.raises(ValueError):
        adapter.create({"model": "fixture", "previous_response_id": parent,
                        "instructions": "keep", "tools": [SPEC], "input": outputs})
    assert len(client.requests) == 1


def test_only_exact_outputs_are_returned_once_under_native_ids():
    terminal = {"id": "finished", "status": "completed", "output": []}
    client = ScriptedProvider(functions("a", "b"), terminal)
    adapter = ScopedCallProvider(direct(client), "east")
    response = adapter.create({"model": "fixture", "input": "read", "instructions": "exact",
                               "tools": [SPEC]})
    ids = [item["call_id"] for item in response["output"]]
    sent = {"model": "fixture", "previous_response_id": "parent", "instructions": "exact",
            "tools": [SPEC], "input": [
                {"type": "function_call_output", "call_id": ids[0], "output": "  caf\u00e9\n  "},
                {"type": "function_call_output", "call_id": ids[1], "output": "\"b\""},
            ]}
    preview = adapter.validate_request(sent)
    preview["input"].clear()
    response["native_call_ids"].clear()
    response["output"][0]["call_id"] = "foreign"
    assert response["provider_evidence"] == functions("a", "b")
    original = deepcopy(sent)
    adapter.create(sent)
    assert sent == original
    assert client.requests[1]["instructions"] == "exact"
    assert client.requests[1]["input"] == [
        {"type": "function_call_output", "call_id": "a", "output": "  caf\u00e9\n  "},
        {"type": "function_call_output", "call_id": "b", "output": "\"b\""},
    ]
    with pytest.raises(ValueError, match="no matching pending parent"):
        adapter.create(sent)
    assert len(client.requests) == 2


def test_unsupported_requests_and_streaming_decline_without_provider_io():
    client = ScriptedProvider(functions("call_0"))
    adapter = ScopedCallProvider(direct(client), "east")
    for request in (
        {"model": "fixture", "input": [{"role": "assistant", "content": "history"}]},
        {"model": "fixture", "input": "read", "tools": [{"type": "custom", "name": "other"}]},
        {"model": "fixture", "input": "read", "history": []},
    ):
        with pytest.raises(UnsupportedCapability):
            adapter.validate_request(request)
    with pytest.raises(UnsupportedCapability):
        adapter.validate_request({"model": "fixture", "input": "read"}, streaming=True)
    assert client.requests == []



@pytest.mark.parametrize("provider_error", [False, True])
def test_bounded_native_evidence_survives_projection_overflow(provider_error):
    reply = {"id": "resp-note", "status": "failed" if provider_error else "completed",
             "output": [{"type": "message", "role": "assistant", "content": [{
                 "type": "output_text", "text": "Line about an offline catalogue. " * 8}]}],
             "usage": {"input_tokens": 7, "output_tokens": 4}}
    class FailedProvider(ScriptedProvider):
        def create(self, request):
            self.requests.append(deepcopy(request))
            if provider_error:
                raise ResponsesProviderError(response=deepcopy(reply))
            return deepcopy(reply)
    limits = SnapshotLimits(max_bytes=640)
    client = FailedProvider()
    adapter = ScopedCallProvider(ResponsesProvider(
        client, capabilities=CAPABILITIES, snapshot_limits=limits), "east")
    error_type = ResponsesProviderError if provider_error else ResponsesProtocolError
    with pytest.raises(error_type) as stopped:
        adapter.create({"model": "fixture", "input": "read"})
    assert stopped.value.response["provider_evidence"] == reply
    assert stopped.value.response["id"] == "resp-note"
    assert len(client.requests) == 1


def test_translated_continuation_is_validated_before_pending_is_consumed():
    limits = SnapshotLimits(max_bytes=2400)
    native_id = chr(233) * 40
    client = ScriptedProvider(functions(native_id), final("east", "done"))
    adapter = ScopedCallProvider(ResponsesProvider(
        client, capabilities=CAPABILITIES, snapshot_limits=limits), "east")
    proposal_reply = adapter.create({"model": "fixture", "input": "read", "tools": [SPEC]})
    journal_id = proposal_reply["output"][0]["call_id"]
    base = {"model": "fixture", "previous_response_id": "parent", "input": [{
        "type": "function_call_output", "call_id": journal_id, "output": "z" * 2040}]}
    oversized = deepcopy(base)
    oversized["input"][0]["call_id"] = native_id
    assert len(json.dumps(base)) <= limits.max_bytes < len(json.dumps(oversized))
    with pytest.raises(ValueError):
        adapter.validate_request(base)
    with pytest.raises(ValueError):
        adapter.create(base)
    assert len(client.requests) == 1
    corrected = {**base, "input": [{**base["input"][0], "output": "ok"}]}
    assert adapter.validate_request(corrected)["input"][0]["call_id"] == journal_id
    assert adapter.create(corrected)["id"] == "east-final"
    assert client.requests[-1]["input"][0]["call_id"] == native_id
    assert len(client.requests) == 2


@pytest.mark.parametrize("status", ["failed", "cancelled"])
def test_provider_failure_usage_reaches_turn_runner(tmp_path, status):
    reply = {"id": "resp-failed", "status": status, "output": [],
             "usage": {"input_tokens": 7, "output_tokens": 4}}

    class FailedProvider(ScriptedProvider):
        def create(self, request):
            self.requests.append(deepcopy(request))
            raise ResponsesProviderError(response=deepcopy(reply))

    client = FailedProvider()
    adapter = ScopedCallProvider(direct(client), "east")
    with TurnStore(tmp_path / f"{status}.sqlite") as store:
        store.create_session("A")
        runner = TurnRunner(adapter, store=store)
        with pytest.raises(TurnError) as stopped:
            runner.run("A", "Read", model="fixture")
    assert stopped.value.result.telemetry["usage"]["input_tokens"] == 7
    assert stopped.value.result.telemetry["usage"]["output_tokens"] == 4
    assert stopped.value.result.responses[0]["provider_evidence"] == reply
    assert len(client.requests) == 1

def test_same_namespace_after_reopen_cannot_consume_another_grant(tmp_path):
    journal = tmp_path / "duplicate.sqlite"
    args = pinned(tmp_path, "east", "3.13")
    reads = []
    repeat = {**proposal("east", args), "id": "different-parent"}
    with services({"/east/v1/responses": [proposal("east", args), final("east", "3.13"), repeat]}) as (base, requests):
        with TurnStore(journal) as store:
            store.create_session("A")
            first = host(base, "east", "A", store, tmp_path, reads, approve=args)
            first.run("A", "Read version", model="fixture")
        with TurnStore(journal) as reopened:
            reopened.create_session("B")
            second = host(base, "east", "B", reopened, tmp_path, reads, approve=args)
            with pytest.raises(TurnError) as duplicate:
                second.run("B", "New prompt", model="another-model")
            assert isinstance(duplicate.value.__cause__, sqlite3.IntegrityError)
            assert duplicate.value.result.responses[0]["native_call_ids"] == {
                first.client.journal_call_id("call_0"): "call_0"}
            assert reopened.messages("B") == []
    assert len(reads) == 1 and len(requests) == 3
    assert rows(tmp_path / "grants.sqlite", "SELECT grant_id,revision FROM plaino_grants ORDER BY grant_id") == [
        ("grant-A", 2), ("grant-B", 1)]


def test_binding_and_snapshot_limits_apply_before_use():
    client = ScriptedProvider(functions("call_0"))
    with pytest.raises(UnsupportedCapability, match="function_calls"):
        ScopedCallProvider(ResponsesProvider(client, capabilities=ProviderCapabilities()), "east")
    for namespace in (None, " ", "\ud800", "x" * 129):
        with pytest.raises(ValueError):
            ScopedCallProvider(direct(client), namespace)
    provider = ResponsesProvider(client, capabilities=CAPABILITIES, snapshot_limits=SnapshotLimits(max_bytes=100))
    adapter = ScopedCallProvider(provider, "east")
    with pytest.raises(ValueError):
        adapter.create({"model": "fixture", "input": "x" * 100})
    assert client.requests == []
    with pytest.raises(ResponsesProtocolError):
        adapter.create({"model": "fixture", "input": "read"})
    assert len(client.requests) == 1


def test_plain_chat_needs_no_adapter():
    with services({"/plain/v1/responses": [final("plain", "Hello.")]}) as (base, requests):
        result = TurnRunner(ResponsesClient(base + "/plain/v1", timeout=3)).run("chat", "Hi", model="fixture")
    assert result.messages[-1] == {"role": "assistant", "content": "Hello."}
    assert requests == [("/plain/v1/responses", {"model": "fixture", "stream": False,
                                               "input": [{"role": "user", "content": "Hi"}]})]


@pytest.mark.parametrize("invalid", [
    {"type": "custom_tool_call"}, {"call_id": " "}, {"call_id": "first"},
    {"arguments": {}}, {"status": "in_progress"},
])
def test_rejected_batch_keeps_original_observation_without_dispatch(tmp_path, invalid):
    reply = functions("first", "second")
    reply["output"][1].update(invalid)
    client = ScriptedProvider(reply)
    with TurnStore(tmp_path / "rejected.sqlite") as store:
        store.create_session("A")
        runner = TurnRunner(ScopedCallProvider(direct(client), "east"), store=store)
        with pytest.raises(TurnError) as stopped:
            runner.run("A", "Read version", model="fixture")
        assert isinstance(stopped.value.__cause__, ResponsesProtocolError)
        turn, = store.recover("A")
        model, = turn["effects"]
        assert model["tool_call"]["type"] == "model_request"
        assert model["result"]["response"]["provider_evidence"] == reply
        assert store.messages("A") == []


def test_cannot_open_a_second_function_round():
    client = ScriptedProvider(functions("first"), functions("second"))
    adapter = ScopedCallProvider(direct(client), "east")
    reply = adapter.create({"model": "fixture", "input": "read", "tools": [SPEC]})
    sent = {"model": "fixture", "previous_response_id": "parent", "input": [{
        "type": "function_call_output", "call_id": reply["output"][0]["call_id"], "output": "done"}]}
    with pytest.raises(ResponsesProtocolError, match="additional function round"):
        adapter.create(sent)
    with pytest.raises(ValueError):
        adapter.create(sent)
    assert len(client.requests) == 2
