import hashlib
import json
import sqlite3
import subprocess
import sys
import threading
from contextlib import closing, contextmanager
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from plaino.continuation_inputs import inspect_direct_inputs


OUTPUTS = (' {"error": "private: \u2603"} ', 'e\u0301\n\U0001f680')
SIZE = sum(len(output.encode()) for output in OUTPUTS)


def recovery_row(outputs=OUTPUTS):
    request = {"model": "pin", "instructions": "Read only.",
               "input": [{"role": "user", "content": "Versions?"}],
               "tools": [{"type": "function", "name": "pin", "strict": False}]}
    calls = [{"type": "function_call", "name": "pin", "arguments": '{ "path": "pin" }',
              "call_id": f"call-{index}"} for index in range(len(outputs))]
    results = [{"type": "function_call_output", "call_id": call["call_id"], "output": output}
               for call, output in zip(calls, outputs, strict=True)]
    response = {"id": "parent", "status": "completed", "output": [{"type": "reasoning"}, *calls]}
    followup = {**request, "previous_response_id": "parent", "input": results}

    def model(index, arguments):
        return {"type": "model_request", "name": "responses.create",
                "call_id": f"turn:model:{index}", "arguments": arguments}

    def effect(identity, call, result):
        return {"effect_id": identity, "call_id": call["call_id"], "tool_call": deepcopy(call),
                "status": "unknown" if result is None else "observed", "result": deepcopy(result)}

    return {"id": 1, "session_id": "release", "turn_id": "turn", "request": request,
            "status": "needs_reconciliation", "response": None, "effects": [
                effect("first", model(0, request), {"type": "model_response", "response": response}),
                *(effect(f"read-{index}", call, results[index]) for index, call in enumerate(calls)),
                effect("lost", model(1, followup), None),
            ]}


def inspect(row, **changes):
    options = dict(session_id="release", turn_id="turn", model_effect_id="lost",
                   max_effects=4, max_calls=2, max_output_bytes=SIZE)
    return inspect_direct_inputs(row, **(options | changes))


def test_exact_fit_preserves_literal_error_and_unicode_without_aliasing():
    row = recovery_row()
    report = inspect(row)
    assert row == recovery_row()
    row["effects"][1]["result"].clear()
    row.clear()
    assert (report.session_id, report.turn_id, report.initial_model_effect_id, report.model_effect_id,
            report.parent_response_id, report.local_status) == (
                "release", "turn", "first", "lost", "parent", "unknown")
    assert [(entry.index, entry.effect_id, entry.call_id, entry.name, entry.output)
            for entry in report.entries] == [
                (0, "read-0", "call-0", "pin", OUTPUTS[0]), (1, "read-1", "call-1", "pin", OUTPUTS[1])]
    assert "private" not in repr(report)
    assert inspect(recovery_row([""]), max_output_bytes=0).entries[0].output == ""


@pytest.mark.parametrize("changes", [
    {"max_effects": 3}, {"max_calls": 1}, {"max_output_bytes": SIZE - 1}, {"max_output_bytes": True},
    {"turn_id": "other"}, {"session_id": "other"}, {"model_effect_id": "first"},
])
def test_limits_and_selection_are_all_or_nothing(changes):
    with pytest.raises(ValueError) as caught:
        inspect(recovery_row(), **changes)
    assert "private" not in str(caught.value)


@pytest.mark.parametrize("change", [
    lambda row: row.pop("id"),
    lambda row: row.update(response={"messages": []}),
    lambda row: row.update(status="published"),
    lambda row: row["request"].update(model="other"),
    lambda row: row["effects"][0]["result"]["response"].update(error={}),
    lambda row: row["effects"][0]["result"]["response"].update(status="incomplete"),
    lambda row: row["effects"][0]["result"]["response"]["output"].pop(),
    lambda row: row["effects"][0]["result"]["response"]["output"].reverse(),
    lambda row: row["effects"][1].update(effect_id="first"),
    lambda row: row["effects"][1].update(call_id="call-1"),
    lambda row: row["effects"][1]["tool_call"].update(arguments='{"path":"pin"}'),
    lambda row: row["effects"][1]["tool_call"].update(name="different"),
    lambda row: row["effects"][1]["result"].update(call_id="call-1"),
    lambda row: row["effects"][1].update(status="unknown", result=None),
    lambda row: row["effects"][2]["tool_call"].update(type="dispatch_observation"),
    lambda row: row["effects"].pop(1),
    lambda row: row["effects"].insert(2, deepcopy(row["effects"][1])),
    lambda row: row["effects"][-1].update(status="observed", result={}),
    lambda row: row["effects"][-1]["tool_call"].update(name="responses.stream"),
])
def test_reject_unrelated_or_conflicting_evidence(change):
    row = recovery_row()
    change(row)
    with pytest.raises(ValueError) as caught:
        inspect(row, max_effects=10, max_calls=8)
    assert "private" not in str(caught.value)


@pytest.mark.parametrize("change", [
    lambda request: request.update(previous_response_id="other"),
    lambda request: request.update(model="other"),
    lambda request: request.pop("instructions"),
    lambda request: request["tools"][0].update(strict=0),
    lambda request: request.update(stream=True),
    lambda request: request["input"].reverse(),
    lambda request: request["input"].pop(),
    lambda request: request["input"].append(request["input"][0]),
    lambda request: request["input"][1].update(output="\u00e9\n\U0001f680"),
])
def test_reject_changed_followup(change):
    row = recovery_row()
    change(row["effects"][-1]["tool_call"]["arguments"])
    with pytest.raises(ValueError) as caught:
        inspect(row)
    assert "private" not in str(caught.value)


def test_exclude_even_matching_prepared_proposals_and_cross_turn_model_ids():
    row = recovery_row()
    row["request"] = {"request": row["request"], "context": {}}
    row["effects"][0]["tool_call"]["arguments"] = deepcopy(row["request"])
    with pytest.raises(ValueError):
        inspect(row)
    row = recovery_row()
    last = row["effects"][-1]
    last["call_id"] = last["tool_call"]["call_id"] = "other:model:1"
    with pytest.raises(ValueError):
        inspect(row)


BOOTSTRAP = '''
import json, os, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import plaino
assert Path(plaino.__file__).resolve().is_relative_to(sys.argv[1])
from plaino.store import TurnStore

read = os.read
def count_reads(fd, size):
    data = read(fd, size)
    if data:
        print(data.hex(), file=sys.stderr)
    return data
os.read = count_reads
'''


RUN = '''
from plaino.file_tools import ScopedFiles
from plaino.responses import ResponsesClient
from plaino.session import ToolObservations, TurnError, TurnRunner
from plaino.tools import ToolRegistry

pins = json.loads(sys.argv[3])
files = ScopedFiles("pins", max_source_bytes=4, max_read_bytes=4)
reads = []
def read_pin(channel):
    result = files.read_file(channel, pins[channel], 0, 4, 4)
    if result.get("kind") == "evidence":
        reads.append((channel, result["text"]))
    return result

observations = ToolObservations()
tools = ToolRegistry(observe=observations)
tools.register("read_pin", "Read an approved version pin.", {
    "type": "object", "properties": {"channel": {"type": "string", "enum": list(pins)}},
    "required": ["channel"], "additionalProperties": False,
}, read_pin)
with TurnStore("continuation.sqlite") as store:
    runner = TurnRunner(ResponsesClient(sys.argv[2], timeout=5), tools, store,
                        tool_observations=observations)
    try:
        runner.run("release", sys.argv[4], model="loopback", instructions="Read pins only.")
    except TurnError as error:
        assert not error.result.messages
        print(json.dumps([error.code, error.result.telemetry["status"],
                          [event["phase"] for event in observations.events()], reads]))
    else:
        raise AssertionError("unexpected answer")
    assert store.messages("release") == []
'''


INSPECT = '''
from dataclasses import asdict
from plaino.continuation_inputs import inspect_direct_inputs
with TurnStore("continuation.sqlite", read_only=True) as store:
    page = store.recovery_page("release", limit=1, max_effects=4, max_bytes=32768)
    assert page["exhausted"] and store.messages("release") == []
    row, = page["rows"]
lost, = [effect for effect in row["effects"] if effect["status"] == "unknown"]
assert lost["tool_call"]["type"] == "model_request"
report = inspect_direct_inputs(row, session_id="release", turn_id=row["turn_id"],
                               model_effect_id=lost["effect_id"], max_effects=4,
                               max_calls=2, max_output_bytes=2048)
print(json.dumps(asdict(report)))
'''


def test_installed_reopen_unknown_direct_followup(tmp_path):
    root = Path(__file__).resolve().parents[1]
    target = tmp_path / "installed"
    assert not tmp_path.resolve().is_relative_to(root)

    def run(*args):
        result = subprocess.run([sys.executable, "-I", "-B", "-W", "error", *args], cwd=tmp_path,
                                capture_output=True, text=True, encoding="utf-8", timeout=90)
        assert result.returncode == 0, result.stdout + result.stderr
        return result

    offline = ["--no-cache-dir", "--no-index", "--no-deps"]
    run("-m", "pip", "wheel", *offline, "--no-build-isolation", "--wheel-dir", tmp_path, root)
    wheel, = tmp_path.glob("*.whl")
    run("-m", "pip", "install", *offline, "--target", target, wheel)

    versions = {"released": b"3.13", "testing": b"3.14"}
    pins = tmp_path / "pins"
    pins.mkdir()
    for channel, version in versions.items():
        (pins / channel).write_bytes(version)
    revisions = {name: "sha256:" + hashlib.sha256(data).hexdigest() for name, data in versions.items()}
    calls = [{"type": "function_call", "name": "read_pin", "call_id": f"call-{name}",
              "arguments": json.dumps({"channel": name})} for name in versions]
    reply = json.dumps({"id": "pin-parent", "status": "completed", "output": calls}).encode()
    requests, bodies = [], []

    class Peer(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            requests.append((self.command, self.path))
            self.send_error(405)

        def do_POST(self):
            requests.append((self.command, self.path))
            bodies.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            if len(bodies) != 1:
                self.close_connection = True
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

    database = tmp_path / "continuation.sqlite"
    with HTTPServer(("127.0.0.1", 0), Peer) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
        thread.start()
        base = f"http://127.0.0.1:{server.server_port}/direct/v1"

        def host(code, *args, reads=()):
            result = run("-S", "-c", BOOTSTRAP + code, target, base, json.dumps(revisions), *args)
            assert result.stderr.splitlines() == [data.hex() for data in reads]
            return result.stdout

        try:
            create = '''
with TurnStore("continuation.sqlite") as store:
    store.create_session("release")
'''
            failure = json.loads(host(create + RUN, "Which versions?", reads=versions.values()))
            assert failure == ["boundary_error", "unknown", ["attempted", "completed"] * 2,
                               [["released", "3.13"], ["testing", "3.14"]]]
            before = database.read_bytes()
            report = json.loads(host(INSPECT))
            status = host('''
from plaino.cli import main
raise SystemExit(main(["--state", "continuation.sqlite", "--session-id", "release", "--state-status"]))
''')
            assert database.read_bytes() == before
            successor = json.loads(host(RUN, "Continue?"))
            assert successor == ["needs_reconciliation", "needs_reconciliation", [], []]
        finally:
            server.shutdown()
            thread.join(timeout=5)
            assert not thread.is_alive()

    assert requests == [("POST", "/direct/v1/responses")] * 2
    initial, followup = bodies
    assert [tool["name"] for tool in initial["tools"]] == ["read_pin"]
    assert followup["previous_response_id"] == report["parent_response_id"] == "pin-parent"
    assert report["local_status"] == "unknown"
    turn, = json.loads(status)["turns"]
    assert turn["turn_id"] == report["turn_id"] and turn["status"] == "needs_reconciliation"
    assert [effect["status"] for effect in turn["effects"]] == ["observed"] * 3 + ["unknown"]
    assert database.read_bytes() == before
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as connection:
        assert connection.execute("SELECT count(*) FROM messages WHERE session_id='release'").fetchone() == (0,)
        assert connection.execute("SELECT turn_id, response_json FROM turns").fetchall() == [(turn["turn_id"], None)]
        assert connection.execute("SELECT effect_id FROM effects WHERE result_json IS NULL AND "
                                  "json_extract(tool_call_json,'$.name')='responses.create'").fetchall() == [
                                      (report["model_effect_id"],)]
        effects = connection.execute("SELECT effect_id, call_id FROM effects ORDER BY rowid").fetchall()
    assert effects[0] == (report["initial_model_effect_id"], turn["turn_id"] + ":model:0")
    assert effects[-1] == (report["model_effect_id"], turn["turn_id"] + ":model:1")
    verified = []
    for index, (channel, entry, sent, effect) in enumerate(zip(
            versions, report["entries"], followup["input"], effects[1:-1], strict=True)):
        assert (entry["index"], entry["name"], entry["call_id"]) == (index, "read_pin", f"call-{channel}")
        assert (entry["effect_id"], entry["call_id"]) == effect
        assert sent["type"] == "function_call_output" and sent["call_id"] == entry["call_id"]
        assert sent["output"].encode() == entry["output"].encode()
        evidence = json.loads(entry["output"])
        assert evidence["source"]["path"] == channel and evidence["source"]["revision"] == revisions[channel]
        assert evidence["text"].encode() == versions[channel]
        verified.append(f'{entry["call_id"]}={evidence["text"]}')
    assert " ".join(verified) == "call-released=3.13 call-testing=3.14"
    print(" ".join(verified))
    print(status, end="")


def test_later_lookup_requires_a_complete_consistent_chain():
    row = recovery_row()
    effects = row["effects"]
    middle = effects[-1]
    call = {**effects[1]["tool_call"], "call_id": "call-ci"}
    result = {"type": "function_call_output", "call_id": "call-ci", "output": "3.14"}
    response = {"id": "r2", "status": "completed", "previous_response_id": "parent", "output": [call]}
    middle.update(effect_id="middle", status="observed", result={"type": "model_response", "response": response})
    effects.append({"effect_id": "ci", "call_id": "call-ci", "tool_call": deepcopy(call),
                    "status": "observed", "result": result})
    final = deepcopy(middle["tool_call"])
    final["call_id"] = "turn:model:2"
    final["arguments"].update(previous_response_id="r2", input=[deepcopy(result)])
    effects.append({"effect_id": "lost", "call_id": final["call_id"], "tool_call": final,
                    "status": "unknown", "result": None})

    limits = dict(max_effects=6, max_calls=3, max_output_bytes=SIZE + 4)
    report = inspect(row, **limits)
    assert report.parent_response_id == "r2"
    entry, = report.entries
    assert (entry.index, entry.effect_id, entry.output) == (0, "ci", "3.14")
    for name, limit in limits.items():
        with pytest.raises(ValueError) as caught:
            inspect(row, **{**limits, name: limit - 1})
        assert "private" not in str(caught.value)

    def skip_model(chain):
        chain[3]["call_id"] = chain[3]["tool_call"]["call_id"] = "turn:model:3"

    for change in (
        lambda chain: chain[3]["tool_call"]["arguments"].update(previous_response_id="wrong"),
        lambda chain: chain[1]["result"].update(output="changed private output"),
        lambda chain: chain[3]["tool_call"]["arguments"]["input"].reverse(),
        lambda chain: chain[3]["tool_call"]["arguments"].pop("instructions"),
        lambda chain: chain[3]["tool_call"]["arguments"].update(model="foreign"),
        lambda chain: chain[3]["tool_call"]["arguments"]["tools"][0].update(strict=0),
        lambda chain: chain[3]["result"]["response"].update(previous_response_id=None),
        lambda chain: chain[0]["result"]["response"].update(previous_response_id="foreign"),
        lambda chain: chain[3]["result"]["response"].update(incomplete_details={}),
        lambda chain: chain[3]["result"]["response"].update(error={}),
        lambda chain: chain[3]["result"]["response"].update(status="incomplete"),
        lambda chain: chain[0]["result"]["response"].update(incomplete_details={}),
        lambda chain: chain[3]["result"]["response"]["output"].append(
            {"type": "message", "status": "incomplete"}),
        lambda chain: chain[3]["result"]["response"]["output"].append({"type": "custom_tool_call"}),
        lambda chain: chain[4].update(effect_id="read-0"),
        lambda chain: chain[4]["tool_call"].update(call_id="call-0"),
        lambda chain: chain[4]["tool_call"].update(arguments="changed private arguments"),
        lambda chain: chain[4]["result"].update(call_id="foreign"),
        lambda chain: chain[3].update(status="unknown", result=None),
        lambda chain: chain[3]["result"]["response"]["output"].clear(),
        lambda chain: chain.pop(2),
        skip_model,
    ):
        changed = deepcopy(row)
        change(changed["effects"])
        with pytest.raises(ValueError) as caught:
            inspect(changed, **limits)
        assert "private" not in str(caught.value)
    extra = deepcopy(row)
    extra["effects"].insert(4, {"effect_id": "extra", "call_id": "other", "status": "observed",
                                "tool_call": {"type": "dispatch_observation", "call_id": "other"}, "result": {}})
    with pytest.raises(ValueError):
        inspect(extra, max_effects=7, max_calls=4, max_output_bytes=SIZE + 4)
    response["id"] = final["arguments"]["previous_response_id"] = "parent"
    with pytest.raises(ValueError):
        inspect(row, **limits)
    print("earlier mismatch rejected; exact budget accepted")


LATER_RUN = '''
from plaino.file_tools import ScopedFiles
from plaino.responses import ResponsesClient
from plaino.session import ToolObservations, TurnError, TurnRunner
from plaino.tools import ToolRegistry

pins = json.loads(sys.argv[3])
files = ScopedFiles("pins", max_source_bytes=4, max_read_bytes=4)
reads = []
def read_pin(channel):
    result = files.read_file(channel, pins[channel], 0, 4, 4)
    if result.get("kind") == "evidence":
        reads.append((channel, result["text"]))
    return result

observations = ToolObservations()
tools = ToolRegistry(observe=observations)
tools.register("read_pin", "Read an approved version pin.", {
    "type": "object", "properties": {"channel": {"type": "string", "enum": list(pins)}},
    "required": ["channel"], "additionalProperties": False,
}, read_pin)
with TurnStore(database) as store:
    prior = store.messages("release")
    runner = TurnRunner(ResponsesClient(sys.argv[2], timeout=5), tools, store,
                        tool_observations=observations)
    try:
        runner.run("release", sys.argv[5], model="loopback", instructions="Read pins only.", max_tool_rounds=2)
    except TurnError as error:
        assert not error.result.messages
        print(json.dumps([error.code, error.result.telemetry["status"],
                          [event["phase"] for event in observations.events()], reads]))
    else:
        raise AssertionError("unexpected answer")
    assert store.messages("release") == prior
'''


def pin_call(name):
    return {"type": "function_call", "name": "read_pin", "call_id": f"call-{name}",
            "arguments": json.dumps({"channel": name})}


@contextmanager
def installed_peer(database, versions, replies, path="/v1"):
    tmp_path = database.parent
    root = Path(__file__).resolve().parents[1]
    target = tmp_path / "installed"
    assert not tmp_path.resolve().is_relative_to(root)

    def run(*args):
        result = subprocess.run([sys.executable, "-I", "-B", "-W", "error", *args], cwd=tmp_path,
                                capture_output=True, text=True, encoding="utf-8", timeout=90)
        assert result.returncode == 0, result.stdout + result.stderr
        return result

    offline = ["--no-cache-dir", "--no-index", "--no-deps"]
    run("-m", "pip", "wheel", *offline, "--no-build-isolation", "--wheel-dir", tmp_path, root)
    wheel, = tmp_path.glob("*.whl")
    run("-m", "pip", "install", *offline, "--target", target, wheel)

    pins = tmp_path / "pins"
    pins.mkdir()
    for channel, version in versions.items():
        (pins / channel).write_bytes(version)
    revisions = {name: "sha256:" + hashlib.sha256(data).hexdigest() for name, data in versions.items()}
    requests, bodies = [], []

    class Peer(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            requests.append((self.command, self.path))
            self.send_error(405)

        def do_POST(self):
            requests.append((self.command, self.path))
            bodies.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            if len(bodies) > len(replies):
                self.close_connection = True
                return
            response = replies[len(bodies) - 1]
            if bodies[-1].get("previous_response_id") != response.get("previous_response_id"):
                self.send_error(400)
                return
            reply = json.dumps(response).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

    with HTTPServer(("127.0.0.1", 0), Peer) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
        thread.start()
        base = f"http://127.0.0.1:{server.server_port}{path}"

        def host(code, *args, reads=()):
            result = run("-S", "-c", BOOTSTRAP + "database = sys.argv[4]\n" + code, target, base, json.dumps(revisions), database.name, *args)
            assert result.stderr.splitlines() == [data.hex() for data in reads]
            return result.stdout

        try:
            yield host, requests, bodies, revisions
        finally:
            server.shutdown()
            thread.join(timeout=5)
            assert not thread.is_alive()


CREATE = '''
with TurnStore(database) as store:
    store.create_session("release")
'''
STATUS = '''
from plaino.cli import main
raise SystemExit(main(["--state", database, "--session-id", "release", "--state-status"]))
'''


INSPECT_LATER = '''
from dataclasses import asdict
from plaino.continuation_inputs import inspect_direct_inputs
with TurnStore(database, read_only=True) as store:
    pending = store.unobserved_page(limit=1, max_metadata_bytes=1024)
    assert pending["exhausted"]
    lost, = pending["rows"]
    assert lost["session_id"] == "release" and lost["call_id"] == lost["turn_id"] + ":model:2"
    position = lost["turn_position"]
    page = store.recovery_page("release", after_id=position - 1, upper_id=position,
                               limit=1, max_effects=5, max_bytes=32768)
    row, = page["rows"]
    assert row["id"] == position
report = inspect_direct_inputs(row, session_id="release", turn_id=lost["turn_id"],
                               model_effect_id=lost["effect_id"], max_effects=5,
                               max_calls=2, max_output_bytes=2048)
print(json.dumps(asdict(report)))
'''


def test_installed_reopen_lost_second_lookup_answer(tmp_path):
    check_second_lookup(tmp_path, prior=True)


def test_installed_lost_second_lookup_in_fresh_session(tmp_path):
    check_second_lookup(tmp_path, prior=False)


def check_second_lookup(tmp_path, *, prior):
    database = tmp_path / "release.sqlite"
    versions = {"release": b"3.13", "ci": b"3.14"}
    replies = [{"id": "r1", "status": "completed", "output": [pin_call("release")]},
               {"id": "r2", "status": "completed", "previous_response_id": "r1", "output": [pin_call("ci")]}]
    history = []
    if prior:
        history = [{"role": "user", "content": "Ready?"}, {"role": "assistant", "content": "Earlier answer."}]
        replies.insert(0, {"id": "prior", "status": "completed", "output": [
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Earlier answer."}]}]})

    with installed_peer(database, versions, replies) as (host, requests, bodies, revisions):
        if prior:
            assert host('''
from plaino.cli import main
raise SystemExit(main(["--anonymous", "--base-url", sys.argv[2], "--model", "loopback",
                       "--state", database, "--session-id", "release", "Ready?"]))
''') == "Earlier answer.\n"
        else:
            host(CREATE)
        failure = json.loads(host(LATER_RUN, "Compare versions.", reads=versions.values()))
        assert failure == ["boundary_error", "unknown", ["attempted", "completed"] * 2,
                           [["release", "3.13"], ["ci", "3.14"]]]
        before = database.read_bytes()
        (tmp_path / "pins" / "ci").write_bytes(b"3.15")
        report = json.loads(host(INSPECT_LATER))
        status = host(STATUS)
        assert database.read_bytes() == before
        assert json.loads(host(LATER_RUN, "Continue?")) == ["needs_reconciliation", "needs_reconciliation", [], []]
        assert database.read_bytes() == before

    assert requests == [("POST", "/v1/responses")] * (4 if prior else 3)
    check_lookup_evidence(database, history, versions, revisions, bodies, report, status)


def check_lookup_evidence(database, history, versions, revisions, bodies, report, status):
    initial, second, final = bodies[-3:]
    common = {"model": "loopback", "stream": False, "instructions": "Read pins only.", "tools": [{
        "type": "function", "name": "read_pin", "description": "Read an approved version pin.", "strict": False,
        "parameters": {"type": "object", "properties": {"channel": {"type": "string", "enum": ["release", "ci"]}},
                       "required": ["channel"], "additionalProperties": False},
    }]}
    assert initial == {**common, "input": [*history, {"role": "user", "content": "Compare versions."}]}
    turns = json.loads(status)["turns"]
    assert [turn["status"] for turn in turns] == (["published"] if history else []) + ["needs_reconciliation"]
    turn_id = turns[-1]["turn_id"]
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as connection:
        messages = connection.execute("SELECT content FROM messages WHERE session_id='release'").fetchall()
        assert [json.loads(content)["messages"] for content, in messages] == ([history] if history else [])
        pending = connection.execute("SELECT turn_id FROM turns WHERE session_id='release' AND response_json IS NULL")
        assert pending.fetchall() == [(turn_id,)]
        effects = connection.execute("SELECT effect_id, call_id, tool_call_json, result_json FROM effects "
                                     "WHERE turn_id=? ORDER BY rowid", (turn_id,)).fetchall()
    assert [effect[1] for effect in effects] == [turn_id + ":model:0", "call-release", turn_id + ":model:1",
                                                "call-ci", turn_id + ":model:2"]
    assert turns[-1]["effects"] == [
        {"effect_id": identity, "call_id": call_id, "status": "unknown" if index == 4 else "observed"}
        for index, (identity, call_id, _, _) in enumerate(effects)]
    assert effects[-1][3] is None
    for effect, sent in zip(effects[::2], (initial, second, final), strict=True):
        attempted = json.loads(effect[2])["arguments"]
        assert "stream" not in attempted and sent == {**attempted, "stream": False}
    for channel, parent, request, effect in zip(versions, ("r1", "r2"), (second, final), effects[1::2], strict=True):
        assert json.loads(effect[2]) == pin_call(channel)
        observed = json.loads(effect[3])
        assert observed["type"] == "function_call_output" and observed["call_id"] == f"call-{channel}"
        assert request == {**common, "previous_response_id": parent, "input": [observed]}
        evidence = json.loads(observed["output"])
        assert evidence["source"]["path"] == channel and evidence["source"]["revision"] == revisions[channel]
        assert evidence["text"].encode() == versions[channel]
    assert report == {"session_id": "release", "turn_id": turn_id, "initial_model_effect_id": effects[0][0],
                      "model_effect_id": effects[-1][0], "parent_response_id": "r2", "local_status": "unknown",
                      "entries": [{"index": 0, "effect_id": effects[3][0], "name": "read_pin", "call_id": "call-ci",
                                   "output": final["input"][0]["output"]}]}
    entry, = report["entries"]
    print(report["parent_response_id"], entry["call_id"], json.loads(entry["output"])["text"], report["local_status"])
    print(status, end="")
