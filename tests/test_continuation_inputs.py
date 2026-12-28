import hashlib
import json
import sqlite3
import subprocess
import sys
import threading
from contextlib import closing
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
