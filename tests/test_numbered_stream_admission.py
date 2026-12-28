"""Consecutive provider events gate a real, single-use file read on scripted SSE."""

from contextlib import closing, contextmanager
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import venv

import pytest

from plaino.grant_store import GrantStore
from plaino.store import TurnStore
from plaino.streaming_turn import NumberedStreamingTurnLimits, StreamingTurn, StreamingTurnLimits
from test_streaming_store import events, provider, tool_call, tool_stream, wire


def test_numbered_limits_preserve_existing_budgets():
    for invalid in (True, False, -1, 1.0, "1", None):
        with pytest.raises(ValueError, match="first_sequence"):
            NumberedStreamingTurnLimits(first_sequence=invalid)
    with pytest.raises(ValueError, match="max_events"):
        NumberedStreamingTurnLimits(max_events=0)
    limits = NumberedStreamingTurnLimits(first_sequence=7, max_raw_chars=500)
    assert isinstance(limits, StreamingTurnLimits)
    assert asdict(limits) == {**asdict(StreamingTurnLimits(max_raw_chars=500)), "first_sequence": 7}


@pytest.mark.parametrize("number", [{}, {"sequence_number": None}, {"sequence_number": 8},
                                    {"sequence_number": 7}, {"sequence_number": 10},
                                    {"sequence_number": 9.0}])
def test_discontinuity_excludes_occurrence_and_stops_pulling(number):
    created, delta, metadata, terminal = events()
    prefix = [dict(created, sequence_number=7), dict(metadata, sequence_number=8)]
    pending = iter([*prefix, {**delta, **number}, dict(terminal, sequence_number=9)])

    class Client:
        closes = pulls = 0

        def stream(self, payload):
            return self

        def __iter__(self):
            return self

        def __next__(self):
            self.pulls += 1
            return next(pending)

        def close(self):
            self.closes += 1

    client, delivered = Client(), []
    turn = StreamingTurn(client, {}, limits=NumberedStreamingTurnLimits(first_sequence=7),
                         on_output=delivered.append)
    result = turn.run()
    assert result.status == "failed" and result.error == "sequence_discontinuity"
    assert result.response_id == "resp-1" and result.terminal_status is None
    assert result.raw_evidence == tuple(prefix)
    assert tuple(delivered) == result.output_events
    assert [item.event.reference.sequence for item in delivered] == [7, 8]
    assert result.telemetry["event_count"] == 2
    assert result.telemetry["time_to_first_text_seconds"] is None
    assert turn.close() is turn.run() is result
    assert (client.pulls, client.closes) == (3, 1)


@pytest.fixture(scope="module")
def installed(tmp_path_factory):
    directory = tmp_path_factory.mktemp("numbered-wheel")
    root = Path(__file__).resolve().parents[1]
    assert not directory.resolve().is_relative_to(root)
    environment = directory / "host"
    venv.EnvBuilder(with_pip=False).create(environment)
    python = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    pip = [sys.executable, "-I", "-B", "-m", "pip"]
    offline = ["--no-index", "--no-cache-dir", "--no-deps"]
    subprocess.run([*pip, "wheel", *offline, "--no-build-isolation", "--wheel-dir", directory, root],
                   cwd=directory, check=True, timeout=90)
    wheel, = directory.glob("*.whl")
    subprocess.run([*pip, "--python", python, "install", *offline, wheel],
                   cwd=directory, check=True, timeout=90)
    return [python, "-I", "-B", "-W", "error"]


@contextmanager
def endpoint(*rounds):
    paths = []

    def respond(handler, request):
        paths.append(handler.path)
        body = wire(rounds[len(paths) - 1])
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)

    with provider(respond=respond) as (base, requests):
        yield base + "/v1", requests
    assert paths == ["/v1/responses"] * len(rounds)
    assert all(request["stream"] is True for request in requests)


def test_installed_standalone_checks_first_and_provider_failure_events(installed, tmp_path):
    created = dict(events()[0], sequence_number=0)
    failure = {"type": "response.failed", "response": {"id": "resp-1", "status": "failed"}}
    rounds = [[dict(created, sequence_number=False)], [created, dict(failure, sequence_number=2)],
              [created, dict(failure, sequence_number=1)]]
    probe = r'''
import sys
from plaino.responses import ResponsesClient
from plaino.streaming_turn import NumberedStreamingTurnLimits, StreamingTurn

client = ResponsesClient(sys.argv[1], timeout=3)
for count, error in [(0, "sequence_discontinuity"), (1, "sequence_discontinuity"), (2, "provider_error")]:
    outputs = []
    result = StreamingTurn(client, {"model": "fixture", "input": "Check the version."},
                           limits=NumberedStreamingTurnLimits(), on_output=outputs.append).run()
    assert result.status == "failed" and result.error == error, result
    assert result.response_id == ("resp-1" if count else None)
    assert len(result.raw_evidence) == result.telemetry["event_count"] == len(outputs) == count
'''
    with endpoint(*rounds) as (base, requests):
        subprocess.run([*installed, "-c", probe, base], cwd=tmp_path, check=True, timeout=20)


HOST = r'''
import json
from pathlib import Path
import sys

import plaino
from plaino.file_tools import ScopedFiles
from plaino.grant_store import GrantStore
from plaino.responses import ResponsesClient
from plaino.session import ToolObservations
from plaino.store import TurnStore
from plaino.streaming_store import DurableStreamingTurnError, DurableStreamingTurnRunner
from plaino.streaming_turn import NumberedStreamingTurnLimits
from plaino.tool_permissions import grant_permission
from plaino.world_tools import GrantSelection, WorldTool, WorldTools

assert Path(plaino.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
base, journal, revision = sys.argv[1:]
root = Path.cwd() / "project"
files = ScopedFiles(root)
entered = []

def read(path, revision):
    entered.append([path, revision])
    return files.read_file(path, revision, 0, 4, 4)

schema = {"type": "object", "properties": {"path": {"type": "string"}, "revision": {"type": "string"}},
          "required": ["path", "revision"], "additionalProperties": False}
reader = WorldTool("read_version", "Read four pinned version characters", schema, "read",
                   "version-v1:" + str(root), lambda **values: None, read)
grants = GrantStore("grants.sqlite")
observations = ToolObservations()
with TurnStore(journal) as store:
    store.create_session("chat")
    tools = WorldTools(session_id="chat", store=store, grants=grants, observations=observations,
                       tools=[reader], select_grant=lambda call: GrantSelection("approved", 1),
                       clock=lambda: 110)
    proposal = tools.proposal("read_version", {"path": "VERSION", "revision": revision})
    grants.create(grant_permission(proposal, source="user", user_event_id="approve-version",
                                   grant_id="approved", now=100, expires_at=200, one_use=True))
    runner = DurableStreamingTurnRunner(ResponsesClient(base, timeout=3), store, tools=tools,
                                        tool_observations=observations,
                                        limits=NumberedStreamingTurnLimits(first_sequence=0))
    with tools.bind_stream(runner):
        try:
            result = runner.run("chat", "Read the version", model="fixture", max_tool_rounds=1)
        except DurableStreamingTurnError as error:
            assert error.code == "stream_unknown" and not error.evidence_write_failed
            assert error.stream_result.error == "sequence_discontinuity"
            outcome = error.stream_result.status
        else:
            outcome = result.publication["messages"][-1]["content"]
print(json.dumps({"outcome": outcome, "entered": entered}))
'''


def inspect_interruption(installed, directory, journal, base):
    command = [*installed, "-m", "plaino.cli", "--state", journal, "--session-id", "chat", "--durable-stream"]
    status = subprocess.run([*command, "--state-status"], cwd=directory, capture_output=True,
                            text=True, check=True, timeout=15)
    turn, = json.loads(status.stdout)["turns"]
    assert turn["status"] == "needs_reconciliation"
    assert sum(effect["status"] == "unknown" for effect in turn["effects"]) == 2
    blocked = subprocess.run([*command, "--model", "fixture", "--base-url", base,
                              "--api-key-env", "TEST_CHAT_KEY", "Read again"], cwd=directory,
                             env={**os.environ, "TEST_CHAT_KEY": "loopback-only"},
                             capture_output=True, text=True, timeout=15)
    assert blocked.returncode == 1 and not blocked.stdout
    assert "no work sent" in blocked.stderr and "needs_reconciliation" in blocked.stderr
    print(turn["status"], journal)


def run_version_host(installed, directory, journal_name, *, gap_round=None):
    journal = directory / journal_name
    project = directory / "project"
    project.mkdir()
    raw = b"3.14\n"
    (project / "VERSION").write_bytes(raw)
    revision = "sha256:" + hashlib.sha256(raw).hexdigest()
    arguments = {"path": "VERSION", "revision": revision}
    call = tool_call("version-call", "read_version", json.dumps(arguments))
    created, *_, terminal = events("answer", "version=3.14")
    rounds = [tool_stream(call), [created, terminal]]
    if gap_round == 1:
        rounds = rounds[:1]
    for index, (start, end) in enumerate(rounds, 1):
        start["sequence_number"] = 0
        end["sequence_number"] = 2 if index == gap_round else 1

    with endpoint(*rounds) as (base, requests):
        host = subprocess.run([*installed, "-c", HOST, base, journal, revision], cwd=directory,
                              text=True, stdout=subprocess.PIPE, check=True, timeout=20)
        report = json.loads(host.stdout)
        if gap_round:
            assert report["outcome"] == "failed"
            inspect_interruption(installed, directory, journal, base)
    with TurnStore(journal, read_only=True) as store:
        turn, = store.recover("chat")
        messages = store.messages("chat")
    assert turn["request"]["limits"] == {**asdict(StreamingTurnLimits()), "first_sequence": 0}
    effects = turn["effects"]
    models = [effect for effect in effects if effect["tool_call"]["type"] == "model_request"]
    publication, = [effect for effect in effects if effect["tool_call"]["type"] == "stream_publication"]
    calls = [effect for effect in effects if effect["tool_call"]["type"] == "function_call"]
    assert [model["tool_call"]["arguments"] for model in models] == requests
    grants = GrantStore(directory / "grants.sqlite", read_only=True)
    grant = grants.get("approved")
    receipts = grants.list_receipts("chat", max_receipts=1, max_bytes=10000)
    with closing(sqlite3.connect(journal)) as database:
        published, = database.execute("SELECT count(*) FROM events WHERE kind='published'").fetchone()
        unknown, = database.execute("SELECT count(*) FROM effects WHERE result_json IS NULL").fetchone()
        attempts, = database.execute(
            "SELECT count(*) FROM effects WHERE json_extract(tool_call_json,'$.type')='function_call'"
        ).fetchone()
    assert published == (0 if gap_round else 1)
    assert unknown == (2 if gap_round else 0)
    assert attempts == len(calls) == (0 if gap_round == 1 else 1)
    if gap_round:
        assert turn["status"] == "needs_reconciliation" and turn["response"] is None and not messages
        assert models[-1]["status"] == publication["status"] == "unknown"
        evidence, = [effect["tool_call"]["arguments"] for effect in effects
                     if effect["tool_call"]["type"] == "stream_evidence"]
        assert evidence["model_effect_id"] == models[-1]["effect_id"]
        diagnostic = evidence["observation"]
        assert diagnostic["error"] == "sequence_discontinuity" and diagnostic["terminal_status"] is None
        assert diagnostic["raw_evidence"] == [rounds[-1][0]]
        assert diagnostic["response_id"] == rounds[-1][0]["response"]["id"]
        assert diagnostic["telemetry"]["event_count"] == len(diagnostic["output_events"]) == 1
    if gap_round == 1:
        assert not report["entered"] and not receipts
        assert grant.revision == 1 and grant.grant.consumed_at is None
        assert {effect["tool_call"]["type"] for effect in effects} == {
            "model_request", "stream_publication", "stream_evidence"}
        return

    assert report["entered"] == [["VERSION", revision]]
    receipt, = receipts
    assert grant.revision == 2 and grant.grant.consumed_at == 110
    assert receipt.grant == grant.grant and receipt.attempt_id == calls[0]["effect_id"]
    assert calls[0]["tool_call"] == call and calls[0]["status"] == "observed"
    assert models[0]["result"]["raw_evidence"] == rounds[0]
    assert requests[1]["previous_response_id"] == "tool-response"
    returned, = requests[1]["input"]
    assert returned == calls[0]["result"]["result"]
    assert returned["call_id"] == receipt.call_id == "version-call"
    evidence = json.loads(returned["output"])
    assert evidence["source"]["revision"] == revision and evidence["text"] == "3.14"
    if not gap_round:
        assert models[1]["result"]["raw_evidence"] == rounds[1]
        assert turn["status"] == "published" and publication["status"] == "observed"
        stored, = messages
        assert json.loads(stored["content"]) == turn["response"]
        assert turn["response"]["messages"] == [
            {"role": "user", "content": "Read the version"},
            {"role": "assistant", "content": "version=3.14"},
        ]
        assert report["outcome"] == "version=3.14"
        print(report["outcome"], f"reads={len(report['entered'])}")


def test_gap_blocks_granted_read(installed, tmp_path):
    run_version_host(installed, tmp_path, "stream-gap.sqlite", gap_round=1)


def test_consecutive_rounds_publish_once(installed, tmp_path):
    run_version_host(installed, tmp_path, "stream-complete.sqlite")


def test_second_round_gap_keeps_spent_grant(installed, tmp_path):
    run_version_host(installed, tmp_path, "continuation-gap.sqlite", gap_round=2)
