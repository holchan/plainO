"""Inspect a scripted provider failure across real HTTP, CLI restarts and SQLite."""

from contextlib import closing
import json
import os
import sqlite3
import subprocess
import sys

import pytest

from plaino.responses import (
    MAX_DIRECT_BODY_BYTES, ResponsesClient, ResponsesHTTPError, ResponsesProtocolError,
    ResponsesProviderError, ResponsesTransportError,
)
from test_cli import adopt_cli_rule, installed_cli, saved_state_snapshot, sse_reply, sse_wire, stream_events
from test_responses import json_reply, provider, reply


PRIVATE = "private lookup detail"
FAILED = {
    "id": "resp-lost", "status": "failed", "model": "observed-model",
    "error": {"code": "server_error", "message": f"  {PRIVATE}  ", "param": None},
    "output": [{"type": "message", "content": [{"type": "output_text", "text": "Unpublished"}]}],
    "usage": {"output_tokens": 4}, "extension": {"labels": ["caf\u00e9"]},
}


@pytest.fixture
def installed(installed_cli):
    destination, target = installed_cli
    bootstrap = f"""
import json, runpy, sys
from pathlib import Path
sys.path.insert(0, {str(target)!r})
import plaino
assert Path(plaino.__file__).resolve().is_relative_to(Path(sys.path[0]))
"""

    def run(script, *arguments, stdin=b""):
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-W", "error", "-c", bootstrap + script, *arguments],
            cwd=destination, env={**os.environ, "CHAT_KEY": "loopback-test-key"},
            input=stdin, capture_output=True, timeout=15, check=False,
        )
        assert PRIVATE.encode() not in result.stdout + result.stderr
        return result

    return run


def test_installed_client_explicit_failed_lookup(installed):
    expected = {**FAILED, "id": "resp/\u00e9?#%"}
    with provider(json_reply(expected)) as (base, requests):
        result = installed("""
from plaino.responses import ResponsesClient, ResponsesProviderError
client = ResponsesClient(sys.argv[1], timeout=3)
expected = json.load(sys.stdin)
identity = expected["id"]
for flag in (0, 1, None, "yes", []):
    try:
        client.retrieve(identity, include_failed_response=flag)
    except TypeError as error:
        assert "include_failed_response" in str(error)
    else:
        raise AssertionError("Accepted a non-boolean flag")
try:
    client.retrieve(identity, True)
except TypeError:
    pass
else:
    raise AssertionError("Accepted positional opt-in")
try:
    client.retrieve(identity)
except ResponsesProviderError as error:
    assert error.response == expected and expected["error"]["message"].strip() not in str(error)
else:
    raise AssertionError("Default lookup must raise")
observed = client.retrieve(identity, include_failed_response=True)
assert observed == expected
observed["error"]["message"] = "edited"
assert client.retrieve(identity, include_failed_response=True) == expected
""", base + "/v1/responses/", stdin=json.dumps(expected).encode())
        assert (result.returncode, result.stdout, result.stderr) == (0, b"", b"")
    assert [(item["method"], item["path"], item["body"]) for item in requests] == [
        ("GET", "/v1/responses/resp%2F%C3%A9%3F%23%25", b"")
    ] * 3


@pytest.mark.parametrize("changes", [
    {"output": {}}, {"error": None}, {"error": "server_error"},
    {"error": {"message": PRIVATE}}, {"error": {"code": " \t", "message": PRIVATE}},
    {"error": {"code": 42, "message": PRIVATE}}, {"error": {"code": "server_error", "message": []}},
])
def test_invalid_failure_envelope_is_not_an_observation(changes):
    with provider(json_reply({**FAILED, **changes})) as (base, requests):
        with pytest.raises(ResponsesProtocolError) as caught:
            ResponsesClient(base, timeout=3).retrieve("resp-lost", include_failed_response=True)
        assert PRIVATE not in str(caught.value)
        assert [item["method"] for item in requests] == ["GET"]


def test_lookup_errors_and_ordinary_observations_stay_distinct():
    errors = [{"error": FAILED["error"]}, {**FAILED, "status": "completed"}, {**FAILED, "status": "cancelled"}]
    ordinary = [{**FAILED, "status": status, "error": None} for status in ("queued", "completed")]
    replies = iter(errors + ordinary)
    with provider(lambda handler: json_reply(next(replies))(handler)) as (base, requests):
        client = ResponsesClient(base, timeout=3)
        for expected in errors:
            with pytest.raises(ResponsesProviderError) as caught:
                client.retrieve("resp-lost", include_failed_response=True)
            assert caught.value.response == expected and PRIVATE not in str(caught.value)
        for expected in ordinary:
            assert client.retrieve("resp-lost", include_failed_response=True) == expected
    assert [item["method"] for item in requests] == ["GET"] * (len(errors) + len(ordinary))


@pytest.mark.parametrize("fault,exception", [
    ("http", ResponsesHTTPError), ("duplicate", ResponsesProtocolError),
    ("overflow", ResponsesProtocolError), ("truncated", ResponsesTransportError),
])
def test_failed_readback_still_requires_complete_bounded_json(fault, exception):
    def respond(handler):
        body = json.dumps(FAILED).encode()
        if fault == "truncated":
            handler.send_response(200)
            handler.send_header("Content-Type", "application/json")
            handler.send_header("Content-Length", str(len(body) + 1))
            handler.end_headers()
            handler.wfile.write(body)
            handler.close_connection = True
        elif fault == "duplicate":
            reply(handler, body[:-1] + b',"status":"failed"}')
        elif fault == "overflow":
            reply(handler, body.ljust(MAX_DIRECT_BODY_BYTES + 1))
        else:
            reply(handler, body, status=503)

    with provider(respond) as (base, requests):
        with pytest.raises(exception) as caught:
            ResponsesClient(base, timeout=3).retrieve("resp-lost", include_failed_response=True)
        assert PRIVATE not in str(caught.value)
        assert [item["method"] for item in requests] == ["GET"]


INSPECT = """
from functools import partial
from plaino.providers import ProviderCapabilities, ResponsesProvider
from plaino.responses import ResponsesClient, ResponsesProtocolError
from plaino.store import TurnStore
from plaino.stream_readback import inspect_stream_attempt, prepare_stream_reconciliation

state, endpoint, draft_path = sys.argv[1:]
client = ResponsesClient(endpoint, timeout=3)
provider = ResponsesProvider(client, capabilities=ProviderCapabilities(outcome_inspection=True),
                             inspect=partial(client.retrieve, include_failed_response=True))
window = dict(limit=1, max_effects=3, max_bytes=100_000)
with TurnStore(state, read_only=True) as store:
    turn, = store.recovery_page("chat", **window)["rows"]
    model, publication, evidence = turn["effects"]
    assert model["status"] == publication["status"] == "unknown" and not store.messages("chat")
    try:
        receipt = inspect_stream_attempt(store, provider, session_id="chat", turn_id=turn["turn_id"],
                                         effect_id=model["effect_id"], **window)
    except ResponsesProtocolError as error:
        sys.exit(str(error))
    assert receipt.response_id == "resp-lost" and receipt.local_status == "unknown"
    assert receipt.effect_id == model["effect_id"] and receipt.evidence_effect_id == evidence["effect_id"]
    assert receipt.observation == json.load(sys.stdin)
    print(receipt.observation["status"] + ": " + receipt.observation["error"]["code"])
with TurnStore(state, read_only=True) as store:
    draft = prepare_stream_reconciliation(store, receipt, readback_id="lookup-1", actor="Morgan",
                                          decision="allow_new_turn", **window)
Path(draft_path).write_text(json.dumps(draft), encoding="utf-8")
"""


def scripted_provider(readback):
    partial = stream_events("Part")[:-1]
    partial[0]["response"]["id"] = "resp-lost"
    streams = iter((partial, stream_events("Fresh answer.")))

    def respond(handler):
        if handler.command == "GET":
            json_reply(readback)(handler)
        else:
            sse_reply(sse_wire(next(streams)))(handler)

    return provider(respond)


def interrupt(installed, state, rules, base):
    adopt_cli_rule(rules, "Use Python 3.13")
    chat = ["--model", "fixture-model", "--base-url", base + "/v1", "--api-key-env", "CHAT_KEY",
            "--durable-stream", "--governing-state", rules, "--project-scope", "catalogue"]

    def cli(*arguments):
        return installed("runpy.run_module('plaino.cli', run_name='__main__')", "--state", state, *arguments)

    stopped = cli(*chat, "First question")
    assert (stopped.returncode, stopped.stdout) == (1, b"Part"), stopped.stderr
    assert b"displayed text is partial" in stopped.stderr
    return cli, chat


@pytest.mark.parametrize("changes", [{"id": "foreign"}, {"error": {"code": "server_error", "message": " "}}])
def test_foreign_or_malformed_readback_cannot_draft(installed, tmp_path, changes):
    state, draft = tmp_path / "failure.sqlite", tmp_path / "draft.json"
    with scripted_provider({**FAILED, **changes}) as (base, requests):
        interrupt(installed, state, tmp_path / "rules.sqlite", base)
        before = saved_state_snapshot(state)
        result = installed(INSPECT, state, base + "/v1", draft, stdin=json.dumps(FAILED).encode())
        assert result.returncode == 1 and not result.stdout
        assert result.stderr.strip() in (b"Inspection response identity mismatch",
                                         b"Failed response requires a nonblank error code and message")
        assert not draft.exists() and saved_state_snapshot(state) == before
    assert [(item["method"], item["path"]) for item in requests] == [
        ("POST", "/v1/responses"), ("GET", "/v1/responses/resp-lost"),
    ]


def test_failed_response_detail_after_cli_interruption(installed, tmp_path):
    state, rules, path = tmp_path / "failure.sqlite", tmp_path / "rules.sqlite", tmp_path / "draft.json"
    with scripted_provider(FAILED) as (base, requests):
        cli, chat = interrupt(installed, state, rules, base)
        before = saved_state_snapshot(state)
        assert not before[1]["messages"]
        with closing(sqlite3.connect(state)) as database:
            turn_id, = database.execute("SELECT turn_id FROM turns").fetchone()
            unknown = [row[0] for row in database.execute(
                "SELECT effect_id FROM effects WHERE result_json IS NULL ORDER BY rowid")]
            assert len(unknown) == 2
        inspected = installed(INSPECT, state, base + "/v1", path, stdin=json.dumps(FAILED).encode())
        assert inspected.returncode == 0 and not inspected.stderr, inspected.stderr
        assert inspected.stdout.splitlines() == [b"failed: server_error"]
        print(inspected.stdout.decode().strip())
        draft = json.loads(path.read_bytes())
        assert draft == {
            "session_id": "chat", "turn_id": turn_id, "effect_ids": unknown,
            "provider": {"response_id": "resp-lost", "status": "failed", "readback_id": "lookup-1"},
            "publication": {"status": "not_published"},
            "authority": {"actor": "Morgan", "decision": "allow_new_turn"},
        }
        assert saved_state_snapshot(state) == before
        adopt_cli_rule(rules, "Use Python 3.14")
        blocked = cli(*chat, "Do not send")
        assert (blocked.returncode, blocked.stdout) == (1, b"") and b"no work sent" in blocked.stderr
        assert saved_state_snapshot(state) == before and len(requests) == 2
        applied = cli("--reconcile-turn", turn_id, "--reconciliation", path)
        assert applied.returncode == 0 and not applied.stderr, applied.stderr
        turn, = json.loads(applied.stdout)["turns"]
        assert (turn["turn_id"], turn["status"]) == (turn_id, "reconciled")
        assert not saved_state_snapshot(state)[1]["messages"] and len(requests) == 2
        fresh = cli(*chat, "New question")
        assert fresh.returncode == 0 and not fresh.stderr, fresh.stderr
        assert fresh.stdout.splitlines() == [b"Fresh answer."]
        print(fresh.stdout.decode().strip())
    assert [(item["method"], item["path"]) for item in requests] == [
        ("POST", "/v1/responses"), ("GET", "/v1/responses/resp-lost"), ("POST", "/v1/responses"),
    ]
    assert not requests[1]["body"]
    for item, prompt, rule in [(requests[0], "First question", "Use Python 3.13"),
                               (requests[2], "New question", "Use Python 3.14")]:
        assert json.loads(item["body"]) == {
            "model": "fixture-model", "stream": True, "instructions": rule,
            "input": [{"role": "user", "content": [{"type": "input_text", "text": prompt}]}],
        }
    with closing(sqlite3.connect(state)) as database:
        assert database.execute("SELECT turn_id FROM turns WHERE response_json IS NULL").fetchall() == [(turn_id,)]
        assert database.execute("SELECT count(*) FROM turns WHERE response_json IS NOT NULL").fetchone() == (1,)
        content, = database.execute("SELECT content FROM messages").fetchall()
        assert json.loads(content[0])["messages"] == [
            {"role": "user", "content": "New question"}, {"role": "assistant", "content": "Fresh answer."},
        ]
        marker, = database.execute("SELECT turn_id, result_json FROM effects "
                                   "WHERE json_extract(tool_call_json, '$.type')='stream_reconciliation'").fetchall()
        assert marker[0] == turn_id and json.loads(marker[1])["evidence"] == draft
        evidence, = database.execute("SELECT tool_call_json FROM effects WHERE turn_id=? "
                                     "AND json_extract(tool_call_json, '$.type')='stream_evidence'", (turn_id,)).fetchall()
        created, delta = json.loads(evidence[0])["arguments"]["observation"]["raw_evidence"]
        assert created["response"]["id"] == "resp-lost" and delta["delta"] == "Part"
        assert PRIVATE not in "\n".join(database.iterdump())
