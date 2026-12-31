"""Direct receipts, local lifecycle events and installed governed CLI reentry."""

from contextlib import closing
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from threading import Thread
from traceback import format_exception

import pytest

from plaino.context import Record, Source
from plaino.evidence_store import EvidenceStore
from plaino.providers import ProviderCapabilities, ResponsesProvider, SnapshotLimits, UnsupportedCapability
from plaino.responses import ResponsesClient, ResponsesProtocolError, ResponsesProviderError
from plaino.snapshot_events import SnapshotEvents
from plaino.streaming_turn import StreamingTurn
from test_cli import KEY, adopt_cli_rule, completed, installed_cli, saved_state_snapshot, sse_wire, stream_events


REQUEST = {"model": "example", "input": "Which version?", "stream": True}
MARKER = {"operation": "responses.create", "stream": False}


class DirectOnly:
    def __init__(self, reply):
        self.reply = reply
        self.requests = []

    def create(self, payload):
        self.requests.append(payload)
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def test_one_lazy_detached_receipt_preserves_parts_and_usage():
    reply = completed("First. previous_response_id: other-session")
    reply["previous_response_id"] = None
    reply["metadata"] = {"previous_response_id": "other-session"}
    reply["output"][0]["content"].append({"type": "refusal", "refusal": "Not the rest."})
    reply["usage"] = {"input_tokens": 9, "output_tokens": 6}
    expected = deepcopy(reply)
    client = DirectOnly(reply)
    provider = ResponsesProvider(client, capabilities=ProviderCapabilities({"user"}, instructions=True))
    adapter = SnapshotEvents(provider)
    adapter.stream(REQUEST).close()
    request = {**REQUEST, "instructions": "Current", "input": [
        {"role": "user", "content": [{"type": "input_text", "text": "Original"}]},
    ]}
    original = deepcopy(request)
    events = adapter.stream(request)
    assert request == original
    request["input"][0]["content"][0]["text"] = "Changed"
    assert client.requests == []
    event = next(events)
    reply["output"].clear()
    assert event == {"type": "response.completed", "response": expected, "plaino_transport": MARKER}
    assert list(events) == []
    events.close()
    assert client.requests == [{**original, "stream": False}]
    assert not provider.capabilities.streaming
    with pytest.raises(UnsupportedCapability, match="streaming"):
        provider.stream(REQUEST)


def test_text_history_keeps_blank_occurrences_but_requires_some_input():
    client = DirectOnly(completed())
    adapter = SnapshotEvents(ResponsesProvider(client, capabilities=ProviderCapabilities({"user", "assistant"})))
    history = [{"role": "assistant", "content": ""},
               {"role": "assistant", "content": [{"type": "input_text", "text": " \t"}]}]
    for blank in ("", "  ", history):
        with pytest.raises(UnsupportedCapability):
            adapter.stream({**REQUEST, "input": blank})
    assert client.requests == []
    payload = {**REQUEST, "input": history + [{"role": "user", "content": "Continue"}]}
    assert len(list(adapter.stream(deepcopy(payload)))) == 1
    assert client.requests == [{**payload, "stream": False}]


def test_output_parts_are_not_input_even_after_valid_text():
    client = DirectOnly(completed())
    roles = {"user", "developer", "assistant"}
    adapter = SnapshotEvents(ResponsesProvider(client, capabilities=ProviderCapabilities(roles)))
    for role in roles:
        content = [{"type": "input_text", "text": "Original"}, {"type": "output_text", "text": "No"}]
        with pytest.raises(UnsupportedCapability):
            adapter.stream({**REQUEST, "input": [{"role": role, "content": content}]})
    assert client.requests == []


def test_admission_uses_direct_capabilities_and_limits_before_sending():
    client = DirectOnly(completed("x" * 500))
    with pytest.raises(TypeError):
        SnapshotEvents(client)
    adapter = SnapshotEvents(ResponsesProvider(
        client, capabilities=ProviderCapabilities({"user"}, function_calls=True),
        snapshot_limits=SnapshotLimits(max_bytes=300),
    ))
    for change in (
        {"instructions": "Unsupported"}, {"input": [{"role": "assistant", "content": "Past"}]},
        {"tools": [{"type": "function"}]}, {"previous_response_id": "old"}, {"stream": False},
        {"input": [{"type": "function_call_output", "call_id": "call", "output": "no"}]},
        {"input": [{"role": "user", "content": [{"type": "input_image", "text": "no"}]}]},
        {"input": []}, {"input": "x" * 300}, {"model": ""}, {"background": True},
    ):
        with pytest.raises(ValueError):
            adapter.stream({**REQUEST, **change})
    assert client.requests == []
    with pytest.raises(ResponsesProtocolError):
        next(adapter.stream(REQUEST))
    assert len(client.requests) == 1


@pytest.mark.parametrize("status, outcome", [
    ("queued", "partial"), ("in_progress", "partial"), ("incomplete", "incomplete"),
    ("failed", "failed"), ("cancelled", "failed"),
])
def test_status_is_evidence_not_completion(status, outcome):
    reply = {"id": "provider-8", "status": status, "output": []}
    if status == "incomplete":
        reply["incomplete_details"] = {"reason": "max_output_tokens"}
    client = DirectOnly(ResponsesProviderError(response=reply) if status == "failed" else reply)
    adapter = SnapshotEvents(ResponsesProvider(client, capabilities=ProviderCapabilities({"user"})))
    result = StreamingTurn(adapter, REQUEST).run()
    assert result.status == outcome and result.response_id == "provider-8"
    assert result.raw_evidence == ({
        "type": "response." + status, "response": reply, "plaino_transport": MARKER,
    },)
    assert len(client.requests) == 1


@pytest.mark.parametrize("status, parent", [
    ("completed", "other-session"), ("completed", ""), ("incomplete", False),
    ("queued", 0), ("in_progress", []), ("failed", {}), ("cancelled", "other-session"),
])
def test_first_read_rejects_unsolicited_parent_without_receipt(endpoint, status, parent):
    base, requests, replies = endpoint
    replies["/json/v1/responses"] = {
        **completed("Disputed answer"), "status": status, "previous_response_id": parent,
    }
    client = ResponsesClient(f"{base}/json/v1")
    adapter = SnapshotEvents(ResponsesProvider(client, capabilities=ProviderCapabilities({"user"})))
    events = adapter.stream(REQUEST)
    assert requests == []
    with pytest.raises(ResponsesProtocolError) as caught:
        next(events)
    assert caught.value.args == ("Unexpected response parent",)
    assert caught.value.__cause__ is None
    assert caught.value.__context__ is None
    assert list(events) == []
    assert [entry[:2] for entry in requests] == [("POST", "/json/v1/responses")]
    assert requests[0][-1] == {**REQUEST, "stream": False}


def test_parent_conflict_precedes_contradictory_provider_failure():
    receipt = {
        **completed("Disputed answer"), "previous_response_id": "other-session",
        "error": {"message": "provider-detail-marker"},
    }
    failure = ResponsesProviderError(response=receipt)
    failure.add_note(receipt["error"]["message"])
    client = DirectOnly(failure)
    adapter = SnapshotEvents(ResponsesProvider(client, capabilities=ProviderCapabilities({"user"})))
    events = adapter.stream(REQUEST)
    assert client.requests == []
    with pytest.raises(ResponsesProtocolError) as caught:
        next(events)
    assert list(events) == []
    assert client.requests == [{**REQUEST, "stream": False}]
    assert caught.value.__cause__ is None and caught.value.__context__ is None
    assert caught.value.args == ("Unexpected response parent",)
    assert "provider-detail-marker" not in "".join(format_exception(caught.value))


def test_provider_exception_cannot_supply_a_success_event():
    client = DirectOnly(ResponsesProviderError(response=completed("Not a success")))
    adapter = SnapshotEvents(ResponsesProvider(client, capabilities=ProviderCapabilities({"user"})))
    with pytest.raises(ResponsesProtocolError, match="Unidentified provider failure"):
        next(adapter.stream(REQUEST))


def test_blank_and_usable_messages_are_preserved_and_checked_together():
    receipt = completed("")
    refusal = {**receipt["output"][0], "id": "denied", "content": [{"type": "refusal", "refusal": "No."}]}
    receipt["output"].append(refusal)
    receipt["incomplete_details"] = None
    client = DirectOnly(receipt)
    adapter = SnapshotEvents(ResponsesProvider(client, capabilities=ProviderCapabilities({"user"})))
    assert list(adapter.stream(REQUEST)) == [
        {"type": "response.completed", "response": receipt, "plaino_transport": MARKER},
    ]
    receipt["output"].append({**refusal, "id": "late", "status": "in_progress"})
    with pytest.raises(ResponsesProtocolError):
        next(adapter.stream(REQUEST))


def test_malformed_receipts_do_not_emit_success():
    message = completed()["output"][0]
    for change in (
        {"id": " "}, {"status": "done"}, {"error": {"message": "failed"}}, {"output": []},
        {"incomplete_details": {}},
        {"output": [message, {"type": "function_call", "id": "call"}]},
        {"output": [{**message, "role": "user"}]}, {"output": [{**message, "status": "in_progress"}]},
        {"output": [{**message, "id": None}]}, {"output": [{**message, "content": []}]},
        {"output": [{**message, "content": [{"type": "output_text", "text": " "}]}]},
        {"output": [{**message, "content": [{"type": "refusal", "refusal": 3}]}]},
    ):
        client = DirectOnly({**completed(), **change})
        adapter = SnapshotEvents(ResponsesProvider(client, capabilities=ProviderCapabilities({"user"})))
        with pytest.raises(ResponsesProtocolError):
            next(adapter.stream(REQUEST))
        assert len(client.requests) == 1


def test_installed_completed_receipt_checks_all_structural_parts(installed_cli):
    destination, target = installed_cli
    receipt = completed("Answer. Literal response_id: other-reply; status: incomplete")
    receipt["response_id"] = receipt["id"]
    message = receipt["output"][0]
    message["response_id"] = receipt["id"]
    message["content"].extend([
        {"type": "output_text", "text": ""}, {"type": "refusal", "refusal": "No more."},
    ])
    receipt["output"].append({
        "id": "reasoning-1", "type": "reasoning",
        "summary": [{"type": "summary_text", "text": ""}],
        "content": [{"type": "reasoning_text", "text": "Private marker"}],
    })
    paths = [(), ("output", 0), ("output", 0, "content", 0), ("output", 0, "content", 1),
             ("output", 0, "content", 2), ("output", 1), ("output", 1, "summary", 0),
             ("output", 1, "content", 0)]
    for path in paths:
        node = receipt
        for field in path:
            node = node[field]
        node["metadata"] = {"response_id": "other-reply", "status": "incomplete",
                            "content": [{"response_id": "other-reply", "status": "incomplete"}]}
    invalid = []
    for path in paths:
        changes = [("response_id", "other-reply"), ("response_id", None)]
        if path:
            changes.extend([("status", "incomplete"), ("status", None)])
        for field, value in changes:
            candidate = deepcopy(receipt)
            node = candidate
            for segment in path:
                node = node[segment]
            node[field] = value
            invalid.append(candidate)
    matching = deepcopy(receipt)
    for path in paths:
        node = matching
        for field in path:
            node = node[field]
        node.update(response_id=matching["id"], status="completed")
    script = '''
from copy import deepcopy
import json
import sys
from traceback import format_exception
from plaino.providers import ResponsesProvider, ProviderCapabilities
from plaino.responses import ResponsesProtocolError
from plaino.snapshot_events import SnapshotEvents

class DirectOnly:
    def __init__(self, reply):
        self.reply, self.requests = reply, []
    def create(self, payload):
        self.requests.append(payload)
        return self.reply

request = {"model": "example", "input": "Which version?", "stream": True}
receipts = json.load(sys.stdin)
for receipt in receipts["valid"]:
    expected = deepcopy(receipt)
    client = DirectOnly(receipt)
    adapter = SnapshotEvents(ResponsesProvider(client, capabilities=ProviderCapabilities({"user"})))
    events = adapter.stream(request)
    assert client.requests == []
    event = next(events)
    receipt["output"].clear()
    assert event == {"type": "response.completed", "response": expected,
                     "plaino_transport": {"operation": "responses.create", "stream": False}}
    assert list(events) == []
    assert client.requests == [{**request, "stream": False}]
for receipt in receipts["invalid"]:
    client = DirectOnly(receipt)
    adapter = SnapshotEvents(ResponsesProvider(client, capabilities=ProviderCapabilities({"user"})))
    events = adapter.stream(request)
    assert client.requests == []
    try:
        next(events)
    except ResponsesProtocolError as failure:
        assert failure.__cause__ is None and failure.__context__ is None
        assert not vars(failure)
        assert all(marker not in "".join(format_exception(failure)) for marker in
                   ("other-reply", "incomplete", "Answer.", "Private marker", receipt["id"]))
    else:
        raise AssertionError("Conflicting receipt emitted an event")
    assert list(events) == []
    assert client.requests == [{**request, "stream": False}]
print(f"Installed receipts: {len(receipts['valid'])} accepted; {len(receipts['invalid'])} rejected")
'''
    result = subprocess.run(
        [sys.executable, "-B", "-S", "-W", "error", "-c", script], cwd=destination,
        env={**os.environ, "PYTHONPATH": str(target)}, capture_output=True, text=True,
        input=json.dumps({"valid": [receipt, matching], "invalid": invalid}), timeout=30,
    )
    print(result.stdout, end="")
    assert (result.returncode, result.stderr) == (0, ""), result.stdout + result.stderr


@pytest.fixture
def endpoint():
    requests, replies = [], {}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append((self.command, self.path))
            self.send_error(405)

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.command, self.path, self.headers["Content-Type"], self.headers["Accept"], payload))
            reply = replies.get(self.path)
            if reply is None:
                self.close_connection = True
                return
            sse = isinstance(reply, bytes)
            body = reply if sse else json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream" if sse else "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, args=(0.02,))
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", requests, replies
        finally:
            server.shutdown()
            thread.join(timeout=5)
            assert not thread.is_alive()


@pytest.fixture
def chat(installed_cli, tmp_path, endpoint):
    _, target = installed_cli
    root = Path(__file__).resolve().parents[1]
    assert not tmp_path.resolve().is_relative_to(root)
    state = tmp_path / ".state"
    state.mkdir()
    guide = (root / "docs/snapshot-events.md").read_text(encoding="utf-8")
    host = guide.split("```python\n", 1)[1].split("```", 1)[0]
    (tmp_path / "json_chat.py").write_text(host, encoding="utf-8")

    def run(route, prompt, *extra, database="json-chat.sqlite", snapshot=True, governed=True):
        program = ["json_chat.py"] if snapshot else ["-m", "plaino.cli"]
        options = ["--durable-stream", "--state", state / database, "--session-id", "release",
                   "--governing-state", state / "rules.sqlite", "--project-scope", "catalogue"]
        return subprocess.run(
            [sys.executable, "-B", "-S", "-W", "error", *program, "--model", "example",
             "--base-url", f"{endpoint[0]}/{route}/v1", *(options if governed else []), *extra, prompt],
            cwd=tmp_path, capture_output=True, text=True, encoding="utf-8", timeout=30,
            env={**os.environ, "PYTHONPATH": str(target), "OPENAI_API_KEY": KEY},
        )

    return state, run


def test_installed_governed_cli_switches_to_json(chat, endpoint):
    state, run = chat
    _, requests, replies = endpoint
    replies["/sse/v1/responses"] = sse_wire(stream_events("First answer."))
    receipt = completed("JSON answer: 3.14", response_id="json-2")
    receipt["usage"] = {"input_tokens": 14, "output_tokens": 5}
    replies["/json/v1/responses"] = receipt
    adopt_cli_rule(state / "rules.sqlite", "Use Python 3.13")
    first = run("sse", "First?", snapshot=False)
    assert (first.returncode, first.stdout, first.stderr) == (0, "First answer.\n", "")
    adopt_cli_rule(state / "rules.sqlite", "Use Python 3.14")
    second = run("json", "Which version now?")
    print(second.stdout, end="")
    assert (second.returncode, second.stdout, second.stderr) == (0, "JSON answer: 3.14\n", "")
    history = [("user", "First?"), ("assistant", "First answer."), ("user", "Which version now?")]
    inputs = [{"role": role, "content": [{"type": "input_text", "text": text}]} for role, text in history]
    assert requests == [
        ("POST", "/sse/v1/responses", "application/json", "text/event-stream", {
            "model": "example", "stream": True, "instructions": "Use Python 3.13", "input": inputs[:1],
        }),
        ("POST", "/json/v1/responses", "application/json", "application/json", {
            "model": "example", "stream": False, "instructions": "Use Python 3.14", "input": inputs,
        }),
    ]
    with closing(sqlite3.connect(state / "json-chat.sqlite")) as database:
        assert database.execute("SELECT session_id, project_scope FROM plaino_cli_bindings").fetchall() == [
            ("release", "catalogue"),
        ]
        first_turn, second_turn = [json.loads(row[0]) for row in database.execute(
            "SELECT response_json FROM turns WHERE session_id='release' ORDER BY rowid"
        )]
        assert [(role, json.loads(content)) for role, content in database.execute(
            "SELECT role, content FROM messages WHERE session_id='release' ORDER BY message_id"
        )] == [("assistant", first_turn), ("assistant", second_turn)]
        assert first_turn["messages"] == [{"role": role, "content": text} for role, text in history[:2]]
        assert second_turn["messages"] == [
            {"role": "user", "content": "Which version now?"},
            {"role": "assistant", "content": "JSON answer: 3.14"},
        ]
        assert first_turn["stream"]["raw_evidence"] == stream_events("First answer.")
        assert second_turn["stream"]["raw_evidence"] == [
            {"type": "response.completed", "response": receipt, "plaino_transport": MARKER},
        ]
        assert database.execute("SELECT count(*) FROM effects WHERE result_json IS NULL").fetchone() == (0,)


def switch_with_original(chat, endpoint, parent=None, *, receipt=None):
    state, run = chat
    _, requests, replies = endpoint
    replies["/sse/v1/responses"] = sse_wire(stream_events("First answer."))
    replies["/json/v1/responses"] = receipt if receipt is not None else {
        **completed("JSON answer: 3.14", response_id="json-2"), "previous_response_id": parent,
    }
    adopt_cli_rule(state / "rules.sqlite", "Use Python 3.13")
    first = run("sse", "First?", snapshot=False)
    assert (first.returncode, first.stdout, first.stderr) == (0, "First answer.\n", "")
    adopt_cli_rule(state / "rules.sqlite", "Use Python 3.14")
    archive = state / "originals.sqlite"
    source = {"scope": "old-chat", "key": "python", "revision": "rev-1", "role": "user"}
    EvidenceStore(archive, allowed_scopes=["old-chat"]).archive([
        Record(Source(**source), "Prior: Use Python 3.13!"),
    ])
    span = {"start": 7, "end": 22}
    second = run("json", "Which version now?", "--evidence-archive", archive,
                 "--evidence-scope", "old-chat", "--archive-evidence", json.dumps({**source, **span}))
    assert [entry[:2] for entry in requests] == [("POST", "/sse/v1/responses"), ("POST", "/json/v1/responses")]
    assert requests[0][-1]["instructions"] == "Use Python 3.13"
    envelope = {"kind": "evidence", "source": source, **span, "text": "Use Python 3.13"}
    dialogue = [("user", json.dumps(envelope, separators=(",", ":"))), ("user", "First?"),
                ("assistant", "First answer."), ("user", "Which version now?")]
    expected = {"model": "example", "instructions": "Use Python 3.14", "input": [
        {"role": role, "content": [{"type": "input_text", "text": text}]} for role, text in dialogue
    ]}
    assert requests[1][-1] == {**expected, "stream": False}
    with closing(sqlite3.connect(state / "json-chat.sqlite")) as database:
        assert database.execute(
            "SELECT session_id, governing_path, project_scope FROM plaino_cli_bindings"
        ).fetchall() == [("release", str((state / "rules.sqlite").resolve()), "catalogue")]
        proposal = json.loads(database.execute(
            "SELECT request_json FROM turns WHERE session_id='release' ORDER BY rowid DESC LIMIT 1"
        ).fetchone()[0])
    assert proposal["request"] == {**expected, "stream": True}
    context = proposal["context"]
    assert context["request"] == expected
    assert context["binding"] == {"project_scope": "catalogue", "session_scope": "release", "authority_revision": 2}
    assert context["origins"] == ["governing", "selected", "recent", "recent", "current_input"]
    assert context["provenance"][1] == {
        "item_index": 1, "kind": "evidence", "source": source, **span,
        "request_path": ["input", 0, "content", 0, "text"], "request_start": 0, "request_end": len(dialogue[0][1]),
    }
    return second


def test_installed_unsolicited_parent_stays_out_of_governed_chat(chat, endpoint, installed_cli):
    state, run = chat
    result = switch_with_original(chat, endpoint, "other-session")
    assert result.returncode == 1 and not result.stdout and "No automatic retry" in result.stderr
    path = state / "json-chat.sqlite"
    before = saved_state_snapshot(path)
    with closing(sqlite3.connect(path)) as database:
        published, pending = database.execute(
            "SELECT turn_id, response_json FROM turns WHERE session_id='release' ORDER BY rowid"
        ).fetchall()
        assert pending[1] is None
        assert json.loads(published[1])["messages"] == [
            {"role": "user", "content": "First?"}, {"role": "assistant", "content": "First answer."},
        ]
        assert database.execute("SELECT content FROM messages").fetchall() == [(published[1],)]
        unknown = database.execute(
            "SELECT effect_id, json_extract(tool_call_json, '$.type') FROM effects "
            "WHERE turn_id=? AND result_json IS NULL ORDER BY rowid", (pending[0],)
        ).fetchall()
        assert [kind for _, kind in unknown] == ["model_request", "stream_publication"]
        evidence, = database.execute(
            "SELECT tool_call_json FROM effects WHERE turn_id=? "
            "AND json_extract(tool_call_json, '$.type')='stream_evidence'", (pending[0],)
        ).fetchall()
        observation = json.loads(evidence[0])["arguments"]["observation"]
        assert observation["response_id"] is None and observation["raw_evidence"] == []
    inspection = subprocess.run(
        [sys.executable, "-B", "-S", "-W", "error", "-m", "plaino.cli", "--state-status",
         "--durable-stream", "--state", path, "--session-id", "release"],
        cwd=state.parent, env={**os.environ, "PYTHONPATH": str(installed_cli[1])},
        capture_output=True, text=True, encoding="utf-8", timeout=30,
    )
    assert inspection.returncode == 0 and not inspection.stderr
    original, attempted = json.loads(inspection.stdout)["turns"]
    assert original["status"] == "published" and original["turn_id"] == published[0]
    assert attempted["status"] == "needs_reconciliation" and attempted["turn_id"] == pending[0]
    assert [item["effect_id"] for item in attempted["effects"] if item["status"] == "unknown"] == [
        effect_id for effect_id, _ in unknown
    ]
    assert all("response_id" not in item for item in attempted["effects"])
    blocked = run("fresh", "Continue?")
    print(blocked.stderr, file=sys.stderr, end="")
    assert blocked.returncode == 1 and not blocked.stdout
    assert "retained outcomes require inspection; no work sent" in blocked.stderr
    assert pending[0] in blocked.stderr
    for disputed in ("other-session", "json-2", "JSON answer: 3.14"):
        assert disputed not in result.stderr + inspection.stdout + blocked.stderr + repr(before)
    assert saved_state_snapshot(path) == before
    assert len(endpoint[1]) == 2


@pytest.mark.parametrize("conflict", ["foreign-part", "unfinished-part"])
def test_installed_rejects_conflicting_json_output_on_reentry(chat, endpoint, installed_cli, conflict):
    state, run = chat
    receipt = completed("JSON answer: 3.14", response_id="json-2")
    if conflict == "foreign-part":
        receipt["output"][0]["content"][0]["response_id"] = "other-reply"
    else:
        receipt["output"][0]["content"][0]["status"] = "incomplete"
    result = switch_with_original(chat, endpoint, receipt=receipt)
    print(result.stderr, file=sys.stderr, end="")
    assert result.returncode == 1 and not result.stdout and "No automatic retry" in result.stderr
    path = state / "json-chat.sqlite"
    before = saved_state_snapshot(path)
    with closing(sqlite3.connect(path)) as database:
        published, pending = database.execute(
            "SELECT turn_id, response_json FROM turns WHERE session_id='release' ORDER BY rowid"
        ).fetchall()
        assert pending[1] is None
        assert json.loads(published[1])["messages"] == [
            {"role": "user", "content": "First?"}, {"role": "assistant", "content": "First answer."},
        ]
        assert database.execute("SELECT content FROM messages").fetchall() == [(published[1],)]
        unknown = database.execute(
            "SELECT effect_id, json_extract(tool_call_json, '$.type') FROM effects "
            "WHERE turn_id=? AND result_json IS NULL ORDER BY rowid", (pending[0],)
        ).fetchall()
        assert [kind for _, kind in unknown] == ["model_request", "stream_publication"]
        evidence, = database.execute(
            "SELECT tool_call_json FROM effects WHERE turn_id=? "
            "AND json_extract(tool_call_json, '$.type')='stream_evidence'", (pending[0],)
        ).fetchall()
        observation = json.loads(evidence[0])["arguments"]["observation"]
        assert observation["response_id"] is None and observation["raw_evidence"] == []
    inspection = subprocess.run(
        [sys.executable, "-B", "-S", "-W", "error", "-m", "plaino.cli", "--state-status",
         "--durable-stream", "--state", path, "--session-id", "release"],
        cwd=state.parent, env={**os.environ, "PYTHONPATH": str(installed_cli[1])},
        capture_output=True, text=True, encoding="utf-8", timeout=30,
    )
    assert inspection.returncode == 0 and not inspection.stderr
    original, attempted = json.loads(inspection.stdout)["turns"]
    assert original["status"] == "published" and original["turn_id"] == published[0]
    assert attempted["status"] == "needs_reconciliation" and attempted["turn_id"] == pending[0]
    assert [item["effect_id"] for item in attempted["effects"] if item["status"] == "unknown"] == [
        effect_id for effect_id, _ in unknown
    ]
    assert all("response_id" not in item for item in attempted["effects"])
    blocked = run("again", "Continue?")
    print(blocked.stderr, file=sys.stderr, end="")
    assert blocked.returncode == 1 and not blocked.stdout
    assert "retained outcomes require inspection; no work sent" in blocked.stderr
    assert pending[0] in blocked.stderr
    for disputed in ("other-session", "other-reply", "json-2", "JSON answer: 3.14"):
        assert disputed not in result.stderr + inspection.stdout + blocked.stderr + repr(before)
    assert saved_state_snapshot(path) == before
    assert [entry[:2] for entry in endpoint[1]] == [
        ("POST", "/sse/v1/responses"), ("POST", "/json/v1/responses"),
    ]


def test_installed_matching_json_parts_continue_governed_chat(chat, endpoint):
    state, run = chat
    _, requests, replies = endpoint
    receipt = completed("Current Python 3.14.", response_id="json-2")
    receipt["response_id"] = receipt["id"]
    receipt["output"][0]["response_id"] = receipt["id"]
    receipt["output"][0]["content"][0].update(response_id=receipt["id"], status="completed")
    receipt["metadata"] = {"response_id": "other-reply", "status": "incomplete"}
    result = switch_with_original(chat, endpoint, receipt=receipt)
    print(result.stdout, end="")
    assert (result.returncode, result.stdout, result.stderr) == (0, "Current Python 3.14.\n", "")
    path = state / "json-chat.sqlite"
    with closing(sqlite3.connect(path)) as database:
        first, second = [json.loads(row[0]) for row in database.execute(
            "SELECT response_json FROM turns WHERE session_id='release' ORDER BY rowid"
        )]
        assert first["messages"] == [
            {"role": "user", "content": "First?"}, {"role": "assistant", "content": "First answer."},
        ]
        assert second["responses"] == [receipt]
        assert second["stream"]["raw_evidence"] == [
            {"type": "response.completed", "response": receipt, "plaino_transport": MARKER},
        ]
    replies["/again/v1/responses"] = completed("Still current.", response_id="json-3")
    third = run("again", "Continue?")
    assert (third.returncode, third.stdout, third.stderr) == (0, "Still current.\n", "")
    assert [entry[:2] for entry in requests] == [
        ("POST", "/sse/v1/responses"), ("POST", "/json/v1/responses"), ("POST", "/again/v1/responses"),
    ]
    assert requests[2][-1] == {
        **requests[1][-1], "input": requests[1][-1]["input"][1:] + [
            {"role": "assistant", "content": [{"type": "input_text", "text": "Current Python 3.14."}]},
            {"role": "user", "content": [{"type": "input_text", "text": "Continue?"}]},
        ],
    }
    with closing(sqlite3.connect(path)) as database:
        publications = database.execute(
            "SELECT response_json FROM turns WHERE session_id='release' ORDER BY rowid"
        ).fetchall()
        assert len(publications) == 3 and all(row[0] is not None for row in publications)
        assert database.execute("SELECT content FROM messages ORDER BY message_id").fetchall() == publications
        assert [json.loads(row[0])["responses"][0]["id"] for row in publications] == [
            "resp_fixture", "json-2", "json-3",
        ]
        assert database.execute("SELECT count(*) FROM effects WHERE result_json IS NULL").fetchone() == (0,)


def test_installed_null_parent_completes_governed_chat(chat, endpoint):
    result = switch_with_original(chat, endpoint, None)
    print(result.stdout, end="")
    assert (result.returncode, result.stdout, result.stderr) == (0, "JSON answer: 3.14\n", "")
    with closing(sqlite3.connect(chat[0] / "json-chat.sqlite")) as database:
        turns = database.execute(
            "SELECT response_json FROM turns WHERE session_id='release' ORDER BY rowid"
        ).fetchall()
        assert database.execute("SELECT content FROM messages ORDER BY message_id").fetchall() == turns
        assert [json.loads(row[0])["messages"] for row in turns] == [
            [{"role": "user", "content": "First?"}, {"role": "assistant", "content": "First answer."}],
            [{"role": "user", "content": "Which version now?"}, {"role": "assistant", "content": "JSON answer: 3.14"}],
        ]
        assert database.execute("SELECT count(*) FROM effects WHERE result_json IS NULL").fetchone() == (0,)


def test_installed_switch_preserves_empty_messages_in_both_exchanges(chat, endpoint):
    state, run = chat
    _, requests, replies = endpoint
    first = completed("A metre.")
    second = completed("100 cm.", response_id="json-many")
    for receipt in (first, second):
        receipt["output"].insert(0, {**completed("")["output"][0], "id": "empty-" + receipt["id"]})
    replies["/sse/v1/responses"] = sse_wire([{"type": "response.completed", "response": first}])
    replies["/json/v1/responses"] = second
    adopt_cli_rule(state / "rules.sqlite", "Use metric units.")
    initial = run("sse", "What unit?", snapshot=False)
    assert (initial.returncode, initial.stdout, initial.stderr) == (0, "A metre.\n", "")
    continued = run("json", "How many cm?")
    assert (continued.returncode, continued.stdout, continued.stderr) == (0, "100 cm.\n", "")
    assert [entry[:2] for entry in requests] == [("POST", "/sse/v1/responses"), ("POST", "/json/v1/responses")]
    assert requests[1][-1]["input"] == [
        {"role": role, "content": [{"type": "input_text", "text": text}]}
        for role, text in [("user", "What unit?"), ("assistant", ""), ("assistant", "A metre."),
                           ("user", "How many cm?")]
    ]
    with closing(sqlite3.connect(state / "json-chat.sqlite")) as database:
        previous, current = [json.loads(row[0]) for row in database.execute(
            "SELECT response_json FROM turns WHERE session_id='release' ORDER BY rowid"
        )]
        assert previous["responses"] == [first] and current["responses"] == [second]
        assert current["messages"] == [{"role": "user", "content": "How many cm?"},
                                       {"role": "assistant", "content": ""},
                                       {"role": "assistant", "content": "100 cm."}]
        assert database.execute("SELECT count(*) FROM effects WHERE result_json IS NULL").fetchone() == (0,)


def unpublished(path):
    with closing(sqlite3.connect(path)) as database:
        assert database.execute("SELECT response_json FROM turns").fetchall() == [(None,)]
        assert database.execute("SELECT count(*) FROM messages").fetchone() == (0,)
        assert database.execute(
            "SELECT json_extract(tool_call_json, '$.type') FROM effects WHERE result_json IS NULL ORDER BY rowid"
        ).fetchall() == [("model_request",), ("stream_publication",)]
        diagnostic, = database.execute(
            "SELECT tool_call_json FROM effects WHERE json_extract(tool_call_json, '$.type')='stream_evidence'"
        ).fetchall()
        return json.loads(diagnostic[0])["arguments"]["observation"]


def test_installed_queued_json_stays_unpublished(chat, endpoint):
    state, run = chat
    _, requests, replies = endpoint
    receipt = {"id": "pending-7", "status": "queued", "output": []}
    replies["/queue/v1/responses"] = receipt
    adopt_cli_rule(state / "rules.sqlite", "Use Python 3.14")
    first = run("queue", "Start?", database="json-queue.sqlite")
    assert first.returncode == 1 and not first.stdout and "No automatic retry" in first.stderr
    diagnostic = unpublished(state / "json-queue.sqlite")
    assert diagnostic["status"] == "partial" and diagnostic["terminal_status"] is None
    assert diagnostic["response_id"] == "pending-7"
    assert diagnostic["raw_evidence"] == [
        {"type": "response.queued", "response": receipt, "plaino_transport": MARKER},
    ]
    blocked = run("queue", "Continue?", database="json-queue.sqlite")
    print(blocked.stderr, file=sys.stderr, end="")
    assert blocked.returncode == 1 and not blocked.stdout
    assert "retained outcomes require inspection; no work sent" in blocked.stderr
    assert unpublished(state / "json-queue.sqlite") == diagnostic
    assert [entry[:2] for entry in requests] == [("POST", "/queue/v1/responses")]
    assert requests[0][-1]["stream"] is False


def test_installed_plain_direct_cli_is_unchanged(chat, endpoint):
    _, run = chat
    _, requests, replies = endpoint
    replies["/direct/v1/responses"] = completed("Ordinary answer.")
    result = run("direct", "Hello", snapshot=False, governed=False)
    assert (result.returncode, result.stdout, result.stderr) == (0, "Ordinary answer.\n", "")
    assert len(requests) == 1 and requests[0][-1]["stream"] is False


def test_installed_failed_json_retains_redacted_receipt(chat, endpoint):
    state, run = chat
    _, requests, replies = endpoint
    replies["/failed/v1/responses"] = {
        "id": "failed-9", "status": "failed", "error": {"message": "Echo " + KEY},
    }
    adopt_cli_rule(state / "rules.sqlite", "Use Python 3.14")
    result = run("failed", "First?")
    assert result.returncode == 1 and not result.stdout and KEY not in result.stderr
    diagnostic = unpublished(state / "json-chat.sqlite")
    assert diagnostic["status"] == "failed" and KEY not in json.dumps(diagnostic)
    assert diagnostic["raw_evidence"] == [{
        "type": "response.failed", "plaino_transport": MARKER,
        "response": {"id": "failed-9", "status": "failed", "error": {"message": "Echo [redacted]"}},
    }]
    assert [entry[:2] for entry in requests] == [("POST", "/failed/v1/responses")]


@pytest.mark.parametrize("reply", [
    None, completed("x" * 100_001), completed(""),
    {**completed("Partial answer: "), "incomplete_details": {"reason": "max_output_tokens"}},
    {**completed("Disputed answer"), "previous_response_id": "other-session"},
], ids=["disconnect", "oversize", "empty", "conflicting-completion", "unsolicited-parent"])
def test_installed_invalid_or_lost_json_never_publishes(chat, endpoint, reply):
    state, run = chat
    _, requests, replies = endpoint
    replies["/broken/v1/responses"] = reply
    adopt_cli_rule(state / "rules.sqlite", "Use Python 3.14")
    result = run("broken", "First?")
    assert result.returncode == 1 and not result.stdout and "No automatic retry" in result.stderr
    assert "other-session" not in result.stderr and "Disputed answer" not in result.stderr
    diagnostic = unpublished(state / "json-chat.sqlite")
    assert diagnostic["response_id"] is None and diagnostic["raw_evidence"] == []
    if reply is None:
        assert diagnostic["error"] == "transport_failure"
    assert [entry[:2] for entry in requests] == [("POST", "/broken/v1/responses")]
