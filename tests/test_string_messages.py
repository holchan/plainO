"""Responses message dialect admission and installed CLI protocol observations."""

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

import pytest

from plaino.authority import propose
from plaino.context import Record, Source, select
from plaino.context_request import read_submitted_passage
from plaino.evidence_store import EvidenceStore
from plaino.governing_state import GoverningStore
from plaino.providers import ProviderCapabilities, ResponsesProvider, SnapshotLimits, UnsupportedCapability
from plaino.session import prepare_conversation_history
from plaino.store import TurnStore
from plaino.string_messages import StringMessageResponses


MODEL = "release-model"
OLD = "Use Python 3.13"
NEW = "Use Python 3.14"
FIRST = "Which Python?"
NEXT = "Compare the current rule with the quote."
ANSWERS = {"typed": "Python 3.13.", "strings": "Current 3.14; historical 3.13.",
           "direct": "Direct answer.", "broken": "Partial text."}
JSON_ANSWERS = {"scalarjson": ANSWERS["strings"], "fresh": "Fresh answer.", "safe": "Safe answer.",
                "oversize": "x" * 500, "small": "OK", "queued": None}
MARKER = {"operation": "responses.create", "stream": False}


def typed(role, text):
    return {"role": role, "content": [{"type": "input_text", "text": text}]}


def test_detached_inspection_and_unchanged_response_and_iterator():
    calls = []
    response = {"id": "original", "usage": {"input_tokens": 21}}
    error = OSError("interrupted")

    def events():
        try:
            yield response
            raise error
        finally:
            calls.append("closed")

    class Client:
        def create(self, request):
            calls.append(request)
            return response

        def stream(self, request):
            calls.append(request)
            self.iterator = events()
            return self.iterator

    client = Client()
    caps = ProviderCapabilities(message_roles={"user", "assistant"}, instructions=True, streaming=True)
    adapter = StringMessageResponses(ResponsesProvider(client, capabilities=caps))
    text = ' \n"e\u0301\U0001f680"\r\n'
    request = {"model": MODEL, "instructions": NEW, "input": [
        {"type": "message", **typed("user", "")}, typed("assistant", text),
        {"role": "user", "content": "literal"}]}
    snapshot = deepcopy(request)
    canonical = adapter.validate_request(request)
    assert canonical == snapshot
    canonical["input"][0]["content"][0]["text"] = "edited"
    expected = {"model": MODEL, "instructions": NEW, "input": [
        {"type": "message", "role": "user", "content": ""},
        {"role": "assistant", "content": text}, {"role": "user", "content": "literal"}]}
    native = adapter.native_request(request)
    assert native == expected
    native["input"].clear()
    assert adapter.native_request({"model": MODEL, "input": ""}) == {"model": MODEL, "input": ""}
    assert calls == []
    assert adapter.create(request) is response
    stream = adapter.stream({**request, "stream": True})
    assert stream is client.iterator and next(stream) is response
    stream.close()
    assert calls == [expected, {**expected, "stream": True}, "closed"]
    with pytest.raises(OSError) as caught:
        list(adapter.stream(request))
    assert caught.value is error and calls[3:] == [expected, "closed"]
    assert request == snapshot


def test_reject_before_transport_even_with_broader_provider_or_smaller_projection():
    class Unused:
        def create(self, request):
            pytest.fail("unexpected transport")

        stream = create

    with pytest.raises(TypeError):
        StringMessageResponses(Unused())
    caps = ProviderCapabilities(message_roles={"user", "assistant", "developer", "system"},
                                function_calls=True, streaming=True)
    adapter = StringMessageResponses(ResponsesProvider(Unused(), capabilities=caps))
    with pytest.raises(UnsupportedCapability):
        adapter.require(ProviderCapabilities(function_calls=True))
    part = {"type": "input_text", "text": "literal"}
    bad_content = [[], [part, part], [{"type": "input_image", "image_url": "local"}],
                   [{**part, "annotation": 1}], [{**part, "text": None}], None]
    invalid_requests = [{"input": [{"role": "user", "content": value}]} for value in bad_content]
    invalid_requests.extend([
        {"input": [{**typed("assistant", "text"), "id": "unrepresentable"}]},
        {"input": [typed("developer", "rule")]}, {"input": [typed("system", "rule")]},
        {"input": [{"type": "function_call"}]}, {"input": [{"type": "function_call_output"}]},
        {"tools": [{"type": "function"}]}, {"tool_choice": "auto"}, {"instructions": NEW},
    ])
    for invalid in invalid_requests:
        request = {"model": MODEL, "input": "prompt", **invalid}
        for operation in (adapter.validate_request, adapter.native_request, adapter.create, adapter.stream):
            with pytest.raises(UnsupportedCapability):
                operation(request)

    limits = SnapshotLimits(max_depth=3)
    restricted = StringMessageResponses(ResponsesProvider(
        Unused(), capabilities=ProviderCapabilities(message_roles={"user"}), snapshot_limits=limits))
    assert restricted.snapshot_limits == limits
    with pytest.raises(ValueError, match="snapshot allowances"):
        restricted.create({"model": MODEL, "input": [typed("user", "small")]})
    with pytest.raises(UnsupportedCapability, match="message_roles"):
        restricted.create({"model": MODEL, "input": [{"role": "assistant", "content": "text"}]})
    with pytest.raises(UnsupportedCapability, match="streaming"):
        restricted.stream({"model": MODEL, "input": "prompt"})
    with pytest.raises(ValueError, match="conflicts"):
        adapter.create({"model": MODEL, "input": "prompt", "stream": True})


def encoded(value):
    return json.dumps(value, ensure_ascii=False).encode("utf-8")


@pytest.fixture
def peer():
    posts = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            posts.append((self.path, b""))
            self.send_error(405)

        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            posts.append((self.path, body))
            profile = self.path.split("/")[1]
            request = json.loads(body)
            content_type = list if profile == "typed" else str
            if (profile not in ANSWERS and profile not in JSON_ANSWERS
                    or self.path != f"/{profile}/v1/responses"
                    or profile in JSON_ANSWERS and (request.get("stream") is not False
                                                    or self.headers.get("Accept") != "application/json")
                    or not all(isinstance(item["content"], content_type) for item in request["input"])):
                self.send_error(422)
                return
            text = JSON_ANSWERS.get(profile, ANSWERS.get(profile))
            response = {"id": profile, "status": "completed", "output": [
                {"id": "answer", "type": "message", "role": "assistant", "status": "completed",
                 "content": [{"type": "output_text", "text": text}]}]}
            self.send_response(200)
            if profile == "queued":
                response = {"id": "q-json", "status": "queued", "output": []}
            if profile == "direct" or profile in JSON_ANSWERS:
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(encoded(response))
                return
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            events = [
                {"type": "response.created", "response": {"id": profile, "status": "in_progress"}},
                {"type": "response.output_text.delta", "item_id": "answer", "output_index": 0,
                 "content_index": 0, "delta": text},
            ]
            if profile != "broken":
                events.append({"type": "response.completed", "response": response})
            for event in events:
                self.wfile.write(b"data: " + encoded(event) + b"\n\n")

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
        worker.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", posts
        finally:
            server.shutdown()
            worker.join()


@pytest.fixture(scope="module")
def installed(tmp_path_factory):
    directory = tmp_path_factory.mktemp("string-wheel")
    target = directory / "installed"
    root = Path(__file__).resolve().parents[1]
    pip = [sys.executable, "-I", "-B", "-W", "error", "-m", "pip"]
    offline = ["--no-index", "--no-deps", "--no-cache-dir"]
    subprocess.run([*pip, "wheel", *offline, "--no-build-isolation", "--wheel-dir", directory, root],
                   cwd=directory, check=True, timeout=120)
    wheel, = directory.glob("plaino-*.whl")
    subprocess.run([*pip, "install", *offline, "--target", target, wheel],
                   cwd=directory, check=True, timeout=120)
    return target


HOST = """
import json, sys
from pathlib import Path
target = Path(sys.argv.pop(1))
sys.path.insert(0, str(target))
from plaino import cli, string_messages
from plaino.providers import ProviderCapabilities, ResponsesProvider, SnapshotLimits, UnsupportedCapability
from plaino.responses import ResponsesClient, ResponsesProtocolError
from plaino.session import TurnRunner
from plaino.snapshot_events import SnapshotEvents
from plaino.store import TurnStore
from plaino.tools import ToolRegistry
assert Path(string_messages.__file__).resolve().is_relative_to(target.resolve())

def strings(**options):
    caps = ProviderCapabilities(message_roles={'user', 'assistant'}, instructions=True, streaming=True)
    return string_messages.StringMessageResponses(ResponsesProvider(ResponsesClient(**options), capabilities=caps))

def components(state):
    return strings, ToolRegistry, TurnRunner, TurnStore if state else None


def snapshots(**options):
    caps = ProviderCapabilities(message_roles={'user', 'assistant'}, instructions=True)
    provider = ResponsesProvider(ResponsesClient(**options), capabilities=caps)
    return SnapshotEvents(string_messages.StringMessageResponses(provider))


def snapshot_components(state):
    return snapshots, ToolRegistry, TurnRunner, TurnStore if state else None
"""


def host(target, directory, program, *args, stdin=""):
    assert not directory.resolve().is_relative_to(Path(__file__).resolve().parents[1])
    return subprocess.run(
        [sys.executable, "-I", "-B", "-W", "error", "-X", "utf8", "-c", HOST + program, target, *args],
        cwd=directory, input=stdin, capture_output=True, encoding="utf-8", timeout=30,
        env={**os.environ, "LOOPBACK_KEY": "local-only-placeholder"},
    )


def chat(target, directory, url, session, prompt, *extra, strings=True, snapshot=False):
    selection = "snapshot_components" if snapshot else "components" if strings else "None"
    result = host(target, directory, f"raise SystemExit(cli.main(components={selection}))",
                  "--api-key-env", "LOOPBACK_KEY", "--base-url", url, "--model", MODEL,
                  "--state", "switch.sqlite", "--session-id", session, *extra, prompt)
    print(result.stdout, end="")
    return result.returncode, result.stdout, result.stderr


def adopt(directory, rule):
    store = GoverningStore(directory / "rules.sqlite")
    current = store.load("project")
    revision = str(current.revision + 1)
    original = Record(Source("project", "python", revision, "user"), rule)
    approval = Record(Source("project", "approval", revision, "user"), "Adopt")
    store.record_proposal(revision, propose(current, "python", select(original, start=0, end=len(rule))),
                          original_record=original)
    store.adopt("project", revision, expected_revision=current.revision, current_record=original,
                decision=select(approval, start=0, end=len(approval.text)))


GOVERNED = ("--durable-stream", "--governing-state", "rules.sqlite", "--project-scope", "project")
PIN = {"scope": "past", "key": "note", "revision": "r1", "role": "user", "start": 4, "end": 8}
QUOTE = ('{"kind":"evidence","source":{"scope":"past","key":"note","revision":"r1","role":"user"},'
         '"start":4,"end":8,"text":"3.13"}')
SELECTED = ("--evidence-archive", "archive.sqlite", "--evidence-scope", "past", "--archive-evidence", json.dumps(PIN))
PUBLISHED = [("user", FIRST), ("assistant", "Python 3.13.")]


@pytest.fixture
def release(installed, peer, tmp_path):
    url, posts = peer
    adopt(tmp_path, OLD)
    assert chat(installed, tmp_path, url + "/typed/v1", "release", FIRST, *GOVERNED, strings=False) == (
        0, "Python 3.13.\n", "")
    assert posts == [("/typed/v1/responses", encoded({
        "model": MODEL, "instructions": OLD, "input": [typed("user", FIRST)], "stream": True,
    }))]
    adopt(tmp_path, NEW)
    original = Record(Source("past", "note", "r1", "user"), "old 3.13 draft")
    EvidenceStore(tmp_path / "archive.sqlite", allowed_scopes=["past"]).archive([original])
    return tmp_path / "switch.sqlite"


def scalar_post(profile, dialogue):
    return f"/{profile}/v1/responses", encoded({
        "model": MODEL, "instructions": NEW,
        "input": [{"role": role, "content": text} for role, text in dialogue], "stream": False,
    })


def test_installed_governed_string_snapshot_switch(installed, peer, tmp_path, release):
    url, posts = peer
    fresh = [("user", QUOTE), ("user", "Now?")]
    resumed = [("user", QUOTE), *PUBLISHED, ("user", "Now?")]
    assert chat(installed, tmp_path, url + "/fresh/v1", "fresh", "Now?", *GOVERNED, *SELECTED,
                snapshot=True) == (0, "Fresh answer.\n", "")
    assert chat(installed, tmp_path, url + "/scalarjson/v1", "release", "Now?", *GOVERNED, *SELECTED,
                snapshot=True) == (0, "Current 3.14; historical 3.13.\n", "")
    assert posts[1:] == [scalar_post("fresh", fresh), scalar_post("scalarjson", resumed)]

    with closing(sqlite3.connect(release)) as database:
        first, second = [json.loads(row[0]) for row in database.execute(
            "SELECT content FROM messages WHERE session_id='release' ORDER BY message_id")]
        assert first["messages"] == [{"role": role, "content": text} for role, text in PUBLISHED]
        assert second["messages"] == [{"role": "user", "content": "Now?"},
                                      {"role": "assistant", "content": ANSWERS["strings"]}]
        request, response = database.execute(
            "SELECT request_json, response_json FROM turns WHERE session_id='release' ORDER BY rowid DESC LIMIT 1"
        ).fetchone()
        assert json.loads(response) == second
        proposal = json.loads(request)
        assert proposal["request"] == {"model": MODEL, "instructions": NEW, "stream": True,
                                       "input": [typed(*item) for item in resumed]}
        context = proposal["context"]
        assert context["binding"]["authority_revision"] == 2
        pin, = [entry for entry in context["provenance"] if entry["kind"] == "evidence"]
        assert {**pin["source"], "start": pin["start"], "end": pin["end"]} == PIN
        assert second["stream"]["raw_evidence"] == [{
            "type": "response.completed", "plaino_transport": MARKER,
            "response": {"id": "scalarjson", "status": "completed", "output": [{
                "id": "answer", "type": "message", "role": "assistant", "status": "completed",
                "content": [{"type": "output_text", "text": ANSWERS["strings"]}],
            }]},
        }]
    checked = host(installed, tmp_path, """
from plaino.context import Record, Source, select
from plaino.context_request import read_submitted_passage
with TurnStore('switch.sqlite', read_only=True) as store:
    first, second = store.recovery_page('release', limit=2, max_effects=8, max_bytes=100_000)['rows']
passage = read_submitted_passage(second, session_id='release', turn_id=second['turn_id'], item_index=1,
                                 max_items=5, max_envelope_bytes=256, max_selected_bytes=4)
assert passage == select(Record(Source('past', 'note', 'r1', 'user'), 'old 3.13 draft'), start=4, end=8)
""")
    assert (checked.returncode, checked.stderr) == (0, "")


def test_installed_string_snapshot_queue_survives_reopen(installed, peer, tmp_path, release):
    url, posts = peer
    code, output, error = chat(installed, tmp_path, url + "/queued/v1", "release", "Now?", *GOVERNED,
                               *SELECTED, snapshot=True)
    assert (code, output) == (1, "") and "No automatic retry" in error
    with TurnStore(release, read_only=True) as store:
        before = store.recover("release")
        published, pending = before
        assert published["status"] == "published" and len(store.messages("release")) == 1
        assert pending["status"] == "needs_reconciliation" and pending["response"] is None
    unknown = [effect for effect in pending["effects"] if effect["status"] == "unknown"]
    assert [effect["tool_call"]["type"] for effect in unknown] == ["model_request", "stream_publication"]
    evidence, = [effect for effect in pending["effects"] if effect["tool_call"]["type"] == "stream_evidence"]
    observation = evidence["tool_call"]["arguments"]["observation"]
    assert observation["response_id"] == "q-json" and observation["terminal_status"] is None
    assert observation["raw_evidence"] == [{"type": "response.queued", "plaino_transport": MARKER,
                                           "response": {"id": "q-json", "status": "queued", "output": []}}]
    inspection = host(installed, tmp_path, "raise SystemExit(cli.main())", "--state-status", "--durable-stream",
                      "--state", "switch.sqlite", "--session-id", "release")
    assert (inspection.returncode, inspection.stderr) == (0, "")
    report = json.loads(inspection.stdout)
    retained, = [turn for turn in report["turns"] if turn["status"] == "needs_reconciliation"]
    assert report["session_id"] == "release" and retained["turn_id"] == pending["turn_id"]
    assert [item["effect_id"] for item in retained["effects"] if item["status"] == "unknown"] == [
        effect["effect_id"] for effect in unknown]
    assert [(item["effect_id"], item["response_id"]) for item in retained["effects"] if "response_id" in item] == [
        (evidence["effect_id"], "q-json")]
    code, output, error = chat(installed, tmp_path, url + "/typed/v1", "release", "Again?", *GOVERNED, strings=False)
    print(error, file=sys.stderr, end="")
    assert (code, output) == (1, "") and "retained outcomes require inspection; no work sent" in error
    assert chat(installed, tmp_path, url + "/safe/v1", "safe", "Hello", *GOVERNED, snapshot=True) == (
        0, "Safe answer.\n", "")
    assert posts[1:] == [scalar_post("queued", [("user", QUOTE), *PUBLISHED, ("user", "Now?")]),
                         scalar_post("safe", [("user", "Hello")])]
    with TurnStore(release, read_only=True) as store:
        assert store.recover("release") == before and len(store.messages("release")) == 1
        assert len(store.messages("safe")) == 1
    with closing(sqlite3.connect(release)) as database:
        assert database.execute("SELECT count(*) FROM messages WHERE session_id='release'").fetchone() == (1,)
        assert database.execute(
            "SELECT count(*) FROM effects JOIN turns USING(turn_id) "
            "WHERE session_id='release' AND result_json IS NULL"
        ).fetchone() == (2,)
        assert database.execute(
            "SELECT json_extract(tool_call_json,'$.arguments.observation.response_id') "
            "FROM effects JOIN turns USING(turn_id) WHERE session_id='release' "
            "AND json_extract(tool_call_json,'$.type')='stream_evidence'"
        ).fetchall() == [("q-json",)]


def test_installed_string_snapshot_admission_and_limits(installed, peer, tmp_path):
    url, posts = peer
    payload = {"model": MODEL, "instructions": NEW, "input": [typed("user", ""), typed("user", "Now?")]}
    result = host(installed, tmp_path, """
from unittest import TestCase
check = TestCase()
operations = []
def remote(operation, identifier):
    operations.append((operation, identifier))
    return {'id': identifier}

def direct(profile):
    provider = ResponsesProvider(
        ResponsesClient(sys.argv[1] + '/' + profile + '/v1'),
        capabilities=ProviderCapabilities({'user', 'developer'}, instructions=True, function_calls=True,
                                          cancellation=True, outcome_inspection=True),
        snapshot_limits=SnapshotLimits(max_bytes=300),
        inspect=lambda identifier: remote('inspect', identifier),
        cancel=lambda identifier: remote('cancel', identifier),
    )
    return string_messages.StringMessageResponses(provider)

payload = json.load(sys.stdin)
adapter = direct('rejected')
assert isinstance(adapter, ResponsesProvider) and adapter.snapshot_limits.max_bytes == 300
assert adapter.capabilities == ProviderCapabilities({'user'}, instructions=True, cancellation=True,
                                                   outcome_inspection=True)
adapter.require(adapter.capabilities)
with check.assertRaises(UnsupportedCapability) as caught:
    adapter.require(ProviderCapabilities(streaming=True))
assert caught.exception.capability == 'streaming'
assert adapter.native_request(payload)['input'][0]['content'] == ''
events = SnapshotEvents(adapter)
closed = events.stream(payload)
closed.close()
assert list(closed) == [] and operations == []
message = payload['input'][1]
for change, capability in [
    ({'input': [{**message, 'content': message['content'] * 2}]}, 'content_type'),
    ({'input': [{**message, 'role': 'developer'}]}, 'message_roles'),
    ({'input': [{**message, 'role': 'assistant'}]}, 'message_roles'),
    ({'tools': [{'type': 'function'}]}, 'request_field'),
    ({'previous_response_id': 'old'}, 'request_field'),
]:
    with check.assertRaises(UnsupportedCapability) as caught:
        events.stream({**payload, **change})
    assert caught.exception.capability == capability
large = {'model': 'm', 'input': [{'role': 'user', 'content': [{'type': 'input_text', 'text': 'x' * 200}]}]}
with check.assertRaisesRegex(ValueError, 'snapshot allowances'):
    events.stream(large)
assert adapter.inspect_response('known') == adapter.cancel_response('known') == {'id': 'known'}
assert operations == [('inspect', 'known'), ('cancel', 'known')]
valid = SnapshotEvents(direct('small')).stream(payload)
oversize = SnapshotEvents(direct('oversize')).stream(payload)
message['content'][0]['text'] = 'changed'
assert next(valid)['type'] == 'response.completed'
assert list(valid) == []
valid.close()
with check.assertRaisesRegex(ResponsesProtocolError, 'remote operation evidence'):
    next(oversize)
assert list(oversize) == []
""", url, stdin=json.dumps(payload))
    assert (result.returncode, result.stderr) == (0, "")
    assert posts == [scalar_post(profile, [("user", ""), ("user", "Now?")]) for profile in ("small", "oversize")]


def test_governed_switch_to_string_messages(installed, peer, tmp_path):
    url, posts = peer
    adopt(tmp_path, OLD)
    assert chat(installed, tmp_path, url + "/typed/v1", "release", FIRST, *GOVERNED, strings=False) == (
        0, ANSWERS["typed"] + "\n", "")
    adopt(tmp_path, NEW)
    source = {"scope": "archive", "key": "old-rule", "revision": "1", "role": "user"}
    original = Record(Source(**source), "Prior: " + OLD + "!")
    EvidenceStore(tmp_path / "archive.sqlite", allowed_scopes=["archive"]).archive([original])
    pin = {**source, "start": 7, "end": 22}
    envelope = json.dumps({"kind": "evidence", "source": source, "start": 7, "end": 22, "text": OLD},
                          separators=(",", ":"))
    assert chat(installed, tmp_path, url + "/strings/v1", "release", NEXT, *GOVERNED,
                "--evidence-archive", "archive.sqlite", "--evidence-scope", "archive",
                "--archive-evidence", json.dumps(pin)) == (0, ANSWERS["strings"] + "\n", "")

    first = {"model": MODEL, "instructions": OLD, "input": [typed("user", FIRST)], "stream": True}
    dialogue = [("user", envelope), ("user", FIRST), ("assistant", ANSWERS["typed"]), ("user", NEXT)]
    second = {"model": MODEL, "instructions": NEW, "input": [typed(*item) for item in dialogue], "stream": True}
    native = {**second, "input": [{"role": role, "content": text} for role, text in dialogue]}
    preview = host(installed, tmp_path, """
request = json.load(sys.stdin)
client = strings(base_url=sys.argv[1])
assert client.validate_request(request, streaming=True) == request
print(json.dumps(client.native_request(request, streaming=True), ensure_ascii=False))
""", url + "/strings/v1", stdin=json.dumps(second))
    assert (preview.returncode, preview.stderr) == (0, "")
    assert preview.stdout.encode() == encoded(native) + b"\n"
    assert posts == [("/typed/v1/responses", encoded(first)), ("/strings/v1/responses", encoded(native))]

    state = tmp_path / "switch.sqlite"
    with closing(sqlite3.connect(state)) as database:
        rows = database.execute("SELECT request_json, response_json FROM turns WHERE session_id='release' "
                                "ORDER BY rowid").fetchall()
        assert len(rows) == 2
        for revision, ((request, response), expected) in enumerate(zip(rows, [first, second], strict=True), 1):
            proposal = json.loads(request)
            assert proposal["request"] == expected and response is not None
            assert proposal["context"]["binding"]["authority_revision"] == revision
            assert proposal["context"]["request"] == {key: value for key, value in expected.items() if key != "stream"}
        assert database.execute("SELECT count(*) FROM messages WHERE session_id='release'").fetchone() == (2,)
    with TurnStore(state) as store:
        assert prepare_conversation_history(store.messages("release")) == [
            {"role": role, "content": text} for role, text in dialogue[1:] + [("assistant", ANSWERS["strings"])]
        ]
        page = store.recovery_page("release", limit=2, max_effects=8, max_bytes=100_000)
    assert [row["status"] for row in page["rows"]] == ["published", "published"]
    row = page["rows"][1]
    quote = read_submitted_passage(
        row, session_id="release", turn_id=row["turn_id"], item_index=1, max_items=5,
        max_envelope_bytes=len(envelope), max_selected_bytes=len(OLD),
    )
    assert quote == select(original, start=7, end=22)


def test_direct_and_interrupted_sessions_do_not_replay(installed, peer, tmp_path):
    url, posts = peer
    rejected = host(installed, tmp_path, """
client = strings(base_url=sys.argv[1])
try:
    client.stream(json.load(sys.stdin))
except UnsupportedCapability as error:
    assert error.capability == 'content_type'
else:
    raise AssertionError('multipart request was not rejected eagerly')
""", url + "/broken/v1", stdin=json.dumps({"model": MODEL, "input": [
        {"role": "user", "content": [{"type": "input_text", "text": "part"}] * 2}]}))
    assert (rejected.returncode, rejected.stderr, posts) == (0, "", [])
    prompt = "Hello \U0001f680"
    assert chat(installed, tmp_path, url + "/direct/v1", "direct", prompt) == (0, "Direct answer.\n", "")
    adopt(tmp_path, NEW)
    status, output, error = chat(installed, tmp_path, url + "/broken/v1", "partial", FIRST, *GOVERNED)
    assert (status, output) == (1, ANSWERS["broken"])
    assert "displayed text is partial" in error
    state = tmp_path / "switch.sqlite"
    with TurnStore(state) as store:
        turn, = store.recover("partial")
        assert turn["status"] == "needs_reconciliation" and turn["response"] is None
        assert store.messages("partial") == [] and len(store.messages("direct")) == 1
        model, = [effect for effect in turn["effects"] if effect["tool_call"]["type"] == "model_request"]
        assert model["status"] == "unknown" and model["result"] is None
        evidence, = [effect["tool_call"] for effect in turn["effects"]
                     if effect["tool_call"]["type"] == "stream_evidence"]
        partial = evidence["arguments"]["observation"]
        assert partial["terminal_status"] is None
        assert partial["raw_evidence"][-1]["delta"] == ANSWERS["broken"]
    inspection = host(installed, tmp_path, "raise SystemExit(cli.main())", "--state-status",
                      "--durable-stream", "--state", "switch.sqlite", "--session-id", "partial")
    assert (inspection.returncode, inspection.stderr) == (0, "")
    report = json.loads(inspection.stdout)
    assert report["session_id"] == "partial"
    retained, = report["turns"]
    assert retained["turn_id"] == turn["turn_id"] and retained["status"] == "needs_reconciliation"
    assert [effect["effect_id"] for effect in retained["effects"] if effect["status"] == "unknown"] == [
        effect["effect_id"] for effect in turn["effects"] if effect["status"] == "unknown"
    ]
    status, output, error = chat(installed, tmp_path, url + "/typed/v1", "partial", FIRST,
                                 *GOVERNED, strings=False)
    assert (status, output) == (1, "")
    assert "retained outcomes require inspection" in error and turn["turn_id"] in error
    with TurnStore(state) as store:
        assert store.recover("partial") == [turn] and store.messages("partial") == []
    assert posts == [
        ("/direct/v1/responses", encoded({"model": MODEL, "input": [{"role": "user", "content": prompt}],
                                          "stream": False})),
        ("/broken/v1/responses", encoded({"model": MODEL, "instructions": NEW,
                                          "input": [{"role": "user", "content": FIRST}], "stream": True})),
    ]
