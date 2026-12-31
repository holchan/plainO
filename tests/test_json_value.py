from contextlib import closing
import hashlib
import json
import sqlite3
from pathlib import Path
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from plaino.file_tools import ScopedFiles
from plaino.json_value import JsonValueLimits, read_json_value, read_json_value_tool
from plaino.grant_store import GrantStore
from plaino.session import ToolObservations
from plaino.store import TurnStore
from plaino.tool_permissions import grant_permission
from plaino.world_tools import GrantSelection, WorldPreconditionError, WorldTools


LIMITS = JsonValueLimits()


def source(root, text):
    path = root / "settings.json"
    path.write_bytes(text.encode("utf-8"))
    revision = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    return ScopedFiles(root, max_source_bytes=LIMITS.max_source_bytes), revision


def read(files, revision, pointer, limits=LIMITS):
    return read_json_value(files, path="settings.json", revision=revision,
                           pointer=pointer, limits=limits)


def test_scalar_pointers_preserve_original_tokens_and_unicode_ranges(tmp_path):
    text = ('{"production":{"python":"3.13"},"label":"\U0001f680",\r\n'
            ' "staging":{"python":"3.14\\u002e0"},"a/b":{"~key":[null,false,12.50]}}')
    files, revision = source(tmp_path, text)

    staging = read(files, revision, "/staging/python")
    start = text.index('"3.14')
    assert staging == {"path": "settings.json", "revision": revision, "pointer": "/staging/python",
                       "start": start, "end": start + len('"3.14\\u002e0"'),
                       "text": '"3.14\\u002e0"', "value": "3.14.0"}
    assert text[staging["start"]:staging["end"]] == staging["text"]
    assert read(files, revision, "/a~1b/~0key/0")["value"] is None
    assert read(files, revision, "/a~1b/~0key/1")["value"] is False
    assert read(files, revision, "/a~1b/~0key/2")["text"] == "12.50"
    assert read(files, revision, "")["error"]["code"] == "not_scalar"
    files, revision = source(tmp_path, '{"":{"~1":{"01":true}}}')
    assert read(files, revision, "//~01/01")["value"] is True
    files, revision = source(tmp_path, " \t-1.20e+2\r\n")
    assert read(files, revision, "")["value"] == -120
    assert read(files, revision, "")["text"] == "-1.20e+2"


@pytest.mark.parametrize(("text", "pointer", "code"), [
    ('{"x":1,"x":2}', "/x", "duplicate_key"),
    (r'{"x":1,"other":{"private":1,"priv\u0061te":2}}', "/x", "duplicate_key"),
    (r'{"x":1,"other":"private\q"}', "/x", "invalid_json"),
    (r'{"x":"\ud800"}', "/x", "invalid_json"),
    ('{"x":1,"other":[true,]}', "/x", "invalid_json"),
    ('{"x":{"y":1,"y":2}}', "/x/y", "duplicate_key"),
    ('{"x":NaN}', "/x", "nonfinite_number"),
    ('{"x":1e999}', "/x", "nonfinite_number"),
    ('{"x":[1]}', "/x", "not_scalar"),
    ('{"x":1}', "/x~2", "invalid_pointer"),
    ('{"x":[1,2]}', "/x/01", "invalid_index"),
    ('{"x":[1,2]}', "/x/-", "invalid_index"),
    ('{"x":[1,2]}', "/x/2", "not_found"),
    ('{"x":1}', "/missing", "not_found"),
    ('{"x":1} trailing', "/x", "invalid_json"),
])
def test_invalid_json_and_locations_return_no_adjacent_content(tmp_path, text, pointer, code):
    files, revision = source(tmp_path, text)
    result = read(files, revision, pointer)
    assert result == {"error": {"code": code, "message": "Cannot select the pinned JSON scalar."}}
    assert text not in json.dumps(result)


def test_source_depth_node_and_selected_token_limits_are_enforced(tmp_path):
    files, revision = source(tmp_path, '{"x":"a\\u0062"}')
    assert read(files, revision, "/x", JsonValueLimits(max_token_bytes=7))["error"]["code"] == "token_too_large"
    capped = ScopedFiles(tmp_path, max_source_bytes=5)
    assert read(capped, revision, "/x", JsonValueLimits(max_source_bytes=5))["error"]["code"] == "source_too_large"
    assert read(files, revision, "/x", JsonValueLimits(max_depth=0))["error"]["code"] == "depth_limit"
    assert read(files, revision, "/x", JsonValueLimits(max_nodes=1))["error"]["code"] == "node_limit"


def test_stale_revision_never_returns_replacement_value(tmp_path):
    files, revision = source(tmp_path, '{"stage":"old-secret","production":"prod-secret"}')
    (tmp_path / "settings.json").write_text('{"stage":"new-secret","production":"prod-secret"}', encoding="utf-8")
    result = read(files, revision, "/stage")
    assert result["error"]["code"] == "stale_revision"
    assert "new-secret" not in json.dumps(result)
    assert "prod-secret" not in json.dumps(result)


def test_reopened_setting_requires_the_reviewed_bytes_even_with_current_labels(tmp_path):
    previous = '{"staging":{"python":"3.13"}}'
    files, old_revision = source(tmp_path, previous)
    cached = files.read_file("settings.json", old_revision, 0, 29, 29)
    assert cached["text"] == previous
    reopened, revision = source(tmp_path, previous.replace("3.13", "3.14"))
    current = reopened.inspect_file("settings.json")["source"]
    assert current["revision"] == revision != old_revision
    calls = []

    class CachedFiles(ScopedFiles):
        def read_file(self, *args):
            calls.append(args)
            return self.capture

    reader = CachedFiles(tmp_path, max_source_bytes=29, max_read_bytes=29)
    for capture in (cached, {**cached, "source": current}):
        reader.capture = capture
        assert read(reader, revision, "/staging/python") == {
            "error": {"code": "stale_revision", "message": "Cannot select the pinned JSON scalar."}}
    assert calls == [("settings.json", revision, 0, 29, 29)] * 2
    selected = read(reopened, revision, "/staging/python")
    assert selected == {"path": "settings.json", "revision": revision, "pointer": "/staging/python",
                        "start": 21, "end": 27, "text": '"3.14"', "value": "3.14"}
    assert (tmp_path / "settings.json").read_bytes()[21:27] == selected["text"].encode()


def test_incomplete_or_inconsistent_evidence_cannot_disclose_a_scalar(tmp_path):
    text = '{"x":"\u00e9"}'
    files, revision = source(tmp_path, text)
    metadata = files.inspect_file("settings.json")
    size = len(text.encode())
    capture = files.read_file("settings.json", revision, 0, len(text), size)
    assert capture["text"] == text

    class Reader(ScopedFiles):
        def inspect_file(self, path):
            return self.metadata

        def read_file(self, *args):
            assert self.metadata is metadata
            return self.capture

    reader = Reader(tmp_path, max_source_bytes=size)
    refusal = {"error": {"code": "stale_revision", "message": "Cannot select the pinned JSON scalar."}}
    for changes in ({"path": "another.json"}, {"encoding": "ascii"}, {"characters": False}, {"bytes": 1.0}):
        wrong = {**metadata["source"], **changes}
        reader.metadata = {**metadata, "source": wrong}
        assert read(reader, revision, "/x") == refusal
        reader.metadata = metadata
        reader.capture = {**capture, "source": wrong}
        assert read(reader, revision, "/x") == refusal
    for changes in ({"kind": "file_metadata"}, {"start": False}, {"end": len(text) - 1},
                    {"selected_bytes": len(text)}, {"source": None}, {"text": text + " "},
                    {"source": {**capture["source"], "characters": len(text) - 1}},
                    {"text": text.replace("\u00e9", "\ud800")}):
        reader.capture = {**capture, **changes}
        assert read(reader, revision, "/x") == refusal
    reader.capture = {"error": {"code": text, "message": text}, "text": text}
    assert read(reader, revision, "/x") == {
        "error": {"code": "file_unavailable", "message": "Cannot select the pinned JSON scalar."}}
    limited = ScopedFiles(tmp_path, max_source_bytes=size, max_read_bytes=size - 1)
    assert read(limited, revision, "/x")["error"]["code"] == "read_too_large"


def test_limits_include_later_siblings_and_count_original_bytes(tmp_path):
    text = '{"x":"\u00e9","other":[1]}'
    files, revision = source(tmp_path, text)
    size = len(text.encode("utf-8"))
    exact = JsonValueLimits(max_source_bytes=size, max_token_bytes=4, max_nodes=4, max_depth=2)
    assert read(ScopedFiles(tmp_path, max_source_bytes=size), revision, "/x", exact)["value"] == "\u00e9"
    assert read(files, revision, "/x", JsonValueLimits(max_token_bytes=3))["error"]["code"] == "token_too_large"
    assert read(files, revision, "/x", JsonValueLimits(max_depth=1))["error"]["code"] == "depth_limit"
    assert read(files, revision, "/x", JsonValueLimits(max_nodes=3))["error"]["code"] == "node_limit"

    class MetadataOnly(ScopedFiles):
        def read_file(self, *args, **kwargs):
            pytest.fail("oversized source requested")

    capped = MetadataOnly(tmp_path, max_source_bytes=size - 1)
    over = read(capped, revision, "/x", JsonValueLimits(max_source_bytes=size - 1))
    assert over["error"]["code"] == "source_too_large"


def test_inspection_cannot_widen_the_json_source_budget(tmp_path):
    document = '{"staging":{"python":"3.14"},"other":"123456"}'
    _, revision = source(tmp_path, document)
    limits = JsonValueLimits(max_source_bytes=29)
    reads = []

    class ReopenedFiles(ScopedFiles):
        def inspect_file(self, path):
            super().__init__(tmp_path, max_source_bytes=64, max_read_bytes=64)
            return super().inspect_file(path)

        def read_file(self, *args):
            reads.append(args)
            return super().read_file(*args)

    files = ReopenedFiles(tmp_path, max_source_bytes=limits.max_source_bytes, max_read_bytes=64)
    result = read(files, revision, "/staging/python", limits)
    assert reads == []
    assert result == {"error": {"code": "source_too_large", "message": "Cannot select the pinned JSON scalar."}}


def test_source_budget_rejects_wider_scope_before_inspection(tmp_path):
    text = '{"x":1,"padding":"' + 'a' * 131072 + '"}'
    _, revision = source(tmp_path, text)

    class NoSnapshot(ScopedFiles):
        def inspect_file(self, path):
            pytest.fail("Inspection would snapshot the oversized source")

        def read_file(self, *args, **kwargs):
            pytest.fail("Read would snapshot the oversized source")

    files = NoSnapshot(tmp_path, max_source_bytes=262144, max_read_bytes=262144)
    limits = JsonValueLimits(max_source_bytes=1024)
    with pytest.raises(ValueError, match="max_source_bytes"):
        read(files, revision, "/x", limits)
    with pytest.raises(ValueError, match="max_source_bytes"):
        read_json_value_tool(files, binding="settings-v1", limits=limits)
    bounded = NoSnapshot(tmp_path, max_source_bytes=limits.max_source_bytes)
    tool = read_json_value_tool(bounded, binding="settings-v1", limits=limits)
    tool.preflight(path="settings.json", revision=revision, pointer="/x")
    with pytest.raises(WorldPreconditionError) as invalid:
        tool.preflight(path="../settings.json", revision=revision, pointer="/x")
    assert invalid.value.code == "invalid_path"


def test_changed_pointer_replacement_during_read_and_reopened_grant(tmp_path):
    _, revision = source(tmp_path, '{"production":"secret","staging":"safe"}')
    replacement = tmp_path / "replacement.json"
    replacement.write_bytes(b'{"production":"new-secret","staging":"new-value"}')
    inspected = []

    class ReplacingFiles(ScopedFiles):
        def inspect_file(self, path):
            inspected.append(path)
            return super().inspect_file(path)

        def read_file(self, *args, **kwargs):
            replacement.replace(tmp_path / "settings.json")
            return super().read_file(*args, **kwargs)

    files = ReplacingFiles(tmp_path, max_source_bytes=LIMITS.max_source_bytes)
    tool = read_json_value_tool(files, binding="settings-v1", limits=LIMITS)
    assert tool.name == "read_json_value" and tool.effect == "read"
    state = tmp_path / "turns.sqlite"
    staging = {"path": "settings.json", "revision": revision, "pointer": "/staging"}

    def compose(store, grants):
        return WorldTools(session_id="settings", store=store, grants=grants, tools=[tool],
                          select_grant=lambda call: GrantSelection("once", grants.get("once").revision),
                          observations=ToolObservations(), clock=lambda: 5)

    def dispatch(store, world, identity, arguments):
        call = {"call_id": identity, "name": tool.name, "arguments": json.dumps(arguments)}
        store.begin_turn("settings", identity, {"model": "fixture"})
        store.record_attempt(identity, identity, call)
        result = world.dispatch(call)
        store.record_observation(identity, identity, result)
        assert "secret" not in result["output"] and "new-value" not in result["output"]
        return json.loads(result["output"])["error"]["code"]

    with TurnStore(state) as store:
        store.create_session("settings")
        grants = GrantStore(state)
        world = compose(store, grants)
        proposal = world.proposal(tool.name, staging)
        grants.create(grant_permission(proposal, source="user", user_event_id="approve-staging",
                                       grant_id="once", now=1, expires_at=10, one_use=True))
        changed = {**staging, "pointer": "/production"}
        assert world.proposal(tool.name, changed) != proposal
        assert dispatch(store, world, "changed", changed) == "scope_mismatch"
        assert grants.get("once").grant.consumed_at is None
        assert inspected == []
        assert dispatch(store, world, "approved", staging) == "stale_revision"
        assert inspected == ["settings.json"] and not replacement.exists()

    with TurnStore(state) as reopened:
        grants = GrantStore(state)
        assert dispatch(reopened, compose(reopened, grants), "repeat", staging) == "already_used"
        assert grants.get("once").grant.consumed_at == 5
        assert inspected == ["settings.json"]


def _event(identity, *, text=None, call=None):
    output = ([call] if call else [{"id": "message-1", "type": "message", "role": "assistant",
                                    "status": "completed", "content": [{"type": "output_text", "text": text}]}])
    response = {"id": identity, "status": "completed", "model": "fixture", "output": output}
    return [{"type": "response.created", "response": {"id": identity, "status": "in_progress"}},
            {"type": "response.completed", "response": response}]


def _sse(events):
    return b"".join(b"data: " + json.dumps(event).encode("utf-8") + b"\n\n" for event in events)


HOST = """
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

target, workspace, state, base_url, revision, call_id = sys.argv[1:]
sys.path.insert(0, target)
import plaino.json_value
from plaino.file_tools import ScopedFiles
from plaino.grant_store import GrantStore
from plaino.json_value import JsonValueLimits, read_json_value_tool
from plaino.responses import ResponsesClient
from plaino.session import ToolObservations
from plaino.store import TurnStore
from plaino.streaming_store import DurableStreamingTurnRunner
from plaino.tool_permissions import grant_permission
from plaino.world_tools import GrantSelection, WorldDispatchError, WorldTools

assert Path(plaino.json_value.__file__).resolve().is_relative_to(Path(target).resolve())
path = Path(workspace) / "settings.json"
stale = call_id == "setting-stale"
reads = []
if stale:
    previous = ScopedFiles(workspace, max_source_bytes=65536)
    old = previous.inspect_file(path.name)["source"]
    cached = previous.read_file(path.name, old["revision"], 0, 29, 29)
    assert cached["text"] == '{"staging":{"python":"3.13"}}'
    assert cached["source"]["revision"] != revision
    path.write_bytes(path.read_bytes().replace(b"3.13", b"3.14"))

    class PathCache(ScopedFiles):
        def read_file(self, *args):
            reads.append(args)
            return cached

    files = PathCache(workspace, max_source_bytes=65536)
else:
    files = ScopedFiles(workspace, max_source_bytes=65536)
assert "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest() == revision
binding = ("settings-cache:" if stale else "settings-root:") + workspace
tool = read_json_value_tool(files, binding=binding, limits=JsonValueLimits())
arguments = {"path": "settings.json", "revision": revision, "pointer": "/staging/python"}

def compose(store, grants):
    return WorldTools(session_id="settings", store=store, grants=grants, tools=[tool],
                      select_grant=lambda call: GrantSelection("once", grants.get("once").revision),
                      observations=ToolObservations(), clock=lambda: 110)

with TurnStore(state) as store:
    store.create_session("settings")
    grants = GrantStore(state)
    world = compose(store, grants)
    proposal = world.proposal(tool.name, arguments)
    grants.create(grant_permission(proposal, source="user", user_event_id="approve-" + call_id,
                                   grant_id="once", now=100, expires_at=200, one_use=True))
    runner = DurableStreamingTurnRunner(ResponsesClient(base_url, timeout=3), store, tools=world,
                                        tool_observations=world.observations)
    with world.bind_stream(runner):
        result = runner.run("settings", "Read staging Python only", model="fixture")
    answer = "Review needed." if stale else "Read complete."
    assert result.publication["messages"][-1] == {"role": "assistant", "content": answer}

with TurnStore(state) as reopened:
    turn, = reopened.recover("settings")
    assert turn["status"] == "published"
    effect, = [item for item in turn["effects"] if item["tool_call"]["type"] == "function_call"]
    assert effect["call_id"] == call_id
    admission, = [item for item in turn["effects"] if item["tool_call"]["type"] == "world_admission"]
    evidence = admission["result"]["evidence"]
    assert evidence == admission["tool_call"]["arguments"]
    assert (evidence["tool"], evidence["binding"], evidence["arguments"]) == (tool.name, binding, arguments)
    assert (evidence["effect_id"], evidence["call_id"]) == (effect["effect_id"], call_id)
    grants = GrantStore(state)
    receipt = grants.get_receipt(effect["effect_id"], call_id)
    assert evidence["claim"] == asdict(receipt) and receipt.grant.proposal == proposal
    assert receipt.grant.one_use and receipt.grant.consumed_at == 110 and receipt.revision == 2
    assert grants.get("once").grant == receipt.grant
    try:
        compose(reopened, grants).dispatch(effect["tool_call"])
    except WorldDispatchError as error:
        assert error.code == "already_observed"
    else:
        raise AssertionError("replayed a settled read")
    value = json.loads(effect["result"]["result"]["output"])
    if stale:
        assert reads == [(path.name, revision, 0, 29, 29)]
        assert value == {"error": {"code": "stale_revision", "message": "Cannot select the pinned JSON scalar."}}
        print(f"{arguments['pointer']}: {value['error']['code']}")
    else:
        original = path.read_bytes().decode("utf-8")
        assert original[value["start"]:value["end"]] == value["text"]
        assert value["pointer"] == arguments["pointer"]
        assert json.loads(value["text"]) == value["value"] == "3.14"
        print(f"staging {value['pointer']} = {value['value']}")
"""


def _install(tmp_path, repo):
    wheels, target = tmp_path / "wheels", tmp_path / "installed"
    pip = [sys.executable, "-I", "-B", "-m", "pip"]
    offline = ["--no-cache-dir", "--no-index", "--no-deps"]
    subprocess.run([*pip, "wheel", *offline, "--no-build-isolation", "--wheel-dir", wheels, repo],
                   cwd=tmp_path, check=True, timeout=90)
    wheel, = wheels.glob("plaino-*.whl")
    subprocess.run([*pip, "install", *offline, "--target", target, wheel], cwd=tmp_path, check=True, timeout=90)
    return target


def _setting_handler(requests, rounds):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, payload))
            body = rounds.pop(0)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return Handler


def test_installed_granted_setting_over_sse(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    assert not tmp_path.resolve().is_relative_to(repo)
    target = _install(tmp_path, repo)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    original = '{"production":{"python":"3.13"},\r\n "staging":{"python":"3.14"}}'
    path = workspace / "settings.json"
    path.write_bytes(original.encode("utf-8"))
    revision = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    arguments = {"path": "settings.json", "revision": revision, "pointer": "/staging/python"}
    call = {"id": "item-setting-1", "type": "function_call", "call_id": "setting-1",
            "name": "read_json_value", "arguments": json.dumps(arguments), "status": "completed"}
    requests = []
    rounds = [_sse(_event("tool-response", call=call)), _sse(_event("final-response", text="Read complete."))]

    state = tmp_path / "setting.sqlite"
    Handler = _setting_handler(requests, rounds)
    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            base = f"http://127.0.0.1:{server.server_port}/v1"
            host = subprocess.run([sys.executable, "-I", "-S", "-B", "-W", "error", "-c", HOST,
                                   str(target), str(workspace), str(state), base, revision, "setting-1"], cwd=tmp_path,
                                  stdout=subprocess.PIPE, text=True, timeout=20, check=True)
        finally:
            server.shutdown()
            thread.join(timeout=5)
            assert not thread.is_alive()
    assert not rounds and [path for path, payload in requests] == ["/v1/responses"] * 2
    first, second = [payload for path, payload in requests]
    assert first["stream"] and second["stream"] and second["previous_response_id"] == "tool-response"
    definition, = first["tools"]
    assert definition["name"] == "read_json_value" and second["tools"] == first["tools"]
    assert set(definition["parameters"]["properties"]) == set(arguments)
    output, = second["input"]
    assert output["type"] == "function_call_output" and output["call_id"] == "setting-1"
    evidence = json.loads(output["output"])
    assert path.read_bytes() == original.encode("utf-8")
    start = original.index('"3.14"')
    assert evidence == {**arguments, "start": start, "end": start + 6, "text": '"3.14"', "value": "3.14"}
    assert original[evidence["start"]:evidence["end"]] == evidence["text"]
    assert "3.13" not in json.dumps(requests) and "production" not in json.dumps(requests)
    assert host.stdout.strip() == "staging /staging/python = 3.14"
    retained = tmp_path / ".state" / "setting.sqlite"
    retained.parent.mkdir(parents=True, exist_ok=True)
    retained.write_bytes(state.read_bytes())
    with closing(sqlite3.connect(retained.resolve().as_uri() + "?mode=ro", uri=True)) as database:
        result, = database.execute("SELECT result_json FROM effects WHERE call_id='setting-1'").fetchall()
        assert json.loads(result[0])["result"] == output
        assert database.execute("SELECT call_id, revision FROM plaino_grant_receipts").fetchall() == [("setting-1", 2)]
        message, = database.execute("SELECT content FROM messages WHERE session_id='settings'").fetchall()
        assert json.loads(message[0])["messages"] == [
            {"role": "user", "content": "Read staging Python only"},
            {"role": "assistant", "content": "Read complete."},
        ]
    print(host.stdout.strip())


def test_installed_stale_cached_setting_over_sse(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    assert not tmp_path.resolve().is_relative_to(repo)
    target = _install(tmp_path, repo)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    path = workspace / "settings.json"
    path.write_bytes(b'{"staging":{"python":"3.13"}}')
    reviewed = b'{"staging":{"python":"3.14"}}'
    revision = "sha256:" + hashlib.sha256(reviewed).hexdigest()
    arguments = {"path": "settings.json", "revision": revision, "pointer": "/staging/python"}
    call = {"id": "item-setting-stale", "type": "function_call", "call_id": "setting-stale",
            "name": "read_json_value", "arguments": json.dumps(arguments), "status": "completed"}
    requests = []
    rounds = [_sse(_event("tool-response", call=call)), _sse(_event("final-response", text="Review needed."))]
    state = tmp_path / "cached.sqlite"
    Handler = _setting_handler(requests, rounds)
    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            base = f"http://127.0.0.1:{server.server_port}/v1"
            host = subprocess.run([sys.executable, "-I", "-S", "-B", "-W", "error", "-c", HOST,
                                   str(target), str(workspace), str(state), base, revision, "setting-stale"], cwd=tmp_path,
                                  stdout=subprocess.PIPE, text=True, timeout=20, check=True)
        finally:
            server.shutdown()
            thread.join(timeout=5)
            assert not thread.is_alive()
    assert not rounds and [path for path, payload in requests] == ["/v1/responses"] * 2
    first, second = [payload for path, payload in requests]
    assert first["stream"] and second["stream"] and second["previous_response_id"] == "tool-response"
    definition, = first["tools"]
    assert definition["name"] == "read_json_value" and second["tools"] == first["tools"]
    assert set(definition["parameters"]["properties"]) == set(arguments)
    output, = second["input"]
    assert output["type"] == "function_call_output" and output["call_id"] == "setting-stale"
    evidence = json.loads(output["output"])
    assert path.read_bytes() == reviewed
    assert evidence == {"error": {"code": "stale_revision", "message": "Cannot select the pinned JSON scalar."}}
    assert "3.13" not in json.dumps(requests) and "production" not in json.dumps(requests)
    assert "3.14" not in json.dumps(requests)
    assert host.stdout.strip() == "/staging/python: stale_revision"
    retained = tmp_path / ".state" / "cached.sqlite"
    retained.parent.mkdir(parents=True, exist_ok=True)
    retained.write_bytes(state.read_bytes())
    with closing(sqlite3.connect(retained.resolve().as_uri() + "?mode=ro", uri=True)) as database:
        result, = database.execute("SELECT result_json FROM effects WHERE call_id='setting-stale'").fetchall()
        assert json.loads(result[0])["result"] == output
        assert database.execute("SELECT call_id, revision FROM plaino_grant_receipts").fetchall() == [("setting-stale", 2)]
        message, = database.execute("SELECT content FROM messages WHERE session_id='settings'").fetchall()
        assert json.loads(message[0])["messages"] == [
            {"role": "user", "content": "Read staging Python only"},
            {"role": "assistant", "content": "Review needed."},
        ]
    print(host.stdout.strip())
