"""Semantic selection and installed-host evidence with scripted loopback SSE."""

from contextlib import closing
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import threading

import pytest

from plaino.file_tools import ScopedFiles
from plaino.grant_store import GrantStore
from plaino.session import ToolObservations
from plaino.store import TurnStore
from plaino.toml_selection import read_toml_string, toml_string_tool, TomlStringLimits
from plaino.tool_permissions import grant_permission
from plaino.world_tools import GrantSelection, WorldTools


MANIFEST = ('# requires-python = "comment-decoy"\n'
            '"project.requires-python" = "dotted-decoy"\n'
            '[tool.decoy]\nrequires-python = "table-decoy"\n'
            '[project]\nrequires-python = ">=3.11"\nprivate = "PRIVATE-SIBLING"\n')


def manifest(tmp_path, text=MANIFEST):
    raw = text.encode("utf-8")
    (tmp_path / "pyproject.toml").write_bytes(raw)
    return ScopedFiles(tmp_path), "sha256:" + hashlib.sha256(raw).hexdigest()


def select(files, pin, **changes):
    arguments = {"path": "pyproject.toml", "revision": pin,
                 "key_path": ["project", "requires-python"], "max_bytes": 64}
    return read_toml_string(files, **(arguments | changes))


def expected_selection(revision):
    return {"kind": "toml_string_selection", "source": {
        "path": "pyproject.toml", "revision": revision, "encoding": "utf-8",
        "bytes": len(MANIFEST.encode("utf-8")), "characters": len(MANIFEST)},
        "key_path": ["project", "requires-python"], "value": ">=3.11", "selected_bytes": 6}


def test_only_decoded_string_and_original_pin_are_disclosed(tmp_path):
    files, revision = manifest(tmp_path)
    result = select(files, revision)
    assert result == {"kind": "toml_string_selection", "source": {
        "path": "pyproject.toml", "revision": revision, "encoding": "utf-8",
        "bytes": len(MANIFEST.encode("utf-8")), "characters": len(MANIFEST)},
        "key_path": ["project", "requires-python"], "value": ">=3.11", "selected_bytes": 6}
    assert select(files, revision, key_path=["project.requires-python"])["value"] == "dotted-decoy"


@pytest.mark.parametrize(("text", "expected"), [
    ('project = {requires-python = ">=3.11", private = "PRIVATE-SIBLING"}', ">=3.11"),
    ('project.requires-python = ">=3.11" # unrelated comment', ">=3.11"),
    ('["project"]\n"requires-python" = "\\u003e=3.11"', ">=3.11"),
    ("['project']\n'requires-python' = '>=3.11'", ">=3.11"),
    ('[project]\nrequires-python = """\nfirst\\nsecond\\\n   third"""', "first\nsecondthird"),
    ("[project]\nrequires-python = '''\nraw\\ntext\n'''", "raw\\ntext\n"),
])
def test_toml_semantics_not_literal_occurrences(tmp_path, text, expected):
    files, revision = manifest(tmp_path, text)
    result = select(files, revision)
    assert result["value"] == expected
    assert result["selected_bytes"] == len(expected.encode("utf-8"))
    assert not {"text", "start", "end"}.intersection(result)


@pytest.mark.parametrize(("suffix", "code"), [
    ('\nprivate = "duplicate"', "invalid_toml"),
    ('\n[other]\nx = 1\nx = 2', "invalid_toml"),
    ('\n[other]\nx = "unterminated', "invalid_toml"),
    ('\n[other]\nx = ' + '9' * 5000, "invalid_toml"),
], ids=["duplicate-leaf", "duplicate-sibling", "malformed-sibling", "oversized-integer"])
def test_complete_document_validation_has_payload_free_errors(tmp_path, suffix, code):
    files, revision = manifest(tmp_path, MANIFEST + suffix)
    assert select(files, revision) == {
        "error": {"code": code, "message": "Cannot select the pinned TOML string."}}


@pytest.mark.parametrize("value", ['{}', '[]', '["text"]', '42', 'true', '3.14', '1979-05-27'])
def test_non_string_targets_are_not_coerced(tmp_path, value):
    files, revision = manifest(tmp_path, '[project]\nrequires-python = ' + value)
    assert select(files, revision)["error"]["code"] == "not_string"
    assert select(files, revision, key_path=["project"])["error"]["code"] == "not_string"
    assert select(files, revision, key_path=["missing"])["error"]["code"] == "not_found"


@pytest.mark.parametrize(("changes", "code"), [
    ({"path": "../pyproject.toml"}, "invalid_path"),
    ({"path": "/pyproject.toml"}, "invalid_path"),
    ({"path": "C:/pyproject.toml"}, "invalid_path"),
    ({"revision": "sha256:short"}, "invalid_revision"),
    ({"key_path": []}, "invalid_key_path"),
    ({"key_path": ["project", ""]}, "invalid_key_path"),
    ({"key_path": "project.requires-python"}, "invalid_key_path"),
    ({"key_path": ["x"] * 33}, "depth_limit"),
    ({"key_path": ["project", "é"], "limits": TomlStringLimits(max_source_bytes=8)}, "invalid_key_path"),
    ({"max_bytes": True}, "invalid_byte_limit"),
    ({"max_bytes": 4097}, "invalid_byte_limit"),
])
def test_invalid_selections_never_inspect(changes, code):
    class Unreadable:
        def inspect_file(self, path):
            pytest.fail("invalid selection inspected source")

        def read_file(self, *args):
            pytest.fail("invalid selection read source")

    assert select(Unreadable(), "sha256:" + "0" * 64, **changes)["error"]["code"] == code


def test_source_and_decoded_utf8_budgets_and_changed_read(tmp_path):
    files, revision = manifest(tmp_path, '[project]\nrequires-python = "é\\u00e9"')
    assert select(files, revision, max_bytes=4)["value"] == "éé"
    assert select(files, revision, max_bytes=3)["error"]["code"] == "result_too_large"

    class Reader:
        def inspect_file(self, path):
            return files.inspect_file(path)

        def read_file(self, *args):
            pytest.fail("oversized document read")

    assert select(Reader(), revision, limits=TomlStringLimits(max_source_bytes=24))[
        "error"]["code"] == "source_too_large"

    class ReplacingReader(Reader):
        def read_file(self, *args):
            (tmp_path / "pyproject.toml").write_text('replacement = "DO-NOT-DISCLOSE"', encoding="utf-8")
            return files.read_file(*args)

    assert select(ReplacingReader(), revision)["error"]["code"] == "source_changed"
    files, revision = manifest(tmp_path, '[project]\nrequires-python = ""')
    assert select(files, revision, max_bytes=0)["value"] == ""


def test_file_failures_never_relay_reader_diagnostics(tmp_path):
    files, revision = manifest(tmp_path)
    (tmp_path / "pyproject.toml").write_bytes(b'private = "PRIVATE-SIBLING\xff"')
    assert select(files, revision) == {"error": {
        "code": "invalid_encoding", "message": "Cannot select the pinned TOML string."}}

    class Unavailable:
        def inspect_file(self, path):
            return {"error": {"code": "native-secret-code", "message": "PRIVATE-SIBLING"}}

        def read_file(self, *args):
            pytest.fail("failed inspection reached a read")

    assert select(Unavailable(), revision) == {"error": {
        "code": "file_unavailable", "message": "Cannot select the pinned TOML string."}}


def dispatch(store, world, identity, arguments):
    call = {"type": "function_call", "name": "read_toml_string", "call_id": identity,
            "arguments": json.dumps(arguments)}
    store.begin_turn("manifest", identity, {"model": "fixture"})
    store.record_attempt(identity, identity, call)
    result = world.dispatch(call)
    store.record_observation(identity, identity, result)
    return json.loads(result["output"])


def test_exact_key_path_and_byte_allowance_cannot_expand_grant(tmp_path):
    files, revision = manifest(tmp_path)
    (tmp_path / "other.toml").write_bytes(MANIFEST.encode("utf-8"))

    class MetadataOnly:
        def inspect_file(self, path):
            return files.inspect_file(path)

        def read_file(self, *args):
            pytest.fail("unapproved arguments reached the source read")

    arguments = {"path": "pyproject.toml", "revision": revision,
                 "key_path": ["project", "requires-python"], "max_bytes": 64}
    tool = toml_string_tool(MetadataOnly(), binding="manifest-root-v1")
    assert tool.effect == "read" and tool.binding == "manifest-root-v1"
    with TurnStore(tmp_path / "scope.sqlite") as store:
        store.create_session("manifest")
        grants = GrantStore(tmp_path / "scope.sqlite")
        world = WorldTools(session_id="manifest", store=store, grants=grants, tools=[tool],
                           select_grant=lambda call: GrantSelection("once", 1),
                           observations=ToolObservations(), clock=lambda: 5)
        grants.create(grant_permission(world.proposal(tool.name, arguments), source="user",
                      user_event_id="approve", grant_id="once", now=1, expires_at=10, one_use=True))
        for identity, changes in [("file", {"path": "other.toml"}),
                                  ("path", {"key_path": ["project", "private"]}),
                                  ("cap", {"max_bytes": 65})]:
            assert dispatch(store, world, identity, arguments | changes)["error"]["code"] == "scope_mismatch"
        assert grants.get("once").grant.consumed_at is None
        assert not any(event["data"].get("type") == "world_admission"
                       for event in store.events("manifest") if event["type"] == "attempt")


REVIEW = '''
import json
from pathlib import Path
import sys
target, workspace, revision = sys.argv[1:4]
sys.path.insert(0, target)
import plaino.toml_selection
from plaino.file_tools import ScopedFiles
from plaino.toml_selection import read_toml_string
assert Path(plaino.toml_selection.__file__).resolve().is_relative_to(Path(target).resolve())
arguments = {"path": "pyproject.toml", "revision": revision,
             "key_path": ["project", "requires-python"], "max_bytes": 64}
files = ScopedFiles(workspace, max_source_bytes=65536, max_read_bytes=65536)

def review(during):
    live = arguments["key_path"].copy()
    class MovingReader:
        def inspect_file(self, path):
            if during == "inspect_file":
                live[1] = "private"
            return files.inspect_file(path)
        def read_file(self, *args):
            if during == "read_file":
                live[1] = "private"
            return files.read_file(*args)

    result = read_toml_string(MovingReader(), **(arguments | {"key_path": live}))
    assert live == ["project", "private"]
    assert result["key_path"] == arguments["key_path"], result
    assert result["source"]["path"] == arguments["path"] and result["source"]["revision"] == revision
    assert result["value"] == ">=3.11" and result["selected_bytes"] == 6
    return result, live
'''


HOST = REVIEW + '''
from plaino.grant_store import GrantStore
from plaino.responses import ResponsesClient
from plaino.session import ToolObservations
from plaino.store import TurnStore
from plaino.streaming_store import DurableStreamingTurnRunner
from plaino.toml_selection import toml_string_tool
from plaino.tool_permissions import grant_permission
from plaino.world_tools import GrantSelection, WorldTools
state, base, mode = sys.argv[4:]
reads = []
class Reader:
    def inspect_file(self, path):
        return files.inspect_file(path)
    def read_file(self, *args):
        reads.append(args)
        return files.read_file(*args)
tool = toml_string_tool(Reader(), binding="manifest-root:" + workspace + ":64k/32/4k-v1")
def compose(store, grants):
    return WorldTools(session_id="manifest", store=store, grants=grants, tools=[tool],
        select_grant=lambda call: GrantSelection("once", grants.get("once").revision),
        observations=ToolObservations(), clock=lambda: 110)
with TurnStore(state) as store:
    store.create_session("manifest")
    grants = GrantStore(state)
    world = compose(store, grants)
    if mode in ("review", "stale"):
        reviewed, live = review("read_file")
        assert not grants.list_grants("manifest", max_grants=1, max_bytes=65536)
        assert not store.events("manifest") and not reads
        if mode == "review":
            print(f"Reviewed {'.'.join(reviewed['key_path'])}: {reviewed['value']}")
    grants.create(grant_permission(world.proposal(tool.name, arguments), source="user",
        user_event_id="approve-manifest", grant_id="once", now=100, expires_at=200, one_use=True))
    if mode == "stale":
        (Path(workspace) / "pyproject.toml").write_text(
            '[project]\\nrequires-python = "REPLACEMENT-PRIVATE"', encoding="utf-8")
    runner = DurableStreamingTurnRunner(ResponsesClient(base, timeout=3), store,
        tools=world, tool_observations=world.observations)
    with world.bind_stream(runner):
        result = runner.run("manifest", "Read the declared Python requirement only", model="fixture")
    answer = result.publication["messages"][-1]["content"]
    assert answer == ("source_changed" if mode == "stale" else "Requires Python >=3.11")
    assert len(reads) == (0 if mode == "stale" else 1)
    print(answer)
reads_before_reopen = len(reads)
with TurnStore(state) as reopened:
    turn, = reopened.recover("manifest")
    assert turn["status"] == "published"
    published = reopened.publication("manifest", turn["turn_id"], max_bytes=65536)
    assert published["messages"][-1] == {"role": "assistant", "content": answer}
    effect, = [item for item in turn["effects"] if item["call_id"] == "manifest-1"]
    assert effect["status"] == "observed"
    published = json.loads(reopened.messages("manifest")[-1]["content"])
    assert published["messages"][-1]["content"] == answer
    assert len(reads) == reads_before_reopen
    value = json.loads(effect["result"]["result"]["output"])
    admission = [item for item in turn["effects"] if item["tool_call"]["type"] == "world_admission"]
    models = [item for item in turn["effects"] if item["tool_call"]["type"] == "model_request"]
    assert len(models) == 2 and all(item["status"] == "observed" for item in models)
    grants = GrantStore(state)
    stored, = grants.list_grants("manifest", max_grants=1, max_bytes=65536)
    assert stored.grant.grant_id == "once"
    if mode == "stale":
        assert value["error"]["code"] == "source_changed" and not admission and not reads
        assert grants.get("once").revision == 1 and grants.get("once").grant.consumed_at is None
        assert grants.get_receipt(effect["effect_id"], "manifest-1") is None
    else:
        if mode == "review":
            assert value == reviewed
        assert stored.grant.consumed_at == 110
        assert value["value"] == ">=3.11" and value["source"]["revision"] == revision
        assert len(reads) == len(admission) == 1
        assert reads[0] == ("pyproject.toml", revision, 0, value["source"]["characters"], value["source"]["bytes"])
        evidence = admission[0]["result"]["evidence"]
        assert evidence["call_id"] == "manifest-1" and evidence["attempt_id"] == effect["effect_id"]
        assert evidence["arguments"] == arguments
        assert evidence["active_publication"]["model_effect_id"] == models[0]["effect_id"]
        assert grants.get_receipt(effect["effect_id"], "manifest-1").grant.consumed_at == 110
        with TurnStore(Path(workspace) / "repeat.sqlite") as retry:
            retry.create_session("manifest")
            repeat = compose(retry, grants)
            retry.begin_turn("manifest", "repeat", {"model": "fixture"})
            call = dict(effect["tool_call"], call_id="manifest-repeat")
            retry.record_attempt("repeat", "repeat", call)
            refused = repeat.dispatch(call)
            retry.record_observation("repeat", "repeat", refused)
            assert json.loads(refused["output"])["error"]["code"] == "already_used"
            assert len(reads) == 1
'''


@pytest.fixture(scope="module")
def installed(tmp_path_factory):
    root = tmp_path_factory.mktemp("toml-installed")
    repo = Path(__file__).resolve().parents[1]
    assert not root.resolve().is_relative_to(repo)
    pip = [sys.executable, "-I", "-B", "-m", "pip"]
    offline = ["--no-cache-dir", "--no-index", "--no-deps"]
    subprocess.run([*pip, "wheel", *offline, "--no-build-isolation", "--wheel-dir", root, repo],
                   cwd=root, check=True, timeout=90)
    wheel, = root.glob("plaino-*.whl")
    target = root / "installed"
    subprocess.run([*pip, "install", *offline, "--target", target, wheel],
                   cwd=root, check=True, timeout=90)
    return target


@pytest.mark.parametrize("during", ["inspect_file", "read_file"])
def test_installed_selection_stays_on_requested_key(tmp_path, installed, during):
    _, revision = manifest(tmp_path)
    script = REVIEW + '''
result, live = review(sys.argv[4])
later = read_toml_string(files, **(arguments | {"key_path": live}))
assert later["key_path"] == ["project", "private"] and later["value"] == "PRIVATE-SIBLING"
live.clear()
assert later["key_path"] == ["project", "private"]
print(json.dumps(result))
'''
    host = subprocess.run([sys.executable, "-I", "-S", "-B", "-W", "error", "-c", script,
                           str(installed), str(tmp_path), revision, during], cwd=tmp_path,
                          check=True, timeout=20, text=True, capture_output=True)
    assert json.loads(host.stdout) == expected_selection(revision)


def installed_scenario(tmp_path, installed, mode):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    _, revision = manifest(workspace)
    arguments = {"path": "pyproject.toml", "revision": revision,
                 "key_path": ["project", "requires-python"], "max_bytes": 64}
    call = {"type": "function_call", "id": "item-manifest-1", "call_id": "manifest-1",
            "name": "read_toml_string", "arguments": json.dumps(arguments), "status": "completed"}
    answer = "source_changed" if mode == "stale" else "Requires Python >=3.11"
    output = {"id": "message-1", "type": "message", "role": "assistant", "status": "completed",
              "content": [{"type": "output_text", "text": answer}]}
    rounds = [("tool-response", [call]), ("final-response", [output])]
    requests = []
    grants_at_first_post = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if not requests:
                with closing(sqlite3.connect(state.as_uri() + "?mode=ro", uri=True)) as database:
                    grants_at_first_post.extend(database.execute(
                        "SELECT grant_id, user_event_id, revision FROM plaino_grants"))
            requests.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            identity, output = rounds.pop(0)
            response = {"id": identity, "status": "completed", "model": "fixture", "output": output}
            body = b"".join(b"data: " + json.dumps(event).encode() + b"\n\n" for event in [
                {"type": "response.created", "response": {"id": identity, "status": "in_progress"}},
                {"type": "response.completed", "response": response}])
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    state = tmp_path / ("stale.sqlite" if mode == "stale" else "tools.sqlite")
    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            host = subprocess.run([sys.executable, "-I", "-S", "-B", "-W", "error", "-c", HOST,
                str(installed), str(workspace), revision, str(state), f"http://127.0.0.1:{server.server_port}/v1",
                mode], cwd=tmp_path, check=True, timeout=20, text=True, capture_output=True)
        finally:
            server.shutdown()
            thread.join(timeout=5)
            assert not thread.is_alive()
    assert not rounds and [path for path, payload in requests] == ["/v1/responses"] * 2
    assert grants_at_first_post == [("once", "approve-manifest", 1)]
    first, second = [payload for path, payload in requests]
    definition, = first["tools"]
    assert definition["type"] == "function" and definition["name"] == "read_toml_string"
    assert set(definition["parameters"]["required"]) == set(arguments)
    assert first["stream"] and second["stream"] and second["previous_response_id"] == "tool-response"
    correlated, = second["input"]
    assert correlated["type"] == "function_call_output" and correlated["call_id"] == "manifest-1"
    selected = json.loads(correlated["output"])
    if mode == "stale":
        assert selected["error"]["code"] == "source_changed"
    else:
        assert selected["value"] == ">=3.11" and selected["source"]["revision"] == revision
        assert selected["key_path"] == arguments["key_path"] and selected["selected_bytes"] == 6
        assert set(selected) == {"kind", "source", "key_path", "value", "selected_bytes"}
        assert selected == expected_selection(revision)
    with closing(sqlite3.connect(state)) as database:
        effects = database.execute("SELECT tool_call_json, result_json FROM effects").fetchall()
        assert sum(json.loads(call)["type"] == "world_admission" for call, result in effects) == (mode != "stale")
        assert database.execute(
            "SELECT count(*) FROM effects WHERE json_extract(tool_call_json,'$.name')='read_toml_string' "
            "AND json_extract(tool_call_json,'$.type')='function_call' AND result_json IS NOT NULL"
        ).fetchone() == (1,)
        assert database.execute(
            "SELECT count(*) FROM turns WHERE session_id='manifest' AND response_json IS NOT NULL"
        ).fetchone() == (1,)
        persisted, = database.execute("SELECT result_json FROM effects WHERE call_id='manifest-1'").fetchone()
        assert json.loads(persisted)["result"] == correlated
        retained = json.dumps(database.execute("SELECT * FROM events").fetchall())
    for private in ["PRIVATE-SIBLING", "dotted-decoy", "comment-decoy", "table-decoy", "REPLACEMENT-PRIVATE"]:
        assert private not in host.stdout
        assert private not in json.dumps(requests) and private not in retained
        assert private.encode("utf-8") not in state.read_bytes()
    if mode == "review":
        answer = "Reviewed project.requires-python: >=3.11\n" + answer
    assert host.stdout.strip() == answer
    print(host.stdout.strip())


def test_installed_granted_manifest_read(tmp_path, installed):
    installed_scenario(tmp_path, installed, "read")


def test_installed_review_matches_granted_key_after_selection_change(tmp_path, installed):
    installed_scenario(tmp_path, installed, "review")


def test_installed_changed_manifest_refused(tmp_path, installed):
    installed_scenario(tmp_path, installed, "stale")
