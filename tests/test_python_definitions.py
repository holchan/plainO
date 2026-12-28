"""Declaration lookup through scoped reads, durable grants and loopback JSON."""

from contextlib import closing
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from threading import Thread

import pytest

from plaino.file_tools import ScopedFiles
from plaino.grant_store import GrantStore
from plaino.python_definitions import find_python_definitions, python_definition_tool
from plaino.search_tools import ScopedSearch
from plaino.session import ToolObservations, TurnError, TurnRunner
from plaino.store import TurnStore
from plaino.tool_permissions import grant_permission
from plaino.world_tools import GrantSelection, WorldDispatchError, WorldTools


def arguments(raw):
    return {"path": "checks.py", "revision": "sha256:" + hashlib.sha256(raw).hexdigest(),
            "name": "verify", "max_bytes": len(raw), "max_results": 1}


def test_literal_spelling_physical_lines_and_truncation(tmp_path):
    text = ("# π 🐍 def verify():\r\n'\u2028class verify:'\r\nverify()\r\ndef verify_more(): pass\r\n"
            "class Outer:\r\n    def verify(self):\r\n        class verify: pass\r\n"
            "async def \\\r\n    verify(): pass\r\ndef ｖerify(): pass\r\nverify()\r\n")
    raw = text.encode()
    (tmp_path / "checks.py").write_bytes(raw)
    files = ScopedFiles(tmp_path)
    query = arguments(raw)
    literal = ScopedSearch(tmp_path).search_text("verify", 1, len(raw), 1)
    assert literal["results"][0]["start"] == text.index("verify")
    complete = find_python_definitions(files, **dict(query, max_results=3))
    assert complete["status"] == "complete"
    expected = []
    for kind, line in [("def", 6), ("class", 7), ("async def", 9)]:
        lines = text.split("\r\n")
        start = sum(len(value) + 2 for value in lines[:line - 1]) + lines[line - 1].index("verify")
        expected.append({"kind": kind, "name": "verify", "path": "checks.py", "revision": query["revision"],
                         "line": line, "start": start, "end": start + 6})
    assert complete["results"] == expected
    limited = find_python_definitions(files, **dict(query, max_results=2))
    assert limited["status"] == "truncated" and limited["results"] == expected[:2]
    fullwidth = find_python_definitions(files, **dict(query, name="ｖerify"))
    hit, = fullwidth["results"]
    assert hit["line"] == 10 and fullwidth["status"] == "complete"
    selected = files.read_file(hit["path"], hit["revision"], hit["start"], hit["end"], 8)
    assert selected["text"] == "ｖerify"
    assert find_python_definitions(files, **dict(query, name="Verify"))["results"] == []
    short = find_python_definitions(files, **dict(query, max_bytes=len(raw) - 1))
    assert short["error"]["code"] == "read_too_large"


def test_admission_and_pinned_read_failures_are_not_empty_results(tmp_path):
    raw = b"def verify(): pass\n"
    path = tmp_path / "checks.py"
    query = arguments(raw)
    files = ScopedFiles(tmp_path)
    for invalid in ({"max_results": True}, {"max_bytes": 0}, {"max_bytes": 1_048_577},
                    {"max_results": 1001}, {"path": "checks.txt"}, {"revision": "latest"},
                    {"name": "class"}, {"name": "a.b"}):
        result = find_python_definitions(files, **(query | invalid))
        assert result["error"]["code"] == "invalid_arguments"
    assert find_python_definitions(files, **query)["error"]["code"] == "not_found"
    assert find_python_definitions(files, **dict(query, path="../checks.py"))["error"]["code"] == "invalid_path"
    path.write_bytes(raw)
    restricted = ScopedFiles(tmp_path, max_read_bytes=len(raw) - 1)
    assert find_python_definitions(restricted, **query)["error"]["code"] == "read_too_large"

    class ChangedAfterInspection(ScopedFiles):
        def inspect_file(self, path):
            inspected = super().inspect_file(path)
            (tmp_path / path).write_bytes(raw.replace(b"pass", b"True"))
            return inspected

    assert find_python_definitions(ChangedAfterInspection(tmp_path), **query)["error"]["code"] == "stale_revision"
    invalid_module = raw + raw + b"if :\n"
    path.write_bytes(invalid_module)
    failure = find_python_definitions(files, **arguments(invalid_module))
    assert failure["error"]["code"] == "invalid_python" and "results" not in failure


class ObservedFiles(ScopedFiles):
    def __init__(self, root, **limits):
        super().__init__(root, **limits)
        self.access = []

    def inspect_file(self, path):
        self.access.append(("inspect", path))
        return super().inspect_file(path)

    def read_file(self, path, revision, start, end, max_bytes):
        self.access.append(("read", path, revision, start, end, max_bytes))
        return super().read_file(path, revision, start, end, max_bytes)


def world(files, store, grants):
    tool = python_definition_tool(files, binding="project-v1")
    return WorldTools(session_id="release", store=store, grants=grants, tools=[tool],
                      select_grant=lambda call: GrantSelection("find-verify", 1),
                      observations=ToolObservations(), clock=lambda: 110)


def authorize_lookup(tools, query):
    proposal = tools.proposal("find_python_definitions", query)
    tools.grants.create(grant_permission(proposal, source="user", user_event_id="review-1",
                                         grant_id="find-verify", now=100, expires_at=200, one_use=True))


def lookup(query, call_id="lookup-1"):
    return {"type": "function_call", "name": "find_python_definitions", "call_id": call_id,
            "arguments": json.dumps(query)}


@pytest.mark.parametrize("path", ["../checks.py", "./checks.py", "/checks.py", "C:/checks.py",
                                  "pkg//checks.py", "pkg\\checks.py", "aux.py"])
def test_malformed_path_refused_before_grant_selection(tmp_path, path):
    raw = b"def verify(): pass\n"
    (tmp_path / "checks.py").write_bytes(raw)
    files = ObservedFiles(tmp_path)
    query = arguments(raw) | {"path": path}
    call = lookup(query)
    selections = []

    def select_grant(proposal):
        selections.append(proposal)
        return GrantSelection("find-verify", 1)

    grants = GrantStore(tmp_path / "grants.sqlite")
    with TurnStore(tmp_path / "turns.sqlite") as store:
        store.create_session("release")
        tool = python_definition_tool(files, binding="project-v1")
        tools = WorldTools(session_id="release", store=store, grants=grants, tools=[tool],
                           select_grant=select_grant, observations=ToolObservations(), clock=lambda: 110)
        authorize_lookup(tools, query)
        store.begin_turn("release", "review", {})
        store.record_attempt("review", "attempt", call)
        result = tools.dispatch(call)
        store.record_observation("review", "attempt", result)
        assert json.loads(result["output"])["error"]["code"] == "invalid_path"
    assert selections == [] and files.access == []
    grants = GrantStore(tmp_path / "grants.sqlite", read_only=True)
    assert grants.get("find-verify").revision == 1
    assert grants.get_receipt("attempt", "lookup-1") is None
    with TurnStore(tmp_path / "turns.sqlite", read_only=True) as store:
        assert not any(event["data"].get("type") == "world_admission" for event in store.events("release"))


@pytest.mark.parametrize("extra_bytes", [0, 1])
def test_read_budget_obeys_scope_ceiling_before_grant_selection(tmp_path, extra_bytes):
    raw = b"def verify(): pass\n"
    path = tmp_path / "checks.py"
    path.write_bytes(raw)
    files = ObservedFiles(tmp_path, max_read_bytes=len(raw))
    query = arguments(raw) | {"max_bytes": len(raw) + extra_bytes}
    call = lookup(query)
    selections = []

    def select_grant(proposal):
        assert files.access == []
        selections.append(proposal["call_id"])
        return GrantSelection("find-verify", 1)

    grants = GrantStore(tmp_path / "grants.sqlite")
    with TurnStore(tmp_path / "turns.sqlite") as store:
        store.create_session("release")
        tool = python_definition_tool(files, binding="project-v1")
        tools = WorldTools(session_id="release", store=store, grants=grants, tools=[tool],
                           select_grant=select_grant, observations=ToolObservations(), clock=lambda: 110)
        authorize_lookup(tools, query)
        store.begin_turn("release", "review", {})
        store.record_attempt("review", "attempt", call)
        result = tools.dispatch(call)
        store.record_observation("review", "attempt", result)
        output = json.loads(result["output"])
    grants = GrantStore(tmp_path / "grants.sqlite", read_only=True)
    receipt = grants.get_receipt("attempt", "lookup-1")
    with TurnStore(tmp_path / "turns.sqlite", read_only=True) as store:
        admissions = [event["effect_id"] for event in store.events("release")
                      if event["type"] == "attempt" and event["data"].get("type") == "world_admission"]
    if extra_bytes:
        assert output["error"]["code"] == "read_too_large"
        assert selections == [] and files.access == []
        assert grants.get("find-verify").revision == 1 and receipt is None
        assert admissions == []
    else:
        assert output["status"] == "complete"
        assert output["results"] == [{"path": "checks.py", "revision": query["revision"],
                                       "name": "verify", "kind": "def", "line": 1, "start": 4, "end": 10}]
        assert selections == ["lookup-1"]
        assert files.access == [("inspect", "checks.py"),
                                ("read", "checks.py", query["revision"], 0, len(raw), len(raw))]
        assert grants.get("find-verify").revision == receipt.revision == 2
        assert receipt.grant.grant_id == "find-verify" and receipt.call_id == "lookup-1"
        assert admissions == ["attempt:world-admission"]
    assert path.read_bytes() == raw
    assert f"max_bytes <= {len(raw)}" in tool.description
    assert tool.parameters["properties"]["max_bytes"]["description"] == f"Positive integer <= {len(raw)}."


def test_exact_grant_precedes_all_file_access_and_cannot_refresh_pin(tmp_path):
    raw = b"def verify(): pass\n"
    query = arguments(raw)
    path = tmp_path / "checks.py"
    path.write_bytes(raw)
    (tmp_path / "other.py").write_bytes(raw)
    files = ObservedFiles(tmp_path)
    grants = GrantStore(tmp_path / "grants.sqlite")
    with TurnStore(tmp_path / "turns.sqlite") as store:
        store.create_session("release")
        tools = world(files, store, grants)
        authorize_lookup(tools, query)
        store.begin_turn("release", "review", {})

        def dispatch(call):
            store.record_attempt("review", call["call_id"], call)
            result = tools.dispatch(call)
            store.record_observation("review", call["call_id"], result)
            return json.loads(result["output"])

        for field, value in [("name", "other"), ("path", "other.py")]:
            refused = dispatch(lookup(query | {field: value}, field))
            assert refused["error"]["code"] == "scope_mismatch"
        assert files.access == [] and grants.get("find-verify").revision == 1
        changed = raw.replace(b"pass", b"True")
        path.write_bytes(changed)
        assert dispatch(lookup(query))["error"]["code"] == "stale_revision"
        assert files.access == [("inspect", "checks.py")] and path.read_bytes() == changed
        assert grants.get("find-verify").revision == 2


def test_lost_lookup_acknowledgement_is_fenced_on_reopen(tmp_path):
    raw = "# π\r\ndef verify(): pass\r\n".encode()
    (tmp_path / "checks.py").write_bytes(raw)
    files = ObservedFiles(tmp_path)
    query = arguments(raw)
    call = lookup(query)
    with TurnStore(tmp_path / "turns.sqlite") as store:
        store.create_session("release")
        tools = world(files, store, GrantStore(tmp_path / "grants.sqlite"))
        authorize_lookup(tools, query)
        store.begin_turn("release", "review", {})
        store.record_attempt("review", "attempt", call)
        assert json.loads(tools.dispatch(call)["output"])["results"][0]["line"] == 2

    with TurnStore(tmp_path / "turns.sqlite") as store:
        tools = world(files, store, GrantStore(tmp_path / "grants.sqlite"))
        assert tools.grants.get_receipt("attempt", "lookup-1").revision == 2
        turn, = store.recover("release")
        unknown, = [effect for effect in turn["effects"] if effect["status"] == "unknown"]
        assert unknown["tool_call"] == call
        with pytest.raises(WorldDispatchError, match="needs_reconciliation"):
            tools.dispatch(call)

        class UnrequestedModel:
            def create(self, request):
                pytest.fail("a pending lookup must fence a new request")

        runner = TurnRunner(UnrequestedModel(), tools, store, tool_observations=tools.observations)
        with pytest.raises(TurnError) as blocked:
            runner.run("release", "Continue")
        assert blocked.value.code == "needs_reconciliation"
        assert not any(event["type"] == "published" for event in store.events("release"))
    assert files.access == [("inspect", "checks.py"),
                            ("read", "checks.py", query["revision"], 0, len(raw.decode()), len(raw))]


_INSTALLED_HOST = '''
import json
from pathlib import Path
import sys

target = Path(sys.argv[1])
sys.path.insert(0, str(target))
import plaino.python_definitions as definitions
assert "plaino.world_tools" not in sys.modules and "plaino.tools" not in sys.modules
from plaino.file_tools import ScopedFiles
from plaino.grant_store import GrantStore
from plaino.responses import ResponsesClient
from plaino.search_tools import ScopedSearch
from plaino.session import ToolObservations, TurnRunner
from plaino.store import TurnStore
from plaino.tool_permissions import grant_permission
from plaino.world_tools import GrantSelection, WorldTools

assert Path(definitions.__file__).resolve().is_relative_to(target)
assert not Path.cwd().is_relative_to(sys.argv[2])
discovery = ScopedSearch("project").discover_files("checks", 10, 4096, 2, include=["*.py"])
candidate, = discovery["results"]
assert candidate["path"] == "checks.py" and not candidate["content_inspected"]
files = ScopedFiles("project")
source = files.inspect_file(candidate["path"])["source"]
query = {"path": source["path"], "revision": source["revision"], "name": "verify",
         "max_bytes": source["bytes"], "max_results": 1}
tool = definitions.python_definition_tool(files, binding="project-v1")
observations = ToolObservations()
grants = GrantStore(".state/definition-grants.sqlite")
with TurnStore(".state/definitions.sqlite") as store:
    store.create_session("release")
    tools = WorldTools(session_id="release", store=store, grants=grants, tools=[tool],
                       select_grant=lambda call: GrantSelection("find-verify", 1),
                       observations=observations, clock=lambda: 110)
    proposal = tools.proposal(tool.name, query)
    grants.create(grant_permission(proposal, source="user", user_event_id="review-1",
                                   grant_id="find-verify", now=100, expires_at=200, one_use=True))
    client = ResponsesClient(sys.argv[3], timeout=5)
    runner = TurnRunner(client, tools, store, tool_observations=observations)
    result = runner.run("release", "Where is verify defined in checks.py?", model="loopback")
    assert [event["phase"] for event in observations.events()] == ["attempted", "completed"]

grants = GrantStore(".state/definition-grants.sqlite", read_only=True)
receipt, = grants.list_receipts("release", max_receipts=1, max_bytes=4096)
assert receipt.call_id == "lookup-1" and receipt.grant.grant_id == "find-verify"
with TurnStore(".state/definitions.sqlite", read_only=True) as store:
    events = store.events("release")
    publication, = [event for event in events if event["type"] == "published"]
    attempt, observation = [event for event in events if event["effect_id"] == receipt.attempt_id]
    assert attempt["turn_id"] == observation["turn_id"] == publication["turn_id"] == result.turn_id
    assert attempt["data"]["call_id"] == observation["data"]["call_id"] == receipt.call_id
    assert json.loads(attempt["data"]["arguments"]) == query
    hit, = json.loads(observation["data"]["output"])["results"]
    evidence = files.read_file(hit["path"], hit["revision"], hit["start"], hit["end"], 6)
    assert evidence["text"] == "verify" and evidence["source"] == source
    assert not Path("sentinel").exists()
    print(publication["data"]["messages"][-1]["content"])
'''


def test_installed_granted_definition_search(tmp_path):
    root = Path(__file__).resolve().parents[1]
    wheels, target = tmp_path / "wheels", tmp_path / "installed"
    wheels.mkdir()
    pip = [sys.executable, "-B", "-I", "-m", "pip"]
    flags = ["--no-index", "--no-cache-dir", "--no-deps"]
    subprocess.run([*pip, "wheel", *flags, "--no-build-isolation", "--wheel-dir", wheels, root],
                   check=True, cwd=tmp_path, timeout=90)
    wheel, = wheels.glob("*.whl")
    subprocess.run([*pip, "install", *flags, "--target", target, wheel],
                   check=True, cwd=tmp_path, timeout=90)
    project = tmp_path / "project"
    project.mkdir()
    (tmp_path / ".state").mkdir()
    text = ("# verify π\r\nfrom pathlib import Path; Path('sentinel').write_text('ran')\r\n"
            "@staticmethod\r\nasync def verify():\r\n    return True\r\n")
    raw = text.encode()
    (project / "checks.py").write_bytes(raw)
    (project / "checks.txt").write_bytes(b"verify")
    query = arguments(raw)
    requests = []

    class Provider(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, payload))
            if len(requests) == 1:
                output = [lookup(query)]
            else:
                hit, = json.loads(payload["input"][0]["output"])["results"]
                answer = f"{hit['name']} is defined at {hit['path']}:{hit['line']}"
                output = [{"type": "message", "role": "assistant",
                           "content": [{"type": "output_text", "text": answer}]}]
            body = json.dumps({"id": f"response-{len(requests)}", "status": "completed", "output": output}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with HTTPServer(("127.0.0.1", 0), Provider) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            base = f"http://127.0.0.1:{server.server_port}/definitions/v1"
            host = subprocess.run([sys.executable, "-B", "-I", "-S", "-W", "error", "-", target, root, base],
                                  input=_INSTALLED_HOST, cwd=tmp_path, text=True, capture_output=True, timeout=30)
        finally:
            server.shutdown()
            thread.join()
    assert host.returncode == 0, host.stdout + host.stderr
    assert host.stdout.strip() == "verify is defined at checks.py:4"
    print(host.stdout, end="")
    assert [path for path, _ in requests] == ["/definitions/v1/responses"] * 2
    first, second = [payload for _, payload in requests]
    assert [tool["name"] for tool in first["tools"]] == ["find_python_definitions"]
    assert second["previous_response_id"] == "response-1"
    continuation, = second["input"]
    assert continuation["type"] == "function_call_output" and continuation["call_id"] == "lookup-1"
    result = json.loads(continuation["output"])
    start = text.index("verify()")
    assert result["status"] == "complete"
    assert result["results"] == [{"name": "verify", "path": "checks.py", "revision": query["revision"],
                                  "line": 4, "kind": "async def", "start": start, "end": start + 6}]
    assert (project / "checks.py").read_bytes() == raw
    assert not (tmp_path / "sentinel").exists() and not (project / "sentinel").exists()
    with closing(sqlite3.connect(tmp_path / ".state/definitions.sqlite")) as turns:
        assert turns.execute("SELECT count(*) FROM events "
                             "WHERE kind='published' AND session_id='release'").fetchone() == (1,)
    with closing(sqlite3.connect(tmp_path / ".state/definition-grants.sqlite")) as grants:
        assert grants.execute("SELECT count(*) FROM plaino_grant_receipts "
                              "WHERE grant_id='find-verify' AND call_id='lookup-1'").fetchone() == (1,)
