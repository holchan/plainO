from contextlib import closing, contextmanager
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
from threading import Thread
from unittest.mock import patch

from plaino.cancellation import CancellationRequested, CancellationToken
from plaino.grant_store import GrantStore
from plaino.pinned_search import PinnedSearchProvider
from plaino.responses import ResponsesClient
from plaino.search_tools import ScopedSearch, SearchSources, register_search_tools
from plaino.session import ToolObservations, TurnRunner
from plaino.store import TurnStore
from plaino.tool_permissions import grant_permission
from plaino.tools import ToolRegistry
from plaino.world_tools import GrantSelection, WorldTool, WorldTools


DRAFT = b"Python 3.13\n"
VERSION = b"Python 3.14\n"
LIMITS = {"max_files": 2, "max_bytes": 12, "max_results": 4}


def revision(raw):
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def identity(info):
    return f"{info.st_dev}:{info.st_ino}"


def release_files(directory):
    root = directory / "sources"
    root.mkdir()
    (root / "draft.txt").write_bytes(DRAFT)
    (root / "version.txt").write_bytes(VERSION)
    return root


@contextmanager
def observe_reads():
    paths, chunks = [], []
    read_source, read_bytes = SearchSources.read, os.read

    def source(sources, path):
        paths.append(path)
        return read_source(sources, path)

    def content(descriptor, size):
        data = read_bytes(descriptor, size)
        chunks.append((identity(os.fstat(descriptor)), data))
        return data

    with patch.object(SearchSources, "read", source), patch.object(os, "read", content):
        yield paths, chunks


def test_only_reviewed_bytes_are_spent(tmp_path):
    compare_searches(release_files(tmp_path))


def compare_searches(root):
    arguments = dict(LIMITS, query="Python", expected_revisions={"version.txt": revision(VERSION)})
    with observe_reads() as (_, chunks):
        broad = ScopedSearch(root).search_text(**arguments)
    assert chunks == [(identity((root / "draft.txt").stat()), DRAFT)]
    assert broad["status"] == "truncated" and broad["limits_reached"] == ["max_bytes"]
    assert [hit["source"]["path"] for hit in broad["results"]] == ["draft.txt"]

    with observe_reads() as (paths, chunks):
        outcome = ScopedSearch(root, provider=PinnedSearchProvider()).search_text(**arguments)
    file_id = identity((root / "version.txt").stat())
    assert paths == ["version.txt"] and chunks == [(file_id, VERSION)]
    assert outcome == {
        "kind": "text_search", "status": "complete", "limits_reached": [], "issues": [],
        "entries_considered": 2, "files_considered": 2, "bytes_read": 12,
        "results": [{"start": 0, "end": 6, "text": "Python", "source": {
            "path": "version.txt", "scope": identity(root.stat()), "identity": file_id,
            "bytes": 12, "characters": 12, "revision": revision(VERSION), "encoding": "utf-8",
        }}],
    }


def test_refusals_precede_enumeration(tmp_path):
    search = ScopedSearch(tmp_path, provider=PinnedSearchProvider())
    with patch.object(SearchSources, "paths", side_effect=AssertionError("unexpected traversal")):
        for result in (search.search_text("x", **LIMITS),
                       search.search_text("x", **LIMITS, expected_revisions={}),
                       search.discover_files("x", **LIMITS)):
            assert result["error"]["code"] == "pinned_text_required"


def test_literal_paths_original_unicode_and_aggregate_context(tmp_path):
    first = "\U0001f642A+B\u00e9".encode()
    last = b"a+b"
    (tmp_path / "[ab].txt").write_bytes(first)
    (tmp_path / "a.txt").write_bytes(b"A+B unreviewed")
    (tmp_path / "z.txt").write_bytes(last)
    search = ScopedSearch(tmp_path, provider=PinnedSearchProvider())
    pins = {"z.txt": revision(last), "[ab].txt": revision(first)}
    arguments = dict(query="a+b", max_files=3, max_bytes=12, max_results=2,
                     expected_revisions=pins, context_chars=1, ignore_case=True)
    with observe_reads() as (paths, _):
        result = search.search_text(**arguments, max_context_bytes=12)
    assert paths == ["[ab].txt", "z.txt"]
    assert result["status"] == "complete" and result["bytes_read"] == 12
    assert [(hit["source"]["path"], hit["start"], hit["end"], hit["text"], hit["context"])
            for hit in result["results"]] == [
        ("[ab].txt", 1, 4, "A+B", {"start": 0, "end": 5, "text": first.decode()}),
        ("z.txt", 0, 3, "a+b", {"start": 0, "end": 3, "text": "a+b"}),
    ]
    for limit, value in (("max_context_bytes", 11), ("max_results", 1), ("max_bytes", 11)):
        outcome = search.search_text(**{**arguments, "max_context_bytes": 12, limit: value})
        assert outcome["status"] == "truncated" and outcome["limits_reached"] == [limit]
        assert outcome["results"] == []


def test_changed_pin_withholds_earlier_context(tmp_path):
    check_later_failure(tmp_path, b"hit", b"hit changed", "stale", "stale_revision")


def test_missing_pin_withholds_earlier_context(tmp_path):
    check_later_failure(tmp_path, b"hit", None, "stale", "source_changed")


def test_pinned_binary_is_not_a_successful_skip(tmp_path):
    check_later_failure(tmp_path, b"hit\x00", b"hit\x00", "unavailable", "binary_file")


def check_later_failure(tmp_path, reviewed, later, status, code):
    (tmp_path / "a").write_bytes(b"hit first")
    if later is not None:
        (tmp_path / "b").write_bytes(later)
    pins = {"a": revision(b"hit first"), "b": revision(reviewed)}
    outcome = ScopedSearch(tmp_path, provider=PinnedSearchProvider()).search_text(
        "hit", 2, 32, 4, expected_revisions=pins, context_chars=6, max_context_bytes=32)
    assert outcome["bytes_read"] == 9 + len(later or b"")
    assert outcome["issues"] == [{"path": "b", "code": code}]
    assert outcome["status"] == status and outcome["results"] == []
    assert "hit" not in json.dumps(outcome)


def test_cutoff_does_not_prove_absence_or_publish_a_prefix(tmp_path):
    for name in ("a", "b", "c"):
        (tmp_path / name).write_bytes(b"hit")
    pins = {name: revision(b"hit") for name in ("a", "c")}
    outcome = ScopedSearch(tmp_path, provider=PinnedSearchProvider()).search_text(
        "hit", **LIMITS, expected_revisions=pins)
    assert outcome["files_considered"] == 2 and outcome["bytes_read"] == 3
    assert outcome["status"] == "truncated" and outcome["limits_reached"] == ["max_files"]
    assert outcome["issues"] == [] and outcome["results"] == []


def test_cancellation_during_first_snapshot_stops_the_search(tmp_path):
    import pytest

    token = CancellationToken()
    search = ScopedSearch(tmp_path, provider=PinnedSearchProvider(), cancellation=token)
    pins = {name: revision(b"hit") for name in ("a", "b")}
    for name in pins:
        (tmp_path / name).write_bytes(b"hit")
    read = os.read

    def cancel(descriptor, size):
        data = read(descriptor, size)
        token.request("stop search")
        return data

    with patch.object(os, "read", cancel), observe_reads() as (paths, _):
        with pytest.raises(CancellationRequested, match="stop search"):
            search.search_text("hit", **LIMITS, expected_revisions=pins)
    assert paths == ["a"]


def reviewed_arguments():
    return {**LIMITS, "query": "Python", "expected_revisions": {"version.txt": revision(VERSION)},
            "context_chars": 6, "max_context_bytes": 12}


def approve_search(root, database, store):
    registry = ToolRegistry()
    search = register_search_tools(registry, allowed_root=root, provider=PinnedSearchProvider())
    spec, = [item for item in registry.specifications() if item["name"] == "search_text"]
    selected = WorldTool(spec["name"], spec["description"], spec["parameters"],
                         "read", f"pinned-text-v1:{root.resolve()}:{identity(root.stat())}",
                         lambda **values: None, search.search_text)
    grants = GrantStore(database)
    store.create_session("release")
    observations = ToolObservations()
    world = WorldTools(session_id="release", store=store, grants=grants, tools=[selected],
                       select_grant=lambda call: GrantSelection("release-search", 1),
                       observations=observations, clock=lambda: 110)
    assert world.specifications() == [spec]
    grants.create(grant_permission(
        world.proposal("search_text", reviewed_arguments()), source="user", user_event_id="review",
        grant_id="release-search", now=100, expires_at=160, one_use=True))
    return world, observations


def search_call(arguments):
    return {"type": "function_call", "name": "search_text", "call_id": "find-1",
            "arguments": json.dumps(arguments)}


def dispatch_reviewed(store, world, arguments):
    call = search_call(arguments)
    store.begin_turn("release", "turn", {"model": "fixture"})
    store.record_attempt("turn", "attempt", call)
    output = world.dispatch(call)
    store.record_observation("turn", "attempt", output)
    return json.loads(output["output"])


def test_changed_selection_does_not_spend_the_grant_or_read(tmp_path):
    root = release_files(tmp_path)
    database = tmp_path / "search.sqlite"
    with TurnStore(database) as store, observe_reads() as (paths, chunks):
        world, _ = approve_search(root, database, store)
        arguments = reviewed_arguments()
        arguments["expected_revisions"] = {"draft.txt": revision(DRAFT)}
        outcome = dispatch_reviewed(store, world, arguments)
    assert outcome["error"]["code"] == "scope_mismatch"
    assert paths == chunks == []
    grants = GrantStore(database, read_only=True)
    assert grants.get_receipt("attempt", "find-1") is None
    assert grants.get("release-search").revision == 1


def test_spent_grant_does_not_attest_to_a_match_after_an_edit(tmp_path):
    root = release_files(tmp_path)
    database = tmp_path / "search.sqlite"
    with TurnStore(database) as store, observe_reads() as (paths, chunks):
        world, _ = approve_search(root, database, store)
        (root / "version.txt").write_bytes(b"Python 3.15\n")
        outcome = dispatch_reviewed(store, world, reviewed_arguments())
        edit = {"type": "function_call", "name": "apply_edit", "call_id": "edit-1",
                "arguments": json.dumps({
                    "operation_id": "change", "path": "version.txt",
                    "identity": identity((root / "version.txt").stat()), "revision": revision(b"Python 3.15\n"),
                    "edits": [{"start": 7, "end": 11, "expected": "3.15", "replacement": "3.14"}],
                })}
        store.record_attempt("turn", "edit", edit)
        refused = world.dispatch(edit)
        store.record_observation("turn", "edit", refused)
    assert json.loads(refused["output"])["error"]["code"] == "unknown_tool"
    assert (root / "version.txt").read_bytes() == b"Python 3.15\n"
    assert paths == ["version.txt"]
    assert chunks == [(identity((root / "version.txt").stat()), b"Python 3.15\n")]
    assert outcome["status"] == "stale" and outcome["results"] == []
    assert outcome["issues"] == [{"path": "version.txt", "code": "stale_revision"}]
    assert "Python" not in json.dumps(outcome)
    grants = GrantStore(database, read_only=True)
    assert grants.get_receipt("edit", "edit-1") is None
    receipt = grants.get_receipt("attempt", "find-1")
    assert receipt.grant.consumed_at == 110


@contextmanager
def release_peer():
    requests = []

    class Peer(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, body))
            if len(requests) == 1:
                response = {"id": "lookup", "status": "completed",
                            "output": [search_call(reviewed_arguments())]}
            elif len(requests) == 2:
                item, = body["input"]
                outcome = json.loads(item["output"])
                hit, = outcome["results"]
                if (item["call_id"] != "find-1" or outcome["status"] != "complete"
                        or hit["context"]["text"] != "Python 3.14\n"
                        or hit["source"]["revision"] != revision(VERSION)
                        or hit["source"]["path"] != "version.txt"):
                    self.send_error(422, "Missing reviewed evidence")
                    return
                response = {"id": "answer", "status": "completed", "output": [{
                    "type": "message", "role": "assistant",
                    "content": [{"type": "output_text", "text": "Verified 3.14."}],
                }]}
            else:
                self.send_error(409, "Unexpected continuation")
                return
            raw = json.dumps(response).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    with HTTPServer(("127.0.0.1", 0), Peer) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/pinned/v1", requests
        finally:
            server.shutdown()
            thread.join()


def run_release_host(directory):
    root = release_files(directory)
    compare_searches(root)
    database = directory / "search.sqlite"
    prompt = "Verify the reviewed Python version."
    with TurnStore(database) as store, release_peer() as (base, requests):
        with observe_reads() as (paths, chunks):
            world, observations = approve_search(root, database, store)
            runner = TurnRunner(ResponsesClient(base, timeout=5), world, store,
                                tool_observations=observations)
            result = runner.run("release", prompt, model="loopback")
    assert paths == ["version.txt"]
    assert chunks == [(identity((root / "version.txt").stat()), VERSION)]
    first, second = requests
    assert first[0] == second[0] == "/pinned/v1/responses"
    common = {"model": "loopback", "stream": False, "tools": world.specifications()}
    assert first[1] == {**common, "input": [{"role": "user", "content": prompt}]}
    output, = second[1]["input"]
    assert second[1] == {**common, "previous_response_id": "lookup", "input": [output]}
    assert output == {"type": "function_call_output", "call_id": "find-1", "output": output["output"]}
    assert "draft.txt" not in json.dumps(requests) and "3.13" not in json.dumps(requests)
    outcome = json.loads(output["output"])
    hit, = outcome["results"]
    assert outcome["bytes_read"] == 12 and outcome["status"] == "complete"
    assert hit["source"]["revision"] == revision(VERSION)
    assert (hit["source"]["path"], hit["start"], hit["end"], hit["text"]) == ("version.txt", 0, 6, "Python")
    assert hit["context"] == {"start": 0, "end": 12, "text": "Python 3.14\n"}
    assert result.response_ids == ("lookup", "answer")
    assert result.messages == ({"role": "user", "content": prompt},
                               {"role": "assistant", "content": "Verified 3.14."})
    with TurnStore(database, read_only=True) as reopened:
        turn, = reopened.recover("release")
        assert turn["status"] == "published"
        effect, = [entry for entry in turn["effects"] if entry["call_id"] == "find-1"]
        assert effect["tool_call"] == search_call(reviewed_arguments())
        assert effect["result"] == output
    receipt = GrantStore(database, read_only=True).get_receipt(effect["effect_id"], "find-1")
    assert receipt.grant.grant_id == "release-search" and receipt.grant.consumed_at == 110
    print(f"{hit['source']['path']} [{hit['start']}:{hit['end']}] {hit['text']}; bytes_read={outcome['bytes_read']}")
    print(result.messages[1]["content"])


def test_exact_set_search_in_authorized_turn(tmp_path):
    repository = Path(__file__).resolve().parents[1]
    assert not tmp_path.resolve().is_relative_to(repository)

    def run(*arguments):
        subprocess.run([sys.executable, "-I", "-B", *arguments], check=True, cwd=tmp_path, timeout=60)

    run("-m", "pip", "wheel", "--no-index", "--no-deps", "--no-build-isolation", "--no-cache-dir",
        "--wheel-dir", "wheels", repository)
    wheel, = (tmp_path / "wheels").glob("*.whl")
    run("-m", "pip", "install", "--no-cache-dir", "--no-index", "--no-deps", "--target", "installed", wheel)
    shutil.copyfile(__file__, tmp_path / "host.py")
    run("-S", "-W", "error", "-c", """
import sys
from pathlib import Path
target = Path('installed').resolve()
sys.path[:0] = [str(target), str(Path.cwd())]
import plaino.pinned_search, plaino.world_tools
from host import run_release_host
for module in (plaino.pinned_search, plaino.world_tools):
    assert Path(module.__file__).resolve().is_relative_to(target)
run_release_host(Path.cwd())
""")
    with closing(sqlite3.connect((tmp_path / "search.sqlite").as_uri() + "?mode=ro", uri=True)) as database:
        assert database.execute("SELECT grant_id, call_id FROM plaino_grant_receipts").fetchall() == [
            ("release-search", "find-1")]
        assert database.execute("SELECT session_id, json_extract(response_json, '$.messages[1].content') "
                                "FROM turns").fetchall() == [("release", "Verified 3.14.")]
        assert database.execute("SELECT count(*) FROM events WHERE kind='published'").fetchone() == (1,)
        assert database.execute("SELECT json_extract(json_extract(result_json, '$.output'), "
                                "'$.results[0].source.path') FROM effects WHERE call_id='find-1'").fetchall() == [
            ("version.txt",)]
