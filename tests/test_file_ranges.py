"""Pinned file selections through direct reads and installed, granted SSE turns."""

from contextlib import closing
import hashlib
import inspect
import json
import sqlite3
import subprocess
import sys

import pytest

from plaino.file_tools import ScopedFiles, file_ranges_world_tool, register_file_tools
from plaino.tools import ToolRegistry
from plaino.world_tools import WorldPreconditionError
from test_cli import installed_cli, provider as responses_server, sse_reply, sse_wire
from test_streaming_store import events, tool_call, tool_stream


RAW = b"3.13\nPRIVATE\n3.14\n"
REVISION = "sha256:" + hashlib.sha256(RAW).hexdigest()
PAIR = [{"start": 13, "end": 17}, {"start": 0, "end": 4}]


def test_argument_validation_is_pure_and_registration_remains_explicit(tmp_path, monkeypatch):
    registry = ToolRegistry()
    files = register_file_tools(registry, allowed_root=tmp_path, max_read_bytes=8)

    def forbidden(*args):
        pytest.fail("preflight or rejected arguments accessed the source")

    monkeypatch.setattr(files, "_snapshot", forbidden)
    tool = file_ranges_world_tool(files, binding="review-files")
    assert [spec["name"] for spec in registry.specifications()] == ["inspect_file", "read_file"]
    assert (tool.name, tool.effect, tool.binding) == ("read_ranges", "read", "review-files")
    valid = dict(path="version.txt", revision=REVISION, ranges=PAIR, max_bytes=8)
    assert tool.preflight(**valid) is None
    for changes, code in [
        ({"path": "../version.txt"}, "invalid_path"),
        ({"revision": "not-pinned"}, "invalid_arguments"),
        ({"ranges": []}, "invalid_arguments"),
        ({"ranges": tuple(PAIR)}, "invalid_arguments"),
        ({"ranges": [PAIR[0]] * 65}, "invalid_arguments"),
        ({"ranges": [PAIR[0], {"start": 1}]}, "invalid_arguments"),
        ({"ranges": [{**PAIR[0], "extra": 0}]}, "invalid_arguments"),
        ({"ranges": [{"start": True, "end": 2}]}, "invalid_arguments"),
        ({"ranges": [{"start": 0, "end": 1.0}]}, "invalid_arguments"),
        ({"ranges": [{"start": -1, "end": 0}]}, "invalid_arguments"),
        ({"ranges": [{"start": 4, "end": 3}]}, "invalid_range"),
        ({"max_bytes": True}, "invalid_arguments"),
        ({"max_bytes": 9}, "read_too_large"),
    ]:
        arguments = {**valid, **changes}
        with pytest.raises(WorldPreconditionError) as refused:
            tool.preflight(**arguments)
        assert refused.value.code == code
        result = files.read_ranges(**arguments)
        assert result.keys() == {"error"} and result["error"]["code"] == code


def test_entire_source_must_be_bounded_and_decodable(tmp_path):
    files = ScopedFiles(tmp_path, max_source_bytes=3)
    for raw, code in [(b"a\xffb", "invalid_encoding"), (b"axxb", "source_too_large")]:
        (tmp_path / "test.txt").write_bytes(raw)
        revision = "sha256:" + hashlib.sha256(raw).hexdigest()
        result = files.read_ranges("test.txt", revision, [{"start": 0, "end": 1}], 1)
        assert result.keys() == {"error"} and result["error"]["code"] == code


def check_direct_reads(root, approved):
    import hashlib
    from plaino.cancellation import CancellationRequested, CancellationToken
    from plaino.file_tools import ScopedFiles

    snapshots = []
    token = CancellationToken()

    class CountedFiles(ScopedFiles):
        def _snapshot(self, parts):
            snapshots.append(parts)
            return super()._snapshot(parts)

    files = CountedFiles(root, max_read_bytes=12, cancellation=token)
    result = files.read_ranges(**approved)
    assert result["ranges"] == [{"start": 13, "end": 17, "text": "3.14", "selected_bytes": 4},
                                {"start": 0, "end": 4, "text": "3.13", "selected_bytes": 4}]
    assert result["selected_bytes"] == 8 and snapshots == [("version.txt",)]
    for changes, code in [({"max_bytes": 7}, "read_too_large"),
                          ({"ranges": [approved["ranges"][0], {"start": 18, "end": 19}]}, "invalid_range"),
                          ({"revision": "sha256:" + "0" * 64}, "stale_revision")]:
        snapshots.clear()
        result = files.read_ranges(**{**approved, **changes})
        assert result.keys() == {"error"} and result["error"]["code"] == code
        assert snapshots == [("version.txt",)]

    raw = "\u00e9\U0001f680\n".encode("utf-8")
    (root / "unicode.txt").write_bytes(raw)
    revision = "sha256:" + hashlib.sha256(raw).hexdigest()
    first = {"start": 0, "end": 1}
    both = {"start": 0, "end": 2}
    empty = {"start": 3, "end": 3}
    ranges = [first, empty, both, first]
    snapshots.clear()
    result = files.read_ranges("unicode.txt", revision, ranges, 10)
    assert snapshots == [("unicode.txt",)] and result["selected_bytes"] == 10
    assert result["ranges"] == [{**first, "text": "\u00e9", "selected_bytes": 2},
                                {**empty, "text": "", "selected_bytes": 0},
                                {**both, "text": "\u00e9\U0001f680", "selected_bytes": 6},
                                {**first, "text": "\u00e9", "selected_bytes": 2}]
    failed = files.read_ranges("unicode.txt", revision, ranges, 9)
    assert failed.keys() == {"error"} and failed["error"]["code"] == "read_too_large"
    assert files.read_ranges("unicode.txt", revision, [empty] * 64, 0)["ranges"] == [
        {**empty, "text": "", "selected_bytes": 0}] * 64
    token.request("cancel selection")
    try:
        files.read_ranges(**approved)
    except CancellationRequested as error:
        assert error.reason == "cancel selection"
    else:
        raise AssertionError("cancelled batch returned evidence")


def installed_range_host():
    import hashlib
    import json
    from pathlib import Path
    import sys

    target, base, route = sys.argv[1:]
    sys.path.insert(0, target)
    import plaino.file_tools
    from plaino.file_tools import ScopedFiles, file_ranges_world_tool
    from plaino.grant_store import GrantStore
    from plaino.responses import ResponsesClient
    from plaino.search_tools import ScopedSearch
    from plaino.session import ToolObservations
    from plaino.store import TurnStore
    from plaino.streaming_store import DurableStreamingTurnRunner
    from plaino.tool_permissions import grant_permission
    from plaino.world_tools import GrantSelection, WorldTools

    assert Path(plaino.file_tools.__file__).resolve().is_relative_to(target)
    root = Path.cwd()
    note = root / "version.txt"
    revision = "sha256:" + hashlib.sha256(note.read_bytes()).hexdigest()
    search = ScopedSearch(root)
    ranges = []
    for query in ("3.14", "3.13"):
        found = search.search_text(query, 1, 18, 2, include=[note.name])
        assert found["status"] == "complete"
        hit, = found["results"]
        assert hit["source"]["revision"] == revision and hit["source"]["path"] == note.name
        assert hit["text"] == query
        ranges.append({"start": hit["start"], "end": hit["end"]})
    assert ranges == [{"start": 13, "end": 17}, {"start": 0, "end": 4}]
    approved = dict(path=note.name, revision=revision, ranges=ranges, max_bytes=8)
    if route == "ranges":
        check_direct_reads(root, approved)

    state = root / (route + ".sqlite")
    snapshots = []
    selections = []

    class ObservedFiles(ScopedFiles):
        def _snapshot(self, parts):
            snapshots.append(parts)
            assert GrantStore(state, read_only=True).get("approval").grant.consumed_at == 110
            with TurnStore(state, read_only=True) as journal:
                pending, = journal.recover("review")
                admission, = [effect for effect in pending["effects"]
                              if effect["tool_call"]["type"] == "world_admission"]
                assert admission["status"] == "observed" and journal.messages("review") == []
            return super()._snapshot(parts)

    def select(call):
        assert not snapshots
        selections.append(call["call_id"])
        return GrantSelection("approval", 1)

    files = ObservedFiles(root, max_read_bytes=8)
    tool = file_ranges_world_tool(files, binding="review-root-v1")
    observations = ToolObservations()
    with TurnStore(state) as store:
        store.create_session("review")
        grants = GrantStore(state)
        tools = WorldTools(session_id="review", store=store, grants=grants, tools=[tool],
                           select_grant=select, observations=observations, clock=lambda: 110)
        proposal = tools.proposal("read_ranges", approved)
        grants.create(grant_permission(proposal, source="user", user_event_id="approve-versions",
                                       grant_id="approval", now=100, expires_at=200, one_use=True))
        if route == "stale":
            note.write_bytes(b"9.99\nREPLACE\n9.98\n")
        runner = DurableStreamingTurnRunner(ResponsesClient(base, timeout=5), store,
                                            tools=tools, tool_observations=observations)
        with tools.bind_stream(runner):
            result = runner.run("review", "Compare the versions.", model="fixture")
        published = result.publication

    spent = route in ("ranges", "stale")
    assert snapshots == ([("version.txt",)] if spent else [])
    assert selections == ([] if route == "invalid" else ["read-versions"])
    with TurnStore(state, read_only=True) as reopened:
        turn, = reopened.recover("review")
        assert turn["status"] == "published" and turn["response"] == published
        message, = reopened.messages("review")
        assert message["role"] == "assistant" and json.loads(message["content"]) == published
        dispatch, = [effect for effect in turn["effects"] if effect["tool_call"]["type"] == "function_call"]
        assert dispatch["status"] == "observed" and dispatch["tool_call"]["call_id"] == "read-versions"
        assert dispatch["result"]["dispatch"]["phase"] == "completed"
        admissions = [effect for effect in turn["effects"] if effect["tool_call"]["type"] == "world_admission"]
        grants = GrantStore(state, read_only=True)
        receipt = grants.get_receipt(dispatch["effect_id"], "read-versions")
        current = grants.get("approval")
        if spent:
            assert receipt.grant == current.grant and current.grant.consumed_at == 110
            admission, = admissions
            evidence = admission["result"]["evidence"]
            assert evidence["arguments"] == approved and evidence["binding"] == "review-root-v1"
            assert evidence["claim"]["attempt_id"] == dispatch["effect_id"]
        else:
            assert not admissions and receipt is None
            assert current.revision == 1 and current.grant.consumed_at is None
        answer = turn["response"]["messages"][-1]
        assert answer["role"] == "assistant"
        print(json.dumps({"answer": answer["content"], "output": dispatch["result"]["result"]}))


def exercise_turn(tmp_path, installed_cli, responses_server, route):
    _, target = installed_cli
    base, requests, replies = responses_server
    base = base.removesuffix("/v1") + f"/{route}/v1"
    (tmp_path / "version.txt").write_bytes(RAW)
    windows = PAIR
    if route == "reordered":
        windows = PAIR[::-1]
    elif route == "invalid":
        windows = [PAIR[0], {"start": 3, "end": 1}]
    arguments = dict(path="version.txt", revision=REVISION, ranges=windows, max_bytes=8)
    call = tool_call("read-versions", "read_ranges", json.dumps(arguments))
    answer = "Selected 3.14 and 3.13." if route == "ranges" else "No selection."
    replies.append(sse_reply(sse_wire(tool_stream(call))))
    replies.append(sse_reply(sse_wire(events("review-answer", answer))))
    probe = inspect.getsource(check_direct_reads) + inspect.getsource(installed_range_host) + "\ninstalled_range_host()"
    run = subprocess.run([sys.executable, "-I", "-S", "-B", "-W", "error", "-c", probe, str(target), base, route],
                         cwd=tmp_path, capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert run.returncode == 0 and not run.stderr, run.stdout + run.stderr
    observed = json.loads(run.stdout)
    assert observed["answer"] == answer
    assert [request["path"] for request in requests] == [f"/{route}/v1/responses"] * 2
    first, continuation = [request["body"] for request in requests]
    assert first["input"] == [{"role": "user", "content": "Compare the versions."}]
    assert "previous_response_id" not in first and continuation["previous_response_id"] == "tool-response"
    assert first["stream"] is continuation["stream"] is True
    specification, = first["tools"]
    assert specification["name"] == "read_ranges" and continuation["tools"] == first["tools"]
    schema = specification["parameters"]
    assert schema["additionalProperties"] is False and set(schema["required"]) == arguments.keys()
    item = schema["properties"]["ranges"]["items"]
    assert item["additionalProperties"] is False and set(item["required"]) == {"start", "end"}
    assert item["properties"] == {"start": {"type": "integer"}, "end": {"type": "integer"}}
    output, = continuation["input"]
    assert output == observed["output"]
    assert output["type"] == "function_call_output" and output["call_id"] == "read-versions"
    for private in ("PRIVATE", "REPLACE", "9.99", "9.98"):
        assert private not in json.dumps([first, continuation])
    with closing(sqlite3.connect(tmp_path / (route + ".sqlite"))) as database:
        count = database.execute("SELECT count(*) FROM plaino_grant_receipts WHERE call_id='read-versions'")
        assert count.fetchone() == (int(route in ("ranges", "stale")),)
        assert database.execute("SELECT count(*) FROM events WHERE kind='published'").fetchone() == (1,)
        assert database.execute("SELECT count(*) FROM turns WHERE session_id='review' "
                                "AND response_json IS NOT NULL").fetchone() == (1,)
    print(observed["answer"])
    return json.loads(output["output"])


def test_installed_granted_search_ranges(tmp_path, installed_cli, responses_server):
    result = exercise_turn(tmp_path, installed_cli, responses_server, "ranges")
    assert result == {
        "kind": "evidence", "selected_bytes": 8,
        "source": {"path": "version.txt", "revision": REVISION, "encoding": "utf-8", "bytes": 18, "characters": 18},
        "ranges": [{"start": 13, "end": 17, "text": "3.14", "selected_bytes": 4},
                   {"start": 0, "end": 4, "text": "3.13", "selected_bytes": 4}],
    }


@pytest.mark.parametrize("route,code", [("reordered", "scope_mismatch"), ("invalid", "invalid_range"),
                                         ("stale", "stale_revision")])
def test_granted_read_refusals(tmp_path, installed_cli, responses_server, route, code):
    result = exercise_turn(tmp_path, installed_cli, responses_server, route)
    assert result.keys() == {"error"} and result["error"]["code"] == code
    if route == "stale":
        assert result["error"] == {"code": "stale_revision",
                                   "message": "Source revision differs; inspect again before selecting text."}
