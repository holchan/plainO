"""Historical file reads through real world admission, SQLite and loopback HTTP."""

from contextlib import closing
from dataclasses import asdict, replace
from hashlib import sha256
import inspect
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from unittest.mock import patch

import pytest

from plaino.context import Source
from plaino.evidence_store import EvidenceStore, ScopeDeniedError
from plaino.file_memory import FileSelection, acquire_files, archived_line_world_tool
from plaino.file_tools import ScopedFiles
from plaino.grant_store import GrantStore
from plaino.responses import ResponsesClient
from plaino.session import ToolObservations, TurnError, TurnRunner
from plaino.store import TurnStore
from plaino.tool_permissions import grant_permission
from plaino.world_tools import GrantSelection, WorldTool, WorldTools
from test_cli import installed_cli
from test_streaming_store import events, provider, tool_call, tool_stream, wire


ORIGINAL = b"Python draft only.\n\nUse Python 3.13"
PIN = Source("old", "release.txt", "sha256:" + sha256(ORIGINAL).hexdigest(), "tool")
ARGUMENTS = {"source": asdict(PIN), "start_line": 3, "end_line": 3, "max_bytes": 15}
EXPECTED = {
    "kind": "historical_evidence", "source": asdict(PIN), "start": 20, "end": 35,
    "start_line": 3, "end_line": 3, "selected_bytes": 15, "text": "Use Python 3.13",
}


def capture(root, raw):
    (root / PIN.key).write_bytes(raw)
    archive = EvidenceStore(root / "archive.sqlite", allowed_scopes=["old"])
    pin, = acquire_files(
        ScopedFiles(root), archive, scope="old", max_files=1, max_archive_bytes=512,
        selections=(FileSelection(PIN.key, "sha256:" + sha256(raw).hexdigest()),),
    )
    return archive, pin


def definition(archive, pin=PIN, binding="releases-v1", ceiling=15):
    return archived_line_world_tool(archive, source=pin, binding=binding, max_selected_bytes=ceiling)


def compose(store, grants, tool):
    observations = ToolObservations()
    return WorldTools(
        session_id="chat", store=store, grants=grants, tools=[tool], observations=observations,
        select_grant=lambda call: GrantSelection("approved", 1), clock=lambda: 110,
    )


def approve(world, arguments=ARGUMENTS):
    name = world.specifications()[0]["name"]
    world.grants.create(grant_permission(
        world.proposal(name, arguments), source="user", user_event_id="decision",
        grant_id="approved", now=100, expires_at=200, one_use=True,
    ))


def dispatch(world, arguments=ARGUMENTS):
    item = tool_call("read", "read_archived_lines", json.dumps(arguments))
    world.store.begin_turn("chat", "turn", {"model": "host"})
    world.store.record_attempt("turn", "attempt", item)
    result = world.dispatch(item)
    world.store.record_observation("turn", "attempt", result)
    return json.loads(result["output"])


@pytest.fixture
def saved(tmp_path):
    archive, pin = capture(tmp_path, ORIGINAL)
    assert pin == PIN
    (tmp_path / PIN.key).write_bytes(b"Use Python 3.14")
    path = tmp_path / "journal.sqlite"
    with TurnStore(path) as store:
        store.create_session("chat")
        yield archive, store, GrantStore(path)


def test_definition_requires_a_portable_allowed_file_pin_and_explicit_limits(tmp_path):
    archive = EvidenceStore(tmp_path / "empty.sqlite", allowed_scopes=["old"])
    with pytest.raises(ScopeDeniedError):
        definition(archive, replace(PIN, scope="other"))
    for changes in ({"role": "user"}, {"key": "../release.txt"}, {"revision": "sha256:abc"}):
        with pytest.raises(ValueError):
            definition(archive, replace(PIN, **changes))
    for options in ({"binding": " "}, {"ceiling": True}, {"ceiling": -1}):
        with pytest.raises(ValueError):
            definition(archive, **options)


def test_select_inclusive_literal_lines_only_after_presentation_and_preflight(tmp_path):
    archive, pin = capture(tmp_path, "\U0001f680\r\ncaf\u00e9\r\nA\rprivate".encode())
    (tmp_path / PIN.key).unlink()
    path = tmp_path / "journal.sqlite"
    arguments = {"source": asdict(pin), "start_line": 2, "end_line": 3, "max_bytes": 9}
    with TurnStore(path) as store:
        store.create_session("chat")
        grants = GrantStore(path)
        with patch.object(sqlite3, "connect", side_effect=AssertionError("unexpected storage I/O")):
            tool = definition(archive, pin)
            world = compose(store, grants, tool)
            spec, = world.specifications()
            assert spec["name"] == "read_archived_lines" and tool.effect == "read"
            assert "private" not in json.dumps(spec) and "releases-v1" not in json.dumps(spec)
            tool.preflight(**arguments)
            proposal = world.proposal(tool.name, arguments)
            for other in (definition(archive, PIN), definition(archive, pin, ceiling=16),
                          definition(archive, pin, binding="other")):
                assert compose(store, grants, other).proposal(tool.name, arguments) != proposal
        approve(world, arguments)
        assert dispatch(world, arguments) == {
            "kind": "historical_evidence", "source": asdict(pin), "start": 3, "end": 11,
            "start_line": 2, "end_line": 3, "selected_bytes": 9, "text": "caf\u00e9\r\nA\r",
        }


@pytest.mark.parametrize("changes", [
    {"source": asdict(replace(PIN, **change))} for change in (
        {"scope": "other"}, {"key": "other.txt"}, {"revision": "sha256:" + "0" * 64}, {"role": "user"},
    )
] + [{"start_line": 0}, {"end_line": 2}, {"start_line": True}, {"max_bytes": -1}, {"max_bytes": 16}])
def test_even_exact_approval_cannot_admit_foreign_or_malformed_arguments(saved, changes):
    archive, store, grants = saved
    world = compose(store, grants, definition(archive))
    arguments = ARGUMENTS | changes
    approve(world, arguments)
    with patch.object(archive, "select_lines", wraps=archive.select_lines) as reads:
        assert "error" in dispatch(world, arguments)
        reads.assert_not_called()
    assert grants.get("approved").revision == 1
    assert grants.get_receipt("attempt", "read") is None


@pytest.mark.parametrize("authority", ["live", "other_archive", "different_allowance"])
def test_foreign_authority_cannot_reach_archive(saved, tmp_path, authority):
    archive, store, grants = saved
    world = compose(store, grants, definition(archive))
    if authority == "live":
        files = ScopedFiles(tmp_path)
        arguments = {"path": PIN.key, "revision": PIN.revision, "start_line": 3, "end_line": 3, "max_bytes": 15}
        properties = {key: {"type": "string" if isinstance(value, str) else "integer"}
                      for key, value in arguments.items()}
        live = WorldTool("read_lines", "Read live lines", {"type": "object", "properties": properties,
                         "required": list(arguments), "additionalProperties": False},
                         "read", "releases-v1", lambda **values: None, files.read_lines)
        approve(compose(store, grants, live), arguments)
    elif authority == "other_archive":
        approve(compose(store, grants, definition(archive, binding="another-archive")))
    else:
        approve(world, ARGUMENTS | {"max_bytes": 14})
    with patch.object(archive, "select_lines", wraps=archive.select_lines) as reads:
        assert dispatch(world)["error"]["code"] == "scope_mismatch"
        reads.assert_not_called()
    assert grants.get("approved").revision == 1
    assert grants.get_receipt("attempt", "read") is None


@pytest.mark.parametrize("problem", ["missing", "changed", "over_budget", "absent_line"])
def test_refusal_after_admission_returns_no_content_and_spends_grant(saved, tmp_path, problem):
    archive, store, grants = saved
    world = compose(store, grants, definition(archive))
    arguments = dict(ARGUMENTS)
    if problem == "over_budget":
        arguments["max_bytes"] = 14
    if problem == "absent_line":
        arguments["end_line"] = 4
    approve(world, arguments)
    with closing(sqlite3.connect(tmp_path / "archive.sqlite")) as database, database:
        if problem == "missing":
            database.execute("DELETE FROM plaino_evidence_records")
        if problem == "changed":
            database.execute("UPDATE plaino_evidence_records SET original_text = ?",
                             ("X" + ORIGINAL[1:].decode(),))
    error = "archive_unavailable" if problem in ("missing", "changed") else "selection_unavailable"
    assert dispatch(world, arguments) == {"error": {"code": error}}
    assert GrantStore(grants.db_path, read_only=True).get_receipt("attempt", "read").revision == 2


def reply(handler, sequence, *, stream=False):
    body = wire(sequence) if stream else json.dumps(sequence[-1]["response"]).encode()
    handler.send_response(200)
    handler.send_header("Content-Type", "text/event-stream" if stream else "application/json")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


@pytest.mark.parametrize("failure", ["lost_continuation", "unexpected_read_error"])
def test_reentry_after_uncertain_outcome_never_rereads_or_replays(tmp_path, failure):
    archive, pin = capture(tmp_path, ORIGINAL)
    path = tmp_path / "journal.sqlite"
    call = tool_call("read", "read_archived_lines", json.dumps(ARGUMENTS))
    reads = []
    select = archive.select_lines

    def read_once(source, **limits):
        passage = select(source, **limits)
        reads.append(passage.text)
        if failure == "unexpected_read_error":
            raise ValueError("unexpected internal error")
        return passage

    def respond(handler, request):
        if "previous_response_id" not in request:
            reply(handler, tool_stream(call))
        else:
            handler.close_connection = True

    def runner(store):
        world = compose(store, GrantStore(path), definition(archive, pin))
        return TurnRunner(ResponsesClient(base, timeout=5), world, store, tool_observations=world.observations)

    with provider(respond=respond) as (base, requests), patch.object(archive, "select_lines", read_once):
        with TurnStore(path) as store:
            store.create_session("chat")
            initial = runner(store)
            approve(initial.tools)
            with pytest.raises(TurnError) as caught:
                initial.run("chat", "Check release")
        with TurnStore(path) as reopened:
            turn, = reopened.recover("chat")
            effect, = [entry for entry in turn["effects"] if entry["tool_call"] == call]
            unknown, = [entry for entry in turn["effects"] if entry["status"] == "unknown"]
            if failure == "lost_continuation":
                assert caught.value.code == "boundary_error"
                assert unknown["tool_call"]["type"] == "model_request"
                assert requests[1]["input"] == [effect["result"]]
                assert json.loads(effect["result"]["output"]) == EXPECTED
            else:
                assert caught.value.code == "needs_reconciliation"
                assert unknown == effect
            with pytest.raises(TurnError) as blocked:
                runner(reopened).run("chat", "Check release again")
            assert blocked.value.code == "needs_reconciliation"
            assert reopened.recover("chat") == [turn] and reopened.messages("chat") == []
    assert reads == ["Use Python 3.13"]
    assert len(requests) == (2 if failure == "lost_continuation" else 1)
    receipt, = GrantStore(path, read_only=True).list_receipts("chat", max_receipts=1, max_bytes=4096)
    assert (receipt.attempt_id, receipt.call_id, receipt.revision) == (effect["effect_id"], "read", 2)


def installed_host(target, checkout, base):
    import sys
    from dataclasses import asdict
    import json
    from pathlib import Path

    sys.path.insert(0, target)
    import plaino.file_memory as memory
    from plaino.evidence_store import EvidenceStore
    from plaino.file_tools import ScopedFiles
    from plaino.grant_store import GrantStore
    from plaino.responses import ResponsesClient
    from plaino.session import ToolObservations, TurnRunner
    from plaino.store import TurnStore
    from plaino.streaming_store import DurableStreamingTurnRunner
    from plaino.tool_permissions import grant_permission
    from plaino.world_tools import GrantSelection, WorldTools

    assert Path(memory.__file__).resolve().is_relative_to(target)
    assert not Path.cwd().resolve().is_relative_to(checkout)
    database = Path("archive-world.sqlite")
    live = Path("release.txt")
    files = ScopedFiles(live.parent)
    revision = files.inspect_file(live.name)["source"]["revision"]
    archive = EvidenceStore(database, allowed_scopes=["old"])
    pin, = memory.acquire_files(files, archive, scope="old", max_files=1, max_archive_bytes=512,
                                selections=(memory.FileSelection(live.name, revision),))
    live.write_bytes(b"Use Python 3.14")
    assert files.read_lines(live.name, revision, 3, 3, 15)["error"]["code"] == "stale_revision"
    tool = memory.archived_line_world_tool(archive, source=pin, binding="old-releases-v1", max_selected_bytes=15)
    arguments = {"source": asdict(pin), "start_line": 3, "end_line": 3, "max_bytes": 15}
    grants = GrantStore(database)
    for session in ("json", "sse"):
        grant_id = session + "-read"
        client = ResponsesClient(base + "/" + session + "/v1", timeout=5)
        with TurnStore(database) as store:
            store.create_session(session)
            observations = ToolObservations()
            world = WorldTools(session_id=session, store=store, grants=grants, tools=[tool],
                               select_grant=lambda call: GrantSelection(grant_id, 1),
                               observations=observations, clock=lambda: 110)
            proposal = world.proposal(tool.name, arguments)
            grants.create(grant_permission(proposal, source="user", user_event_id="approve-" + session,
                                           grant_id=grant_id, now=100, expires_at=200, one_use=True))
            options = {"model": "local", "instructions": "Use Python 3.14", "max_tool_rounds": 1}
            if session == "json":
                runner = TurnRunner(client, world, store, tool_observations=observations)
                messages = runner.run(session, "Compare releases", **options).messages
            else:
                runner = DurableStreamingTurnRunner(client, store, tools=world, tool_observations=observations)
                with world.bind_stream(runner):
                    messages = runner.run(session, "Compare releases", **options).publication["messages"]
            attempted, completed = observations.events()
            assert (attempted["phase"], completed["phase"]) == ("attempted", "completed")
            evidence = json.loads(completed["result"]["output"])
            source = evidence["source"]
            print(f"archive {source['scope']}/{source['key']} [{evidence['start']},{evidence['end']}): {evidence['text']}")
            print(messages[-1]["content"])


def test_installed_granted_archive_read_over_both_transports(tmp_path, installed_cli):
    checkout = Path(__file__).resolve().parents[1]
    _, target = installed_cli
    live = tmp_path / PIN.key
    live.write_bytes(ORIGINAL)
    database = tmp_path / "archive-world.sqlite"
    calls = {session: tool_call(session + "-call", "read_archived_lines", json.dumps(ARGUMENTS))
             for session in ("json", "sse")}
    paths = []

    def respond(handler, request):
        paths.append(handler.path)
        session = handler.path.split("/")[1]
        if "previous_response_id" in request:
            sequence = events(session + "-answer", "Current: 3.14.")
        else:
            sequence = tool_stream(calls[session], identity=session + "-proposal")
        reply(handler, sequence, stream=session == "sse")

    program = inspect.getsource(installed_host) + "\nimport sys\ninstalled_host(*sys.argv[1:])"
    with provider(respond=respond) as (base, requests):
        result = subprocess.run([sys.executable, "-I", "-S", "-B", "-W", "error", "-c", program,
                                 str(target), str(checkout), base], cwd=tmp_path,
                                capture_output=True, encoding="utf-8", timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stderr == ""
    assert result.stdout.splitlines() == ["archive old/release.txt [20,35): Use Python 3.13", "Current: 3.14."] * 2
    print(result.stdout, end="")
    assert live.read_bytes() == b"Use Python 3.14"
    assert paths == ["/json/v1/responses"] * 2 + ["/sse/v1/responses"] * 2
    assert len(requests) == 4
    grants = GrantStore(database, read_only=True)
    with TurnStore(database, read_only=True) as store:
        for session, first, second in (("json", *requests[:2]), ("sse", *requests[2:])):
            call = calls[session]
            spec, = first["tools"]
            assert spec["name"] == "read_archived_lines"
            assert "3.13" not in json.dumps(first) and "Python draft" not in json.dumps(second)
            common = {"model": "local", "instructions": "Use Python 3.14", "stream": session == "sse", "tools": [spec]}
            prompt = {"role": "user", "content": "Compare releases"}
            assert first == {**common, "input": [prompt]}
            output, = second["input"]
            assert second == {**common, "previous_response_id": session + "-proposal", "input": [output]}
            assert output == {"type": "function_call_output", "call_id": call["call_id"],
                              "output": json.dumps(EXPECTED, separators=(",", ":"))}
            turn, = store.recover(session)
            assert turn["status"] == "published"
            assert turn["response"]["messages"] == [prompt, {"role": "assistant", "content": "Current: 3.14."}]
            assert sum(event["type"] == "published" for event in store.events(session)) == 1
            effect, = [item for item in turn["effects"] if item["tool_call"]["type"] == "function_call"]
            assert effect["tool_call"] == call
            observed = effect["result"]
            assert (observed["result"] if session == "sse" else observed) == output
            admission, = [item for item in turn["effects"] if item["tool_call"]["type"] == "world_admission"]
            evidence = admission["result"]["evidence"]
            receipt = grants.get_receipt(effect["effect_id"], call["call_id"])
            assert (receipt.grant.grant_id, receipt.revision, receipt.grant.consumed_at) == (session + "-read", 2, 110)
            assert grants.list_receipts(session, max_receipts=1, max_bytes=4096) == (receipt,)
            assert evidence["arguments"] == ARGUMENTS and evidence["claim"] == asdict(receipt)
            assert evidence["permission"] == asdict(receipt.grant.proposal)
    journal = checkout / ".state" / "archive-world.sqlite"
    journal.parent.mkdir(exist_ok=True)
    with closing(sqlite3.connect(database)) as original, closing(sqlite3.connect(journal)) as snapshot:
        assert original.execute("SELECT CAST(original_text AS BLOB) FROM plaino_evidence_records").fetchall() == [(ORIGINAL,)]
        original.backup(snapshot)
