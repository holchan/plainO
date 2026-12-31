"""Reviewed guidance crosses the Responses boundary only on an admitted read."""

from contextlib import closing
from dataclasses import replace
from functools import partial
from http.server import BaseHTTPRequestHandler, HTTPServer
import inspect
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from threading import Thread

import pytest

from plaino.context import Record, Source
from plaino.context_selection import StaleSourceError
from plaino.grant_store import GrantStore
from plaino.procedure_tool import procedure_world_tool
from plaino.responses import ResponsesClient
from plaino.session import ToolObservations, TurnError, TurnRunner
from plaino.skills import MemorySkillProvider, Skill, SkillDescriptor, acquire_skill
from plaino.store import TurnStore
from plaino.tool_permissions import grant_permission
from plaino.world_tools import GrantSelection, WorldPreconditionError, WorldTools
from test_cli import completed, installed_cli, provider


def _host(case, endpoint, restart):
    from dataclasses import replace
    from enum import StrEnum
    from pathlib import Path

    from plaino.context import Record, Source
    from plaino.grant_store import GrantStore
    from plaino.procedure_tool import procedure_world_tool
    from plaino.responses import ResponsesClient
    from plaino.session import ToolObservations, TurnError, TurnRunner
    from plaino.skills import MemorySkillProvider, Skill, SkillDescriptor, TranscriptSkillProvider, skill_evidence
    from plaino.store import TurnStore
    from plaino.tool_permissions import grant_permission
    from plaino.transcript import Limits, export_jsonl
    from plaino.world_tools import GrantSelection, WorldTools

    source = Source("manual", "release-check", "7", "system")
    example = Record(Source("history", "old-rule", "4", "user"), "Use Python 3.13.")
    note = Record(Source("examples", "log", "9", "assistant"), "Staging passed.\r\nReady.")
    review = Skill(SkillDescriptor("team", source, ("release", "audit")),
                   Record(source, "Check staging first."), (example, note))
    if case == "procedure":
        limits = Limits(4, 8192, 4096)
        export_jsonl((skill_evidence(review, identity="guide"),), "manual.jsonl",
                     limits=limits, include_hashes=True)
        live = TranscriptSkillProvider("team", "manual.jsonl", limits=limits)
    else:
        current = review
        if case == "changed":
            current = replace(review, supporting=(example, replace(note, text="Substituted log.")))
        elif case == "enum":
            class Role(StrEnum):
                USER = "user"

            original = replace(example, source=replace(example.source, role=Role.USER))
            current = replace(review, supporting=(original, note))
        live = MemorySkillProvider("team", (current,))

    state = case + ".sqlite"
    grant_path = case + "-grants.sqlite"
    entries = Path(case + ".reads")

    class Reader:
        identity = live.identity

        def list(self, scope):
            raise AssertionError("no discovery during a turn")

        def read(self, requested):
            with entries.open("a", encoding="utf-8") as log:
                print(requested.key, file=log)
            assert requested == source
            with TurnStore(state, read_only=True) as snapshot:
                turn, = snapshot.recover("release")
                admission, = [effect for effect in turn["effects"]
                              if effect["tool_call"]["type"] == "world_admission"]
                assert admission["status"] == "observed"
            assert GrantStore(grant_path, read_only=True).get("once").grant.consumed_at == 2
            if case == "interrupted":
                raise OSError("reader interrupted after entry")
            return live.read(requested)

    operation = procedure_world_tool(Reader(), reviewed=review, applicability="release",
                                     binding="team-snapshot:1", max_records=3, max_bytes=512)
    observations = ToolObservations()
    grants = GrantStore(grant_path)

    def select(call):
        if case == "denied":
            return None
        return GrantSelection("once", grants.get("once").revision)

    with TurnStore(state) as turns:
        tools = WorldTools(session_id="release", store=turns, grants=grants, tools=[operation],
                           select_grant=select, observations=observations, clock=lambda: 2)
        if not restart:
            turns.create_session("release")
            proposal = tools.proposal("read_procedure", {"applicability": "release"})
            grants.create(grant_permission(proposal, source="user", user_event_id="approval",
                                            grant_id="once", now=1, expires_at=10))
            assert not entries.exists()
        runner = TurnRunner(ResponsesClient(endpoint, timeout=5), tools, turns, tool_observations=observations)
        try:
            answer = runner.run("release", "What should I check?", model="local", instructions="Use Python 3.14")
        except TurnError as error:
            assert case == "interrupted" and error.code == "needs_reconciliation"
            print(error.code)
        else:
            assert case != "interrupted"
            print(answer.messages[-1]["content"])

    with TurnStore(state, read_only=True) as reopened:
        turn, = reopened.recover("release")
        if case == "interrupted":
            assert reopened.messages("release") == [] and turn["response"] is None
            unknown, = [effect for effect in turn["effects"] if effect["status"] == "unknown"]
            assert unknown["call_id"] == "procedure-2"
        else:
            assert turn["status"] == "published" and len(reopened.messages("release")) == 1
            assert turn["response"]["messages"][-1] == answer.messages[-1]
            assert all(effect["status"] == "observed" for effect in turn["effects"])
    ledger = GrantStore(grant_path, read_only=True)
    receipts = ledger.list_receipts("release", max_receipts=2, max_bytes=4096)
    if case in ("unused", "denied"):
        assert not entries.exists() and not receipts and ledger.get("once").revision == 1
    else:
        assert entries.read_text(encoding="utf-8").splitlines() == ["release-check"]
        receipt, = receipts
        action, = [effect for effect in turn["effects"] if effect["tool_call"]["name"] == "read_procedure"]
        assert (receipt.attempt_id, receipt.call_id) == (action["effect_id"], action["call_id"])
        assert receipt.revision == ledger.get("once").revision == 2
        assert ledger.get("once").grant.consumed_at == 2


def _selected_host(case, endpoint, restart):
    from dataclasses import replace
    from pathlib import Path

    from plaino.context import Record, Source
    from plaino.grant_store import GrantStore
    from plaino.procedure_tool import procedure_world_tool
    from plaino.responses import ResponsesClient
    from plaino.session import ToolObservations, TurnError, TurnRunner
    from plaino.skills import MemorySkillProvider, Skill, SkillDescriptor, select_skill_records
    from plaino.skills import TranscriptSkillProvider, skill_evidence
    from plaino.store import TurnStore
    from plaino.transcript import Limits, export_jsonl
    from plaino.tool_permissions import grant_permission
    from plaino.world_tools import GrantSelection, WorldTools

    mode = case.removesuffix("-selection")
    source = Source("manual", "procedure", "1", "document")
    appendix = Record(Source("manual", "appendix", "1", "document"), "PRIVATE-APPENDIX" * 256)
    exception = Record(Source("history", "exception", "2", "user"), "Legacy only")
    review = Skill(SkillDescriptor("team", source, ("release", "audit")),
                   Record(source, "Check the version."), (appendix, exception))
    assert len(appendix.text.encode()) == 4096
    local = MemorySkillProvider("team", (review,))
    limits = dict(max_records=2, max_bytes=128)
    try:
        procedure_world_tool(local, reviewed=review, applicability="release", binding="team-snapshot:1", **limits)
    except ValueError as error:
        assert "max_records" in str(error)
    else:
        raise AssertionError("oversized whole review was accepted")
    limits.update(supporting=(exception.source,), max_scanned=2, max_metadata_bytes=64)
    assert select_skill_records(local, review.descriptor, applicability="release", **limits) == (
        review.record, exception,
    )
    current = review
    if mode in ("at-limit", "over-limit"):
        text = "UNREVIEWED" + "x" * (39 if mode == "at-limit" else 40)
        current = replace(review, supporting=(appendix, replace(exception, text=text)))
    archive = case + ".jsonl"
    bounds = Limits(1, 8192, 8192)
    if not restart:
        export_jsonl((skill_evidence(current, identity="guide"),), archive, limits=bounds, include_hashes=True)

    state = case + ".sqlite"
    grant_path = case + "-grants.sqlite"
    entries = Path(case + ".reads")

    class Reader(TranscriptSkillProvider):
        def list(self, scope):
            raise AssertionError("no discovery during a turn")

        def read(self, requested):
            with entries.open("a", encoding="utf-8") as log:
                print(requested.key, file=log)
            assert requested == source
            with TurnStore(state, read_only=True) as snapshot:
                turn, = snapshot.recover("release")
                admission, = [effect for effect in turn["effects"]
                              if effect["tool_call"]["type"] == "world_admission"]
                assert admission["status"] == "observed"
            assert GrantStore(grant_path, read_only=True).get("once").grant.consumed_at == 2
            value = super().read(requested)
            if mode == "interrupted":
                raise OSError("reader interrupted after acquisition")
            return value

    reader = Reader("team", archive, limits=bounds)
    operation = procedure_world_tool(reader, reviewed=review, applicability="release", binding="team-snapshot:1", **limits)
    observations = ToolObservations()
    grants = GrantStore(grant_path)

    def select(call):
        if mode == "denied":
            return None
        return GrantSelection("once", grants.get("once").revision)

    with TurnStore(state) as turns:
        tools = WorldTools(session_id="release", store=turns, grants=grants, tools=[operation],
                           select_grant=select, observations=observations, clock=lambda: 2)
        if restart:
            previous, = turns.recover("release")
            assert previous["status"] == ("needs_reconciliation" if mode == "interrupted" else "published")
        else:
            turns.create_session("release")
        proposal = tools.proposal("read_procedure", {"applicability": "release"})
        if not restart:
            grants.create(grant_permission(proposal, source="user", user_event_id="approval",
                                            grant_id="once", now=1, expires_at=10))
            assert not entries.exists()
        if not restart or mode == "interrupted":
            runner = TurnRunner(ResponsesClient(endpoint, timeout=5), tools, turns, tool_observations=observations)
            try:
                answer = runner.run("release", "What should I check?", model="local", instructions="Use Python 3.14")
            except TurnError as error:
                assert mode == "interrupted" and error.code == "needs_reconciliation"
                print(error.code)
            else:
                assert mode != "interrupted"

    with TurnStore(state, read_only=True) as reopened:
        turn, = reopened.recover("release")
        if restart:
            assert turn == previous
        if mode == "interrupted":
            assert reopened.messages("release") == [] and turn["response"] is None
            unknown, = [effect for effect in turn["effects"] if effect["status"] == "unknown"]
            assert unknown["call_id"] == "guide-lost"
        else:
            assert turn["status"] == "published" and len(reopened.messages("release")) == 1
            if not restart:
                assert turn["response"]["messages"][-1] == answer.messages[-1]
            assert all(effect["status"] == "observed" for effect in turn["effects"])
            print(turn["response"]["messages"][-1]["content"])
    ledger = GrantStore(grant_path, read_only=True)
    receipts = ledger.list_receipts("release", max_receipts=2, max_bytes=4096)
    if mode in ("unused", "denied"):
        assert not entries.exists() and not receipts and ledger.get("once").revision == 1
    else:
        assert entries.read_text(encoding="utf-8").splitlines() == [source.key]
        receipt, = receipts
        action, = [effect for effect in turn["effects"] if effect["tool_call"]["name"] == "read_procedure"]
        assert (receipt.attempt_id, receipt.call_id) == (action["effect_id"], action["call_id"])
        assert receipt.grant == ledger.get("once").grant and receipt.grant.proposal == proposal
        assert receipt.revision == ledger.get("once").revision == 2
        assert ledger.get("once").grant.consumed_at == 2


@pytest.fixture
def host(tmp_path, installed_cli, provider):
    _, target = installed_cli
    base, _, _ = provider
    root = Path(__file__).resolve().parents[1]
    assert not tmp_path.resolve().is_relative_to(root)
    assert not target.resolve().is_relative_to(root)
    bootstrap = """
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import plaino.procedure_tool
assert Path(plaino.procedure_tool.__file__).resolve().is_relative_to(Path(sys.argv[1]).resolve())
"""

    def run(case, *, restart=False, base=base, entry=_host):
        invoke = f"\n{entry.__name__}(sys.argv[2], sys.argv[3], sys.argv[4] == 'restart')"
        script = bootstrap + inspect.getsource(entry) + invoke
        endpoint = base.removesuffix("/v1") + f"/{case}/v1"
        process = subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-W", "error", "-c", script, target, case, endpoint,
             "restart" if restart else "start"], cwd=tmp_path, capture_output=True, encoding="utf-8", timeout=40,
        )
        assert process.returncode == 0, process.stdout + process.stderr
        assert not process.stderr
        return process.stdout.strip()

    return run


def _request(call_id):
    call = {"type": "function_call", "id": "item-1", "call_id": call_id, "name": "read_procedure",
            "arguments": '{"applicability":"release"}'}
    return {"id": "inspect", "object": "response", "status": "completed", "output": [call]}


def _continuation(requests, case, call_id):
    assert [post["path"] for post in requests] == [f"/{case}/v1/responses"] * 2
    initial, continuation = [post["body"] for post in requests]
    definition, = initial["tools"]
    assert definition["name"] == "read_procedure"
    assert definition["parameters"] == {
        "type": "object", "additionalProperties": False, "required": ["applicability"],
        "properties": {"applicability": {"type": "string", "enum": ["release"]}},
    }
    for private in ("Check staging first.", "Use Python 3.13.", "Staging passed.", "Substituted log.",
                    "team-snapshot:1", "release-check"):
        assert private not in json.dumps(initial)
    common = {"instructions": "Use Python 3.14", "model": "local", "stream": False, "tools": [definition]}
    assert initial == common | {"input": [{"role": "user", "content": "What should I check?"}]}
    result, = continuation["input"]
    assert continuation == common | {"previous_response_id": "inspect", "input": [result]}
    assert result == {"type": "function_call_output", "call_id": call_id, "output": result["output"]}
    return result


@pytest.fixture
def selection_peer(tmp_path, host):
    posts = []

    class Peer(BaseHTTPRequestHandler):
        def do_POST(self):
            wire = self.rfile.read(int(self.headers["Content-Length"]))
            body = json.loads(wire)
            posts.append({"path": self.path, "wire": wire, "body": body})
            assert b"PRIVATE-APPENDIX" not in wire and b"appendix" not in wire
            assert body["instructions"] == "Use Python 3.14"
            if len(posts) == 1:
                case = self.path.split("/")[1]
                assert not (tmp_path / f"{case}.reads").exists()
                for private in (b"Check the version.", b"Legacy only", b"exception", b"manual", b"team", b"audit"):
                    assert private not in wire
                reply = _request("guide-1" if case == "selected" else "guide-lost")
            else:
                result = _continuation(posts, "selected", "guide-1")
                assert json.loads(result["output"]) == {
                    "format": "plaino.procedure.selection", "version": 1, "kind": "evidence",
                    "provider": "team", "applicability": ["release", "audit"],
                    "records": [
                        {"source": {"scope": "manual", "key": "procedure", "revision": "1", "role": "document"},
                         "text": "Check the version."},
                        {"source": {"scope": "history", "key": "exception", "revision": "2", "role": "user"},
                         "text": "Legacy only"},
                    ],
                }
                reply = completed("Current 3.14; legacy exception only.")
            data = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    with HTTPServer(("127.0.0.1", 0), Peer) as server:
        thread = Thread(target=server.serve_forever, args=(0.05,))
        thread.start()
        try:
            yield partial(host, base=f"http://127.0.0.1:{server.server_port}", entry=_selected_host), posts
        finally:
            server.shutdown()
            thread.join()


def _saved_read(tmp_path, case, call_id):
    with closing(sqlite3.connect(tmp_path / f"{case}.sqlite")) as database:
        assert all("PRIVATE-APPENDIX" not in row and "UNREVIEWED" not in row for row in database.iterdump())
        (call, saved), = database.execute(
            "SELECT tool_call_json, result_json FROM effects WHERE call_id=?", (call_id,))
        assert json.loads(call) == _request(call_id)["output"][0]
        if saved is None:
            assert database.execute("SELECT count(*) FROM messages").fetchone() == (0,)
            (failure_event,), = database.execute(
                "SELECT result_json FROM effects WHERE json_extract(tool_call_json,'$.type')='dispatch_observation'"
            )
            dispatch = json.loads(failure_event)
            assert dispatch["phase"] == "failed" and dispatch["handler_started"] is True
            assert json.loads(dispatch["result"]["output"])["error"]["exception_type"] == "OSError"
        return saved


def test_installed_granted_selected_procedure(tmp_path, selection_peer):
    run, posts = selection_peer
    answer = run("selected")
    assert answer == "Current 3.14; legacy exception only."
    assert run("selected", restart=True) == answer
    assert len(posts) == 2
    result, = posts[1]["body"]["input"]
    assert json.loads(_saved_read(tmp_path, "selected", "guide-1")) == result
    print(answer, "POST bytes:", [len(post["wire"]) for post in posts])


@pytest.mark.parametrize("case", ["at-limit-selection", "over-limit-selection"])
def test_installed_selected_substitution_settles_across_byte_limit(tmp_path, host, provider, case):
    _, requests, replies = provider
    replies.extend([_request("changed-1"), completed("Review again.")])
    run = partial(host, entry=_selected_host)
    assert run(case) == run(case, restart=True) == "Review again."
    result = _continuation(requests, case, "changed-1")
    assert json.loads(result["output"]) == {"error": {"code": "procedure_changed"}}
    assert "UNREVIEWED" not in json.dumps(requests)
    assert json.loads(_saved_read(tmp_path, case, "changed-1")) == result


def test_installed_interrupted_selected_procedure_not_replayed(tmp_path, selection_peer):
    run, posts = selection_peer
    failure = run("interrupted-selection")
    assert failure == "needs_reconciliation"
    assert run("interrupted-selection", restart=True) == failure
    assert [post["path"] for post in posts] == ["/interrupted-selection/v1/responses"]
    assert _saved_read(tmp_path, "interrupted-selection", "guide-lost") is None
    print(failure, "POST bytes:", len(posts[0]["wire"]))


def _inspect_pending_selection(case, endpoint, restart):
    from contextlib import closing
    from dataclasses import replace
    from hashlib import sha256
    from pathlib import Path
    import sqlite3

    from plaino.context import Record, Source
    from plaino.context_selection import StaleSourceError
    from plaino.skills import SkillDescriptor, TranscriptSkillProvider
    from plaino.store import TurnStore
    from plaino.transcript import Limits

    def snapshot(path):
        with closing(sqlite3.connect(path)) as database:
            return tuple(database.iterdump())

    state, grants = case + ".sqlite", case + "-grants.sqlite"
    before = snapshot(state), snapshot(grants)
    with TurnStore(state, read_only=True) as store:
        turn, = store.recover("release")
        assert turn["status"] == "needs_reconciliation" and store.messages("release") == []
    path = Path(case + ".jsonl")
    raw = path.read_bytes()
    procedure = Source("manual", "procedure", "1", "document")
    exception = Source("history", "exception", "2", "user")
    archive = TranscriptSkillProvider("team", path, limits=Limits(1, 8192, 8192))
    request = dict(
        identity="guide", expected_revision=sha256(raw).hexdigest(),
        max_selected_bytes=len(raw.splitlines(keepends=True)[1]),
        descriptor=SkillDescriptor("team", procedure, ("release", "audit")), applicability="release",
        supporting=(exception,), max_scanned=2, max_metadata_bytes=64, max_records=2, max_bytes=128,
    )
    assert archive.select_records(**request) == (
        Record(procedure, "Check the version."), Record(exception, "Legacy only"),
    )
    try:
        archive.select_records(**(request | {"supporting": (replace(exception, revision="1"),)}))
    except StaleSourceError:
        pass
    else:
        raise AssertionError("accepted stale original while an unrelated effect was unresolved")
    assert (snapshot(state), snapshot(grants)) == before and path.read_bytes() == raw
    print("Original evidence inspected without dispatch or reconciliation.")


def test_installed_pending_read_allows_independent_original_inspection(host, selection_peer):
    run, posts = selection_peer
    assert run("interrupted-selection") == "needs_reconciliation"
    assert host("interrupted-selection", entry=_inspect_pending_selection) == (
        "Original evidence inspected without dispatch or reconciliation."
    )
    assert run("interrupted-selection", restart=True) == "needs_reconciliation"
    assert len(posts) == 1


def test_unused_and_denied_selections_do_not_read(host, provider):
    _, requests, replies = provider
    replies.extend([completed("No lookup."), _request("denied-1"), completed("Not authorized.")])
    assert host("unused-selection", entry=_selected_host) == "No lookup."
    assert [post["path"] for post in requests] == ["/unused-selection/v1/responses"]
    assert host("denied-selection", entry=_selected_host) == "Not authorized."
    result = _continuation(requests[1:], "denied-selection", "denied-1")
    assert json.loads(result["output"])["error"]["code"] == "no_grant"


def test_installed_granted_procedure_enters_only_the_continuation(tmp_path, host, provider):
    _check_granted_turn(tmp_path, host, provider, "procedure")


def test_installed_equivalent_enum_role_publishes_reviewed_json(tmp_path, host, provider):
    _check_granted_turn(tmp_path, host, provider, "enum")


def _check_granted_turn(tmp_path, host, provider, case):
    _, requests, replies = provider
    answer = "Use Python 3.14; check staging first."
    question = _request("procedure-1")
    replies.extend([question, completed(answer)])
    observed = host(case)
    assert observed == answer
    result = _continuation(requests, case, "procedure-1")
    assert json.loads(result["output"]) == {
        "format": "plaino.skill", "version": 1, "provider": "team", "applicability": ["release", "audit"],
        "record": {"source": {"scope": "manual", "key": "release-check", "revision": "7", "role": "system"},
                   "text": "Check staging first."},
        "supporting": [
            {"source": {"scope": "history", "key": "old-rule", "revision": "4", "role": "user"},
             "text": "Use Python 3.13."},
            {"source": {"scope": "examples", "key": "log", "revision": "9", "role": "assistant"},
             "text": "Staging passed.\r\nReady."},
        ],
    }
    with closing(sqlite3.connect(tmp_path / f"{case}.sqlite")) as database:
        (call, saved), = database.execute("SELECT tool_call_json, result_json FROM effects WHERE call_id='procedure-1'")
        assert json.loads(call) == question["output"][0] and json.loads(saved) == result
        (attempt, admission), = database.execute(
            "SELECT tool_call_json, result_json FROM effects WHERE json_extract(tool_call_json,'$.type')='world_admission'"
        )
        assert json.loads(admission)["evidence"] == json.loads(attempt)["arguments"]
        for private in ("Check staging first.", "Use Python 3.13.", "Staging passed.", "team-snapshot:1"):
            assert private not in attempt + admission
    print(observed)


def test_changed_bundle_denial_and_unknown_provider_read(tmp_path, host, provider):
    _, requests, replies = provider
    replies.extend([_request("changed-1"), completed("Review again.")])
    assert host("changed") == "Review again."
    result = _continuation(requests, "changed", "changed-1")
    denial = json.loads(result["output"])
    assert denial == {"error": {"code": "procedure_changed"}}
    print(denial["error"]["code"])
    replies.append(_request("procedure-2"))
    failure = host("interrupted")
    assert failure == "needs_reconciliation"
    assert host("interrupted", restart=True) == failure
    assert [post["path"] for post in requests[2:]] == ["/interrupted/v1/responses"]
    with closing(sqlite3.connect(tmp_path / "interrupted.sqlite")) as database:
        assert database.execute("SELECT result_json FROM effects WHERE call_id='procedure-2'").fetchall() == [(None,)]
        assert database.execute("SELECT count(*) FROM messages").fetchone() == (0,)
        (failure_event,), = database.execute(
            "SELECT result_json FROM effects WHERE json_extract(tool_call_json,'$.type')='dispatch_observation'"
        )
        dispatch = json.loads(failure_event)
        assert dispatch["phase"] == "failed" and dispatch["handler_started"] is True
        assert json.loads(dispatch["result"]["output"])["error"]["exception_type"] == "OSError"
    print(failure)


def test_installed_unused_and_ungranted_reads_do_not_enter_provider(host, provider):
    _, requests, replies = provider
    replies.extend([completed("No lookup."), _request("denied-1"), completed("Not authorized.")])
    assert host("unused") == "No lookup."
    assert [post["path"] for post in requests] == ["/unused/v1/responses"]
    assert host("denied") == "Not authorized."
    result = _continuation(requests[1:], "denied", "denied-1")
    assert json.loads(result["output"])["error"]["code"] == "no_grant"


@pytest.fixture
def review():
    source = Source("team", "check", "1", "document")
    return Skill(SkillDescriptor("manual", source, ("release", "audit")), Record(source, "Check first."), (
        Record(Source("team", "example", "2", "user"), "Caf\u00e9"),
        Record(Source("team", "result", "8", "assistant"), "Passed."),
    ))


class CountedMemory(MemorySkillProvider):
    failure = None

    def __init__(self, skill):
        super().__init__("manual", (skill,))
        self.reads = []

    def list(self, scope):
        raise AssertionError("catalogue not requested")

    def read(self, source):
        self.reads.append(source)
        if self.failure:
            raise self.failure
        return super().read(source)


def _operation(reader, review, **changes):
    config = dict(reviewed=review, applicability="release", binding="manual:1", max_records=3, max_bytes=256)
    return procedure_world_tool(reader, **(config | changes))


def test_local_review_enforces_acquisition_bounds_without_live_access(review):
    reader = CountedMemory(review)
    strings = ("manual", "team", "check", "1", "document", "release", "audit", "Check first.",
               "team", "example", "2", "user", "Caf\u00e9", "team", "result", "8", "assistant", "Passed.")
    size = len("".join(strings).encode("utf-8"))
    operation = _operation(reader, review, max_bytes=size)
    operation.preflight(applicability="release")
    with pytest.raises(WorldPreconditionError):
        operation.preflight(applicability="audit")
    for invalid in ({"binding": " "}, {"max_records": 2}, {"max_bytes": size - 1}, {"max_bytes": float("inf")},
                    {"max_records": True}, {"applicability": "Release"},
                    {"reviewed": replace(review, supporting=review.supporting[:1] * 2)}):
        with pytest.raises(ValueError):
            _operation(reader, review, **invalid)
    with pytest.raises(ValueError, match="identity mismatch"):
        _operation(MemorySkillProvider("other", ()), review)
    assert reader.reads == []


@pytest.fixture
def registry(tmp_path):
    grants = GrantStore(tmp_path / "grants.sqlite")
    with TurnStore(tmp_path / "turns.sqlite") as store:
        store.create_session("release")

        def register(operation):
            return WorldTools(session_id="release", store=store, grants=grants, tools=[operation],
                              select_grant=lambda call: GrantSelection("one", grants.get("one").revision),
                              observations=ToolObservations(), clock=lambda: 2)

        yield register


def _approve(tools):
    proposal = tools.proposal("read_procedure", {"applicability": "release"})
    tools.grants.create(grant_permission(proposal, source="user", user_event_id="approved",
                                         grant_id="one", now=1, expires_at=5))


def _dispatch(tools, call_id, **arguments):
    call = {"type": "function_call", "call_id": call_id, "name": "read_procedure",
            "arguments": json.dumps(arguments)}
    tools.store.begin_turn("release", call_id, {"model": "local"})
    tools.store.record_attempt(call_id, call_id, call)
    result = tools.dispatch(call)
    tools.store.record_observation(call_id, call_id, result)
    return json.loads(result["output"])


def test_review_changes_and_revocation_cannot_spend_original_grant(review, registry):
    reader = CountedMemory(review)
    operation = _operation(reader, review)
    tools = registry(operation)
    _approve(tools)
    assert _operation(reader, review).binding == operation.binding
    assert operation.binding == "sha256:58fa033e42aed869b2b3bfbafdffd4ccba999827f196ee6512663718c0f728d0"
    assert _dispatch(tools, "other", applicability="audit")["error"]["code"] == "invalid_arguments"
    assert _dispatch(tools, "extra", applicability="release", key="other")["error"]["code"] == "invalid_arguments"
    example, result = review.supporting
    changes = [
        {"reviewed": replace(review, record=replace(review.record, text="New procedure."))},
        {"reviewed": replace(review, supporting=(result, example))},
        {"reviewed": replace(review, supporting=(replace(example, text="Cafe\u0301"), result))},
        {"reviewed": replace(review, supporting=(example, replace(result, source=replace(result.source, revision="9"))))},
        {"reviewed": replace(review, descriptor=replace(review.descriptor, applicability=("release",)))},
        {"binding": "manual:2"}, {"max_bytes": 257}, {"max_records": 4}, {"applicability": "audit"},
    ]
    for index, change in enumerate(changes):
        updated = _operation(reader, review, **change)
        assert updated.binding != operation.binding
        refusal = _dispatch(registry(updated), f"different-{index}", applicability=change.get("applicability", "release"))
        assert refusal["error"]["code"] == "scope_mismatch"
    tools.grants.revoke("one", expected_revision=1, source="user", user_event_id="withdrawn", now=2)
    assert _dispatch(tools, "revoked", applicability="release")["error"]["code"] == "revoked"
    assert reader.reads == []


def test_same_pin_changed_procedure_is_withheld_and_claim_stays_spent(review, registry):
    reader = CountedMemory(replace(review, record=replace(review.record, text="Unreviewed instruction.")))
    tools = registry(_operation(reader, review))
    _approve(tools)
    assert _dispatch(tools, "changed", applicability="release") == {"error": {"code": "procedure_changed"}}
    assert _dispatch(tools, "again", applicability="release")["error"]["code"] == "already_used"
    assert reader.reads == [review.descriptor.source]


def test_procedure_only_still_checks_every_support_label(review, registry):
    example, note = review.supporting
    reader = CountedMemory(replace(review, supporting=(example, replace(note, text="Private" * 1000))))
    options = dict(supporting=(), max_scanned=2, max_metadata_bytes=64, max_records=1)
    for change in (dict(max_scanned=1), dict(max_metadata_bytes=20), dict(max_metadata_bytes=None),
                   dict(max_scanned=float("inf")), dict(supporting=None),
                   dict(reviewed=replace(review, supporting=(note, note)))):
        with pytest.raises(ValueError):
            _operation(reader, review, **(options | change))
    with pytest.raises(TypeError):
        _operation(reader, review, **dict(options, supporting=[]))
    for stale in (replace(example.source, revision="1"), replace(example.source, role="system")):
        with pytest.raises(StaleSourceError):
            _operation(reader, review, **dict(options, supporting=(stale,), max_records=2))
    tools = registry(_operation(reader, review, **options))
    _approve(tools)
    assert reader.reads == []
    result = _dispatch(tools, "alone", applicability="release")
    assert result["records"] == [{"source": {"scope": "team", "key": "check", "revision": "1", "role": "document"},
                                  "text": "Check first."}]
    assert reader.reads == [review.descriptor.source]


def test_selection_grant_binds_mode_order_originals_and_all_limits(review, registry):
    example, note = review.supporting
    reader = CountedMemory(replace(review, supporting=(note, example)))
    options = dict(supporting=(example.source, note.source), max_scanned=2, max_metadata_bytes=64)
    tools = registry(_operation(reader, review, **options))
    _approve(tools)
    changes = [dict(supporting=(note.source, example.source)), dict(supporting=(note.source,)),
               dict(max_scanned=3), dict(max_metadata_bytes=65), dict(max_records=4), dict(max_bytes=257),
               dict(binding="manual:2"), dict(reviewed=replace(review, supporting=(replace(example, text="New"), note))),
               dict(reviewed=replace(review, descriptor=replace(review.descriptor, applicability=("release",))))]
    for index, config in enumerate([{}] + [options | change for change in changes]):
        other = registry(_operation(reader, review, **config))
        refusal = _dispatch(other, f"changed-{index}", applicability="release")
        assert refusal["error"]["code"] == "scope_mismatch"
    extra = _dispatch(tools, "override", applicability="release", supporting=[], max_bytes=4096)
    assert extra["error"]["code"] == "invalid_arguments"
    assert not reader.reads and tools.grants.get("one").revision == 1
    result = _dispatch(tools, "granted", applicability="release")
    assert [item["text"] for item in result["records"]] == ["Check first.", "Caf\u00e9", "Passed."]
    assert reader.reads == [review.descriptor.source]


@pytest.mark.parametrize("change", ["substitution", "stale", "overscan", "provider_failure"])
def test_selected_live_read_never_falls_back(review, registry, provider, change):
    example, note = review.supporting
    support = {
        "substitution": (replace(example, text="Unreviewed advice"), note),
        "provider_failure": review.supporting,
        "stale": (replace(example, source=replace(example.source, revision="3")), note),
        "overscan": (example, note, Record(Source("ops", "new", "1", "document"), "Private")),
    }[change]
    reader = CountedMemory(replace(review, supporting=support))
    if change == "provider_failure":
        reader.failure = ValueError("selection exceeds max_selected_bytes; select less text")
    tools = registry(_operation(reader, review, supporting=(example.source,), max_scanned=2, max_metadata_bytes=64))
    _approve(tools)
    base, requests, replies = provider
    replies.append(_request("check"))
    runner = TurnRunner(ResponsesClient(base.removesuffix("/v1") + "/live/v1", timeout=5), tools, tools.store,
                        tool_observations=tools.observations)
    if change == "substitution":
        replies.append(completed("Review again."))
        runner.run("release", "What should I check?", model="local", instructions="Use Python 3.14")
        result = _continuation(requests, "live", "check")
        assert json.loads(result["output"]) == {"error": {"code": "procedure_changed"}}
    else:
        with pytest.raises(TurnError) as failure:
            runner.run("release", "What should I check?", model="local")
        assert failure.value.code == "needs_reconciliation" and len(requests) == 1
    assert reader.reads == [review.descriptor.source] and tools.grants.get("one").revision == 2


def test_result_limit_rejects_large_review_but_settles_large_substitution(review, registry):
    support = tuple(Record(Source("ops", str(index), "1", "user"), "x") for index in range(15400))
    large = replace(review, supporting=support)
    limits = {"max_records": 15401, "max_bytes": 250000}
    local = MemorySkillProvider("manual", (large,))
    assert acquire_skill(local, large.descriptor, applicability="release", **limits) == large
    reader = CountedMemory(large)
    with pytest.raises(ValueError, match="maximum node count"):
        _operation(reader, large, **limits)
    with pytest.raises(ValueError, match="maximum node count"):
        _operation(reader, large, supporting=tuple(record.source for record in support),
                   max_scanned=len(support), max_metadata_bytes=250000, **limits)
    assert reader.reads == []

    tools = registry(_operation(reader, review, **limits))
    _approve(tools)
    assert _dispatch(tools, "changed", applicability="release") == {"error": {"code": "procedure_changed"}}
    assert _dispatch(tools, "again", applicability="release")["error"]["code"] == "already_used"
    assert reader.reads == [review.descriptor.source]
