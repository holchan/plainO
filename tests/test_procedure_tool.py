"""Reviewed guidance crosses the Responses boundary only on an admitted read."""

from contextlib import closing
from dataclasses import replace
import inspect
import json
from pathlib import Path
import sqlite3
import subprocess
import sys

import pytest

from plaino.context import Record, Source
from plaino.grant_store import GrantStore
from plaino.procedure_tool import procedure_world_tool
from plaino.session import ToolObservations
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


@pytest.fixture
def host(tmp_path, installed_cli, provider):
    _, target = installed_cli
    base, _, _ = provider
    root = Path(__file__).resolve().parents[1]
    assert not tmp_path.resolve().is_relative_to(root)
    bootstrap = """
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import plaino.procedure_tool
assert Path(plaino.procedure_tool.__file__).resolve().is_relative_to(Path(sys.argv[1]).resolve())
"""
    script = bootstrap + inspect.getsource(_host) + "\n_host(sys.argv[2], sys.argv[3], sys.argv[4] == 'restart')"

    def run(case, *, restart=False):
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
    def __init__(self, skill):
        super().__init__("manual", (skill,))
        self.reads = []

    def list(self, scope):
        raise AssertionError("catalogue not requested")

    def read(self, source):
        self.reads.append(source)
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


def test_result_limit_rejects_large_review_but_settles_large_substitution(review, registry):
    support = tuple(Record(Source("ops", str(index), "1", "user"), "x") for index in range(15400))
    large = replace(review, supporting=support)
    limits = {"max_records": 15401, "max_bytes": 250000}
    local = MemorySkillProvider("manual", (large,))
    assert acquire_skill(local, large.descriptor, applicability="release", **limits) == large
    reader = CountedMemory(large)
    with pytest.raises(ValueError, match="maximum node count"):
        _operation(reader, large, **limits)
    assert reader.reads == []

    tools = registry(_operation(reader, review, **limits))
    _approve(tools)
    assert _dispatch(tools, "changed", applicability="release") == {"error": {"code": "procedure_changed"}}
    assert _dispatch(tools, "again", applicability="release")["error"]["code"] == "already_used"
    assert reader.reads == [review.descriptor.source]
