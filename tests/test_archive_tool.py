"""On-demand disclosure through the installed archive and streaming APIs."""

from contextlib import closing
from dataclasses import asdict, replace
from hashlib import sha256
import json
import sqlite3

import pytest

from plaino import Record, Source
from plaino.archive_tool import archive_lines_tool
from plaino.evidence_store import EvidenceStore, ScopeDeniedError
from plaino.governing_state import GoverningStore
from plaino.grant_store import GrantStore
from plaino.session import prepare_conversation_history
from plaino.store import TurnStore
from plaino.world_tools import WorldPreconditionError
from test_cli import adopt_cli_rule, installed_cli, provider, sse_reply, sse_wire
from test_evidence_store import installed_host
from test_streaming_store import events, tool_call, tool_stream


PIN = Source("old", "discussion", "draft:7", "user")
BODY = "private\nUse Python 3.13\nunrelated tail"
DIGEST = sha256(BODY.encode()).hexdigest()
ARGS = {"start_line": 2, "end_line": 2, "max_bytes": 16}
QUOTE = {"kind": "evidence", "source": asdict(PIN), "start": 8, "end": 24,
         "text": "Use Python 3.13\n"}
ANSWER = "Archived 3.13; use 3.14."


def test_installed_definition_is_lazy_and_usable_without_a_runner(installed_host):
    result = installed_host('''
from plaino import Record
from plaino.archive_tool import archive_lines_tool
from plaino.world_tools import WorldTool

source = Source("old", "discussion", "draft:7", "user")
archive = EvidenceStore("original.sqlite", allowed_scopes=["old"])
archive.archive([Record(source, sys.argv[1])])
path = Path("original.sqlite")
path.rename("offline.sqlite")
tool = archive_lines_tool(archive, source=source, expected_sha256=sys.argv[2],
                          binding="team:1", max_selected_bytes=16)
assert isinstance(tool, WorldTool) and tool.effect == "read"
tool.preflight(start_line=2, end_line=2, max_bytes=16)
assert not path.exists()
Path("offline.sqlite").rename(path)
print(json.dumps(tool.execute(start_line=2, end_line=2, max_bytes=16)))
''', BODY, DIGEST)
    assert json.loads(result) == QUOTE


def test_binding_covers_every_pin_field_and_rejects_invalid_configuration(tmp_path):
    archive = EvidenceStore(tmp_path / "empty.sqlite", allowed_scopes=["old", "other"])
    settings = dict(source=PIN, binding="team:1", expected_sha256=DIGEST, max_selected_bytes=16)

    def definition(**changes):
        return archive_lines_tool(archive, **(settings | changes))

    original = definition()
    assert original.binding == definition().binding
    for change in [dict(binding="team:2"), dict(expected_sha256="0" * 64), dict(max_selected_bytes=17),
                   dict(source=replace(PIN, key="discussion:draft", revision="7")),
                   dict(source=replace(PIN, key="other")), dict(source=replace(PIN, scope="other")),
                   dict(source=replace(PIN, revision="7")), dict(source=replace(PIN, role="tool"))]:
        assert original.binding != definition(**change).binding
    with pytest.raises(ScopeDeniedError):
        definition(source=replace(PIN, scope="outside"))
    with pytest.raises(TypeError):
        archive_lines_tool(object(), **settings)
    with pytest.raises(TypeError):
        definition(source=asdict(PIN))
    for change in [dict(binding=" "), dict(source=replace(PIN, role="\ud800")),
                   dict(expected_sha256=DIGEST.upper()), dict(max_selected_bytes=True),
                   dict(max_selected_bytes=0)]:
        with pytest.raises(ValueError):
            definition(**change)
    for change in [dict(start_line=True), dict(start_line=0), dict(end_line=1),
                   dict(max_bytes=0), dict(max_bytes=16.0), dict(max_bytes=17)]:
        for check in (original.preflight, original.execute):
            with pytest.raises(WorldPreconditionError, match="invalid_"):
                check(**(ARGS | change))


RUN_HOST = '''
from plaino.archive_tool import archive_lines_tool
from plaino.conversation_context import ConversationBinding, prepare_conversation_context
from plaino.governing_state import GoverningStore
from plaino.grant_store import GrantStore
from plaino.responses import ResponsesClient
from plaino.session import ToolObservations
from plaino.store import TurnStore
from plaino.streaming_store import DurableStreamingTurnError, DurableStreamingTurnRunner
from plaino.tool_permissions import grant_permission
from plaino.world_tools import GrantSelection, WorldTools

endpoint, digest, case, mode, fault = sys.argv[1:]
authority = GoverningStore("rules.sqlite", read_only=True).load("catalogue")
assert authority.revision == 2
prompt = "Compare versions."
prepared = prepare_conversation_context(
    ConversationBinding("catalogue", "review", 2), authority=authority,
    current_input=Passage(Source("review", "question", "1", "user"), 0, len(prompt), prompt),
    model="comparison", max_items=2, max_bytes=100, max_request_bytes=4096,
)

class ObservedArchive(EvidenceStore):
    def select_lines(self, source, **arguments):
        with Path("entries").open("a", encoding="utf-8") as entries:
            print(json.dumps(arguments), file=entries)
        with TurnStore("history.sqlite", read_only=True) as reader:
            turn, = reader.recover("review")
            admission, = [item for item in turn["effects"] if item["tool_call"]["type"] == "world_admission"]
            assert admission["status"] == "observed" and not reader.messages("review")
            attempt = admission["result"]["evidence"]["attempt_id"]
            receipt = GrantStore("grant.sqlite", read_only=True).get_receipt(attempt, "quote-7")
            assert receipt.grant.consumed_at == 110
        passage = super().select_lines(source, **arguments)
        if case == "lost_result":
            assert (passage.start, passage.end) == (8, 24)
            if fault == "ValueError":
                entries.flush()
            if fault == "UnicodeEncodeError":
                (passage.text + "\\u2026").encode("ascii")
            raise OSError("lost provider result")
        return passage

archive = ObservedArchive("original.sqlite", allowed_scopes=["old"])
grants = GrantStore("grant.sqlite")
observations = ToolObservations()

def world(revision):
    definition = archive_lines_tool(
        archive, source=Source("old", "discussion", revision, "user"),
        binding="team:1", expected_sha256=digest, max_selected_bytes=16,
    )
    return WorldTools(session_id="review", store=store, grants=grants, tools=[definition],
                      select_grant=lambda call: None if case == "withheld" else GrantSelection("quote", 1),
                      observations=observations, clock=lambda: 110)

with TurnStore("history.sqlite") as store:
    tools = world("draft:7")
    if mode == "first":
        store.create_session("review")
        approved = dict(start_line=2, end_line=4 if case == "past_end" else 2,
                        max_bytes=15 if case == "short" else 16)
        proposal = tools.proposal("read_archived_lines", approved)
        grants.create(grant_permission(proposal, source="user", user_event_id="approval-7",
                                       grant_id="quote", now=100, expires_at=200, one_use=True))
    if case == "other_source":
        tools = world("draft:8")
    runner = DurableStreamingTurnRunner(ResponsesClient(endpoint, timeout=5), store,
                                        tools=tools, tool_observations=observations)
    if mode == "restart":
        turn, = runner.recover("review")
        assert turn["status"] == "needs_reconciliation" and not store.messages("review")
    expected = ("needs_reconciliation" if mode == "restart" else
                {"disconnect": "stream_unknown", "lost_result": "needs_reconciliation"}.get(case))
    with tools.bind_stream(runner):
        try:
            runner.run("review", prompt, model="comparison", prepared_context=prepared, authority=authority)
        except DurableStreamingTurnError as error:
            assert error.code == expected, error.code
        else:
            assert expected is None
    print(json.dumps(observations.events()))
'''


def run_turn(tmp_path, installed_host, provider, case, *, fault=""):
    original = tmp_path / "original.sqlite"
    archive = EvidenceStore(original, allowed_scopes=["old"])
    archive.archive([Record(PIN, BODY), Record(replace(PIN, revision="draft:8"), BODY)])
    rules = tmp_path / "rules.sqlite"
    adopt_cli_rule(rules, "Use Python 3.13")
    adopt_cli_rule(rules, "Use Python 3.14")
    current = GoverningStore(rules, read_only=True).load("catalogue")
    if case == "tail":
        with closing(sqlite3.connect(original)) as database, database:
            database.execute("UPDATE plaino_evidence_records SET original_text=? WHERE revision='draft:7'",
                             (BODY.replace("unrelated tail", "changed tail"),))
    before = original.read_bytes()
    base, posts, replies = provider
    endpoint = base.removesuffix("/v1") + "/history/v1"
    arguments = ARGS | {
        "other_line": {"start_line": 1, "end_line": 1}, "short": {"max_bytes": 15},
        "excess": {"max_bytes": 17}, "injected": {"source": "other"}, "past_end": {"end_line": 4},
    }.get(case, {})
    call = tool_call("quote-7", "read_archived_lines", json.dumps(arguments))
    replies.append(sse_reply(sse_wire(tool_stream(call, identity="parent-7"))))
    if case != "lost_result":
        answer = ANSWER if case == "granted" else "No quote."
        replies.append("disconnect" if case == "disconnect" else sse_reply(sse_wire(events("final", answer))))
    observations = json.loads(installed_host(RUN_HOST, endpoint, DIGEST, case, "first", fault))
    unknown = case in ("disconnect", "lost_result")
    if unknown:
        assert json.loads(installed_host(RUN_HOST, endpoint, DIGEST, case, "restart", fault)) == []
    assert original.read_bytes() == before
    assert GoverningStore(rules, read_only=True).load("catalogue") == current
    assert [post["path"] for post in posts] == ["/history/v1/responses"] * (1 if case == "lost_result" else 2)
    first = posts[0]["body"]
    assert first["input"] == [{"role": "user", "content": [{"type": "input_text", "text": "Compare versions."}]}]
    assert "previous_response_id" not in first
    spec, = first["tools"]
    assert spec["name"] == "read_archived_lines"
    parameters = spec["parameters"]
    assert parameters["additionalProperties"] is False
    assert set(parameters["required"]) == set(parameters["properties"]) == set(ARGS)
    assert all(field["type"] == "integer" for field in parameters["properties"].values())
    for post in posts:
        assert post["body"]["instructions"] == "Use Python 3.14"
        assert post["body"]["stream"] is True and post["body"]["tools"] == [spec]
    assert [event["phase"] for event in observations] == [
        "attempted", "failed" if case in ("lost_result", "injected") else "completed"]
    output = observations[-1]["result"]
    assert output["type"] == "function_call_output" and output["call_id"] == "quote-7"
    if case != "lost_result":
        assert posts[1]["body"]["previous_response_id"] == "parent-7"
        assert posts[1]["body"]["input"] == [output]

    history = tmp_path / "history.sqlite"
    with TurnStore(history, read_only=True) as store:
        turn, = store.recover("review")
        messages = prepare_conversation_history(store.messages("review"))
    assert (turn["response"] is None) == unknown
    effects = turn["effects"]
    tool, = [item for item in effects if item["tool_call"] == call]
    assert (tool["status"] == "unknown") == (case == "lost_result")
    if case != "lost_result":
        assert tool["result"] == {"result": output, "dispatch": observations[-1]}
    models = [item for item in effects if item["tool_call"]["type"] == "model_request"]
    assert [item["tool_call"]["arguments"] for item in models] == [post["body"] for post in posts]
    assert (models[-1]["status"] == "unknown") == (case == "disconnect")
    admitted = case in ("granted", "tail", "short", "past_end", "disconnect", "lost_result")
    entries = tmp_path / "entries"
    reads = entries.read_text().splitlines() if entries.exists() else []
    assert [json.loads(entry) for entry in reads] == ([{
        "start_line": 2, "end_line": 4 if case == "past_end" else 2,
        "max_selected_bytes": arguments["max_bytes"],
        "expected_sha256": DIGEST,
    }] if admitted else [])
    grants = GrantStore(tmp_path / "grant.sqlite", read_only=True)
    receipt = grants.get_receipt(tool["effect_id"], "quote-7")
    assert grants.get("quote").grant.consumed_at == (110 if admitted else None)
    admissions = [item for item in effects if item["tool_call"]["type"] == "world_admission"]
    if admitted:
        admission, = admissions
        evidence = admission["result"]["evidence"]
        assert evidence["tool"] == call["name"] and evidence["arguments"] == arguments
        assert evidence["claim"] == asdict(receipt)
        assert receipt.grant.grant_id == "quote" and receipt.revision == 2
    else:
        assert receipt is None and not admissions
    with closing(sqlite3.connect(history)) as database:
        assert database.execute("SELECT count(response_json) FROM turns").fetchone() == (int(not unknown),)
        assert database.execute("SELECT json_extract(content, '$.messages[1].content') "
                                "FROM messages WHERE role='assistant'").fetchall() == ([] if unknown else [(answer,)])
    if unknown:
        assert not messages
    else:
        assert messages == [{"role": "user", "content": "Compare versions."},
                            {"role": "assistant", "content": answer}]
    captured = json.dumps([posts, observations, effects])
    for forbidden in ("private", "unrelated tail", "changed tail", "original.sqlite", "team:1"):
        assert forbidden not in captured
    assert "3.13" not in json.dumps(first)
    if case not in ("granted", "disconnect"):
        assert "3.13" not in captured
    return json.loads(output["output"]), messages


def test_granted_archive_read_under_corrected_rule(tmp_path, installed_host, provider):
    result, messages = run_turn(tmp_path, installed_host, provider, "granted")
    assert result == QUOTE
    print(messages[-1]["content"])


@pytest.mark.parametrize("case,code", [
    ("other_line", "scope_mismatch"), ("other_source", "scope_mismatch"), ("withheld", "no_grant"),
    ("tail", "stale_source"), ("short", "selection_refused"), ("excess", "invalid_byte_limit"),
    ("injected", "invalid_arguments"), ("past_end", "selection_refused"),
])
def test_no_disclosure_on_refusal(tmp_path, installed_host, provider, case, code):
    result, _ = run_turn(tmp_path, installed_host, provider, case)
    assert result["error"]["code"] == code


@pytest.mark.parametrize("fault", ["OSError", "ValueError", "UnicodeEncodeError"])
def test_lost_read_result_requires_reconciliation(tmp_path, installed_host, provider, fault):
    result, _ = run_turn(tmp_path, installed_host, provider, "lost_result", fault=fault)
    assert result["error"]["code"] == "handler_error"
    assert result["error"]["exception_type"] == fault


def test_unknown_followup_cannot_repeat_the_read_or_submit(tmp_path, installed_host, provider):
    result, _ = run_turn(tmp_path, installed_host, provider, "disconnect")
    assert result == QUOTE
