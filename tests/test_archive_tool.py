"""On-demand disclosure through the installed archive and streaming APIs."""

from contextlib import closing
from dataclasses import asdict, replace
from hashlib import sha256
import json
import sqlite3

import pytest

from plaino import Record, Source
from plaino.archive_tool import archive_lines_tool, archive_range_tool
from plaino.evidence_store import EvidenceStore, ScopeDeniedError
from plaino.governing_state import GoverningStore
from plaino.grant_store import GrantStore
from plaino.session import ToolObservations, prepare_conversation_history
from plaino.store import TurnStore
from plaino.tool_permissions import grant_permission
from plaino.world_tools import WorldPreconditionError, WorldTools
from test_cli import adopt_cli_rule, completed, installed_cli, provider, sse_reply, sse_wire
from test_evidence_store import installed_host
from test_streaming_store import events, tool_call, tool_stream


PIN = Source("old", "discussion", "draft:7", "user")
BODY = "private\nUse Python 3.13\nunrelated tail"
DIGEST = sha256(BODY.encode()).hexdigest()
ARGS = {"start_line": 2, "end_line": 2, "max_bytes": 16}
QUOTE = {"kind": "evidence", "source": asdict(PIN), "start": 8, "end": 24,
         "text": "Use Python 3.13\n"}
ANSWER = "Archived 3.13; use 3.14."
NOTE = Source("old", "note", "r1", "user")
NOTE_BODY = "private | Python 3.13 | unrelated"
NOTE_DIGEST = sha256(NOTE_BODY.encode()).hexdigest()
PHRASE = {"kind": "evidence", "source": asdict(NOTE), "start": 10, "end": 21, "text": "Python 3.13"}
RANGE_ANSWER = "Archived Python 3.13; current Python 3.14."


def test_installed_atomic_range_respects_characters_and_utf8(installed_host):
    result = installed_host(r'''
from hashlib import sha256
from plaino import Record
from plaino.archive_tool import archive_range_tool
from plaino.world_tools import WorldPreconditionError, WorldTool

source = Source("old", "note", "r1", "user")
body = "\u03bb\U0001f680\u00e9tail"
archive = EvidenceStore("original.sqlite", allowed_scopes=["old"])
archive.archive([Record(source, body)])
settings = dict(source=source, binding="archive:1", start=1, end=3, max_selected_bytes=6,
                expected_sha256=sha256(body.encode()).hexdigest())
tool = archive_range_tool(archive, **settings)
assert isinstance(tool, WorldTool) and tool.effect == "read"
tool.preflight()
print(json.dumps(tool.execute()))
for changes, code in [({"max_selected_bytes": 5}, "selection_refused"),
                      ({"end": 8, "max_selected_bytes": 40}, "selection_refused"),
                      ({"expected_sha256": "0" * 64}, "stale_source"),
                      ({"source": Source("old", "missing", "r1", "user")}, "source_unavailable"),
                      ({"source": Source("old", "note", "r1", "tool")}, "stale_source")]:
    try:
        archive_range_tool(archive, **(settings | changes)).execute()
    except WorldPreconditionError as error:
        assert error.code == code
    else:
        raise AssertionError("disclosed a refused selection")
''')
    assert json.loads(result) == {"kind": "evidence", "source": asdict(NOTE),
                                  "start": 1, "end": 3, "text": "\U0001f680\u00e9"}


def test_only_the_reviewed_range_proposal_can_spend_the_grant(tmp_path):
    path = tmp_path / "archive.sqlite"
    archive = EvidenceStore(path, allowed_scopes=["old", "other"])
    path.rename(tmp_path / "offline.sqlite")
    pin = dict(source=NOTE, binding="team:1", expected_sha256=NOTE_DIGEST, max_selected_bytes=11)
    settings = dict(**pin, start=10, end=21)

    def definition(**changes):
        return archive_range_tool(archive, **(settings | changes))

    for change in [dict(start=True), dict(end=True, start=0), dict(start=-1), dict(end=10),
                   dict(start=11, end=10), dict(end=21.0), dict(max_selected_bytes=True),
                   dict(max_selected_bytes=0), dict(expected_sha256="bad"), dict(binding=" ")]:
        with pytest.raises(ValueError):
            definition(**change)
    with pytest.raises(ScopeDeniedError):
        definition(source=replace(NOTE, scope="denied"))

    grants = GrantStore(tmp_path / "grant.sqlite")
    with TurnStore(tmp_path / "history.sqlite") as store:
        store.create_session("review")

        def proposal(tool, arguments):
            world = WorldTools(session_id="review", store=store, grants=grants, tools=[tool],
                               observations=ToolObservations(), select_grant=lambda call: None)
            assert world.specifications()[0]["name"] == tool.name
            tool.preflight(**arguments)
            return world.proposal(tool.name, arguments)

        approved = proposal(definition(), {})
        grants.create(grant_permission(approved, source="user", user_event_id="event-7",
                                       grant_id="quote-range", now=100, expires_at=200, one_use=True))
        lines = archive_lines_tool(archive, **pin)
        assert lines.binding == ("plaino.archive.lines/1:sha256:"
                                 "ed1bc2b364edd5ca10dd91383fc64446a65cd5efa717f1375e548e0e67faf905")
        assert definition().binding != lines.binding
        other = [proposal(lines, dict(start_line=1, end_line=1, max_bytes=11))]
        other.append(proposal(replace(definition(), binding=lines.binding), {}))
        for change in [dict(start=9), dict(end=22), dict(binding="team:2"), dict(max_selected_bytes=12),
                       dict(expected_sha256="0" * 64), dict(source=replace(NOTE, role="tool")),
                       dict(source=replace(NOTE, key="copy")), dict(source=replace(NOTE, scope="other")),
                       dict(source=replace(NOTE, revision="r2"))]:
            other.append(proposal(definition(**change), {}))
        for candidate in other:
            claim = grants.claim("quote-range", candidate, expected_revision=1, attempt_id="read-1",
                                 call_id="quote-7", now=110)
            assert not claim.allowed and claim.reason == "scope_mismatch"
        assert grants.get("quote-range").grant.consumed_at is None
        assert grants.get_receipt("read-1", "quote-7") is None
    assert not path.exists()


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
from contextlib import closing, nullcontext
from dataclasses import replace
import sqlite3
from plaino.archive_tool import archive_lines_tool, archive_range_tool
from plaino.conversation_context import ConversationBinding, prepare_conversation_context
from plaino.governing_state import GoverningStore
from plaino.grant_store import GrantStore
from plaino.responses import ResponsesClient
from plaino.session import ToolObservations, TurnError, TurnRunner
from plaino.store import TurnStore
from plaino.streaming_store import DurableStreamingTurnError, DurableStreamingTurnRunner
from plaino.tool_permissions import grant_permission
from plaino.world_tools import GrantSelection, WorldTools

endpoint, digest, case, mode, fault, *tools_requested = sys.argv[1:]
name, *owners = tools_requested or ["read_archived_lines"]
direct = owners == ["direct"]
is_range = name == "read_archived_range"
line_case = case.startswith("line_")
ci_case = case in ("exact_ci", "cached_neighbor")
grant_id = "quote-range" if is_range else "quote"
authority = GoverningStore("rules.sqlite", read_only=True).load("catalogue")
assert authority.revision == 2
prompt = "Compare versions."
prepared = prepare_conversation_context(
    ConversationBinding("catalogue", "review", 2), authority=authority,
    current_input=Passage(Source("review", "question", "1", "user"), 0, len(prompt), prompt),
    model="comparison", max_items=2, max_bytes=100, max_request_bytes=4096,
)

class ObservedArchive(EvidenceStore):
    def check_admission(self):
        with TurnStore("history.sqlite", read_only=True) as reader:
            turn, = reader.recover("review")
            admission, = [item for item in turn["effects"] if item["tool_call"]["type"] == "world_admission"]
            assert admission["status"] == "observed" and not reader.messages("review")
            attempt = admission["result"]["evidence"]["attempt_id"]
            receipt = GrantStore("grant.sqlite", read_only=True).get_receipt(attempt, "quote-7")
            assert receipt.grant.consumed_at == 110
            assert receipt.grant.grant_id == grant_id and receipt.revision == 2

    def select(self, source, **arguments):
        with Path("entries").open("a", encoding="utf-8") as entries:
            print(json.dumps(arguments), file=entries)
        self.check_admission()
        assert source == Source("old", "note", "r1", "user")
        if case == "tail":
            with closing(sqlite3.connect("original.sqlite")) as database, database:
                database.execute("UPDATE plaino_evidence_records SET original_text=original_text || ' changed tail'")
        passage = super().select(source, **arguments)
        if case == "cached_neighbor":
            return Passage(source, 6, 17, "Python 3.12")
        if case == "lost_result":
            raise ValueError("unexpected failure after selection")
        return passage

    def select_lines(self, source, **arguments):
        with Path("entries").open("a", encoding="utf-8") as entries:
            print(json.dumps(arguments), file=entries)
        self.check_admission()
        passage = super().select_lines(source, **arguments)
        if line_case:
            assert passage == Passage(Source("old", "release-note", "r1", "user"),
                                      16, 32, "Use Python 3.13\\n")
            if case == "line_oversized":
                return Passage(source, 0, 32, "Use Python 3.12\\nUse Python 3.13\\n")
            fields = {"scope": "restricted", "key": "appendix", "revision": "r2", "role": "assistant"}
            if case != "line_clean":
                field = case.removeprefix("line_")
                changed = fields if case == "line_foreign" else {field: fields[field]}
                return Passage(replace(source, **changed), 0, 16, "CACHED PRIVATE!\\n")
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
    if is_range:
        definition = archive_range_tool(
            archive, source=Source("old", "note", "r1", "user"),
            start=24 if ci_case else 10, end=35 if ci_case else 21,
            binding="team:1", expected_sha256=digest, max_selected_bytes=11,
        )
    else:
        definition = archive_lines_tool(
            archive, source=Source("old", "release-note", "r1", "user") if line_case else
                            Source("old", "discussion", revision, "user"),
            binding="team:1", expected_sha256=digest, max_selected_bytes=16,
        )
    return WorldTools(session_id="review", store=store, grants=grants, tools=[definition],
                      select_grant=lambda call: None if case == "withheld" else GrantSelection(grant_id, 1),
                      observations=observations, clock=lambda: 110)

with TurnStore("history.sqlite") as store:
    tools = world("draft:7")
    if mode == "first":
        store.create_session("review")
        approved = dict(start_line=2, end_line=4 if case == "past_end" else 2,
                        max_bytes=15 if case == "short" else 16)
        proposal = tools.proposal(name, {} if is_range else approved)
        grants.create(grant_permission(proposal, source="user", user_event_id="approval-7",
                                       grant_id=grant_id, now=100, expires_at=200, one_use=True))
    if case == "other_source":
        tools = world("draft:8")
    client = ResponsesClient(endpoint, timeout=5)
    runner = (TurnRunner(client, tools, store, tool_observations=observations) if direct else
              DurableStreamingTurnRunner(client, store, tools=tools, tool_observations=observations))
    if mode == "restart":
        turn, = store.recover("review")
        assert turn["status"] == "needs_reconciliation" and not store.messages("review")
        if line_case:
            read, = [item for item in turn["effects"] if item["call_id"] == "quote-7"]
            assert read["status"] == "unknown" and read["result"] is None
            receipt = grants.get_receipt(read["effect_id"], "quote-7")
            assert receipt.revision == 2 and receipt.grant.grant_id == "quote"
            assert receipt.grant.consumed_at == 110
        if is_range and case == "disconnect":
            read, = [item for item in turn["effects"] if item["tool_call"]["call_id"] == "quote-7"]
            assert read["tool_call"]["name"] == name and read["tool_call"]["arguments"] == "{}"
            assert read["status"] == "observed" and read["result"]["dispatch"]["phase"] == "completed"
            output = read["result"]["result"]
            assert output["call_id"] == "quote-7" and json.loads(output["output"])["text"] == "Python 3.13"
            assert grants.get_receipt(read["effect_id"], "quote-7").revision == 2
            pending, = [item for item in turn["effects"] if item["status"] == "unknown"
                        and item["tool_call"]["type"] == "model_request"]
            assert pending["tool_call"]["arguments"]["input"] == [output]
    expected = ("needs_reconciliation" if mode == "restart" else
                "needs_reconciliation" if line_case and case != "line_clean" else
                {"disconnect": "stream_unknown", "lost_result": "needs_reconciliation",
                 "cached_neighbor": "needs_reconciliation"}.get(case))
    with nullcontext() if direct else tools.bind_stream(runner):
        try:
            runner.run("review", prompt, model="comparison", prepared_context=prepared, authority=authority)
        except (DurableStreamingTurnError, TurnError) as error:
            assert error.code == expected, error.code
        else:
            assert expected is None
    if is_range and mode == "restart":
        assert not observations.events()
        print(turn["status"])
    else:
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


def run_range_turn(tmp_path, installed_host, provider, case):
    original = tmp_path / "original.sqlite"
    archive = EvidenceStore(original, allowed_scopes=["old"])
    archive.archive([Record(NOTE, NOTE_BODY)])
    before = original.read_bytes()
    rules = tmp_path / "rules.sqlite"
    adopt_cli_rule(rules, "Use Python 3.13")
    adopt_cli_rule(rules, "Use Python 3.14")
    current = GoverningStore(rules, read_only=True).load("catalogue")
    base, posts, replies = provider
    endpoint = base.removesuffix("/v1") + "/history/v1"
    arguments = {"start": 0, "source": "other", "grant_id": "quote-range"} if case == "injected" else {}
    call = tool_call("quote-7", "read_archived_range", json.dumps(arguments))
    replies.append(sse_reply(sse_wire(tool_stream(call, identity="parent-7"))))
    answer = RANGE_ANSWER if case == "granted" else "No quote."
    if case != "lost_result":
        replies.append("disconnect" if case == "disconnect" else sse_reply(sse_wire(events("final", answer))))
    observations = json.loads(installed_host(RUN_HOST, endpoint, NOTE_DIGEST, case, "first", "", call["name"]))
    unknown = case in ("disconnect", "lost_result")
    if unknown:
        status = installed_host(RUN_HOST, endpoint, NOTE_DIGEST, case, "restart", "", call["name"])
        assert status == "needs_reconciliation"
    if case == "tail":
        assert archive.get(NOTE).text == NOTE_BODY + " changed tail"
    else:
        assert original.read_bytes() == before
    assert GoverningStore(rules, read_only=True).load("catalogue") == current
    assert [post["path"] for post in posts] == ["/history/v1/responses"] * (1 if case == "lost_result" else 2)
    first = posts[0]["body"]
    assert first["input"] == [{"role": "user", "content": [{"type": "input_text", "text": "Compare versions."}]}]
    assert "previous_response_id" not in first and "3.13" not in json.dumps(first)
    spec, = first["tools"]
    assert spec["name"] == "read_archived_range"
    assert spec["parameters"] == {"type": "object", "properties": {}, "required": [], "additionalProperties": False}
    for post in posts:
        assert post["body"]["instructions"] == "Use Python 3.14"
        assert post["body"]["stream"] is True and post["body"]["tools"] == [spec]
    assert [event["phase"] for event in observations] == [
        "attempted", "failed" if case in ("lost_result", "injected") else "completed"]
    output = observations[-1]["result"]
    assert output["type"] == "function_call_output" and output["call_id"] == "quote-7"
    history = tmp_path / "history.sqlite"
    with TurnStore(history, read_only=True) as store:
        turn, = store.recover("review")
        messages = prepare_conversation_history(store.messages("review"))
    effects = turn["effects"]
    tool, = [item for item in effects if item["tool_call"] == call]
    assert (tool["status"] == "unknown") == (case == "lost_result")
    if case != "lost_result":
        assert tool["result"] == {"result": output, "dispatch": observations[-1]}
        assert posts[1]["body"]["previous_response_id"] == "parent-7"
        assert posts[1]["body"]["input"] == [output]
    models = [item for item in effects if item["tool_call"]["type"] == "model_request"]
    assert [item["tool_call"]["arguments"] for item in models] == [post["body"] for post in posts]
    assert (models[-1]["status"] == "unknown") == (case == "disconnect")
    admitted = case in ("granted", "tail", "disconnect", "lost_result")
    entries = tmp_path / "entries"
    reads = entries.read_text().splitlines() if entries.exists() else []
    assert [json.loads(entry) for entry in reads] == ([{
        "start": 10, "end": 21, "max_selected_bytes": 11, "expected_sha256": NOTE_DIGEST,
    }] if admitted else [])
    grants = GrantStore(tmp_path / "grant.sqlite", read_only=True)
    receipt = grants.get_receipt(tool["effect_id"], "quote-7")
    assert grants.get("quote-range").grant.consumed_at == (110 if admitted else None)
    admissions = [item for item in effects if item["tool_call"]["type"] == "world_admission"]
    if admitted:
        admission, = admissions
        evidence = admission["result"]["evidence"]
        assert evidence["tool"] == call["name"] and evidence["arguments"] == {}
        assert evidence["claim"] == asdict(receipt)
        assert receipt.grant.grant_id == "quote-range" and receipt.revision == 2
    else:
        assert receipt is None and not admissions
    with closing(sqlite3.connect(tmp_path / "grant.sqlite")) as database:
        assert database.execute("SELECT grant_id, call_id, revision FROM plaino_grant_receipts").fetchall() == (
            [("quote-range", "quote-7", 2)] if admitted else [])
    with closing(sqlite3.connect(history)) as database:
        publications, = database.execute(
            "SELECT COUNT(*) FROM events WHERE session_id='review' AND kind='published'").fetchone()
        pending, = database.execute(
            "SELECT COUNT(*) FROM effects WHERE result_json IS NULL AND "
            "json_extract(tool_call_json, '$.type')='model_request'").fetchone()
        assert publications == int(not unknown) and pending == int(case == "disconnect")
        if case in ("granted", "disconnect"):
            assert database.execute("SELECT json_extract(json_extract(result_json, '$.result.output'), '$.text') "
                                    "FROM effects WHERE call_id='quote-7'").fetchall() == [("Python 3.13",)]
    assert (turn["response"] is None) == unknown
    assert messages == ([] if unknown else [{"role": "user", "content": "Compare versions."},
                                            {"role": "assistant", "content": answer}])
    captured = json.dumps([posts, observations, effects, messages])
    for forbidden in ("private", "unrelated", "changed tail", "original.sqlite", "team:1"):
        assert forbidden not in captured
    if case not in ("granted", "disconnect"):
        assert "3.13" not in captured
    if case == "disconnect":
        print(f"{status}: {len(reads)} read, {publications} publications")
    return json.loads(output["output"]), messages


def test_installed_granted_reviewed_archive_range(tmp_path, installed_host, provider):
    result, messages = run_range_turn(tmp_path, installed_host, provider, "granted")
    assert result == PHRASE
    print(messages[-1]["content"])


def test_installed_archive_range_disconnect_on_reentry(tmp_path, installed_host, provider):
    result, messages = run_range_turn(tmp_path, installed_host, provider, "disconnect")
    assert result == PHRASE and not messages


@pytest.mark.parametrize("case,code", [
    ("withheld", "no_grant"), ("injected", "invalid_arguments"),
    ("tail", "stale_source"), ("lost_result", "handler_error"),
])
def test_range_denial_or_failure_discloses_nothing(tmp_path, installed_host, provider, case, code):
    result, _ = run_range_turn(tmp_path, installed_host, provider, case)
    assert result["error"]["code"] == code
    if case == "lost_result":
        assert result["error"]["exception_type"] == "ValueError"


def test_installed_range_checks_reader_results_before_serializing(installed_host):
    result = installed_host(r'''
from dataclasses import replace
from hashlib import sha256
from plaino import Record
from plaino.archive_tool import archive_range_tool

source = Source("old", "note", "r1", "user")
body = "Docs: Python 3.12 | CI: Python 3.13"
good = Passage(source, 24, 35, "Python 3.13")

class CachedArchive(EvidenceStore):
    calls = 0
    returned = good

    def select(self, pin, **arguments):
        self.calls += 1
        assert super().select(pin, **arguments) == good
        return self.returned

archive = CachedArchive("original.sqlite", allowed_scopes=["old"])
archive.archive([Record(source, body)])
tool = archive_range_tool(archive, source=source, binding="archive:1", start=24, end=35,
                          max_selected_bytes=11, expected_sha256=sha256(body.encode()).hexdigest())
tool.preflight()
assert archive.calls == 0
assert tool.execute() == {"kind": "evidence", "source": {
    "scope": "old", "key": "note", "revision": "r1", "role": "user"},
    "start": 24, "end": 35, "text": "Python 3.13"}
bad = [Passage(source, 6, 17, "Python 3.12"), replace(good, text="\u00e9" * 11),
       replace(good, text="\ud800" * 11), {"text": "rejected payload"}]
for field in ("scope", "key", "revision", "role"):
    bad.append(replace(good, source=replace(source, **{field: "rejected payload"})))
for field, value in [("text", "rejected payload"), ("start", 24.0), ("end", 35.0)]:
    malformed = replace(good)
    object.__setattr__(malformed, field, value)
    bad.append(malformed)
for returned in bad:
    archive.returned = returned
    before = archive.calls
    try:
        tool.execute()
    except ValueError as error:
        assert type(error) is ValueError
        assert str(error) == "archive range result does not match approval"
        assert error.__cause__ is None and error.__context__ is None
    else:
        raise AssertionError("disclosed an unapproved result")
    assert archive.calls == before + 1
print("reader results rejected without disclosure")
''')
    assert result == "reader results rejected without disclosure"


def run_ci_range_turn(tmp_path, installed_host, provider, case):
    body = "Docs: Python 3.12 | CI: Python 3.13"
    digest = "ee9c81981813611f81ed590796faa16dc837b0374838bd8cdd98e043e5ea6706"
    assert sha256(body.encode("utf-8")).hexdigest() == digest
    assert body[6:17] == "Python 3.12" and len(body[6:17].encode("utf-8")) == 11
    assert body[24:35] == "Python 3.13" and len(body[24:35].encode("utf-8")) == 11
    original = tmp_path / "original.sqlite"
    EvidenceStore(original, allowed_scopes=["old"]).archive([Record(NOTE, body)])
    before = original.read_bytes()
    rules = tmp_path / "rules.sqlite"
    adopt_cli_rule(rules, "Use Python 3.13")
    adopt_cli_rule(rules, "Use Python 3.14")
    current = GoverningStore(rules, read_only=True).load("catalogue")
    base, posts, replies = provider
    endpoint = base.removesuffix("/v1") + "/history/v1"
    call = tool_call("quote-7", "read_archived_range", "{}")
    replies.append(sse_reply(sse_wire(tool_stream(call, identity="parent-7"))))
    if case == "exact_ci":
        replies.append(sse_reply(sse_wire(events("final", RANGE_ANSWER))))
    observations = json.loads(installed_host(RUN_HOST, endpoint, digest, case, "first", "", call["name"]))
    if case == "cached_neighbor":
        assert installed_host(RUN_HOST, endpoint, digest, case, "restart", "", call["name"]) == "needs_reconciliation"
    assert original.read_bytes() == before
    assert GoverningStore(rules, read_only=True).load("catalogue") == current
    assert [post["path"] for post in posts] == ["/history/v1/responses"] * (2 if case == "exact_ci" else 1)
    first = posts[0]["body"]
    assert first["input"] == [{"role": "user", "content": [{"type": "input_text", "text": "Compare versions."}]}]
    assert "previous_response_id" not in first and "3.13" not in json.dumps(first)
    spec, = first["tools"]
    assert spec["name"] == call["name"]
    assert spec["parameters"] == {"type": "object", "properties": {}, "required": [], "additionalProperties": False}
    for post in posts:
        assert post["body"]["instructions"] == "Use Python 3.14"
        assert post["body"]["stream"] is True and post["body"]["tools"] == [spec]
    assert [event["phase"] for event in observations] == [
        "attempted", "completed" if case == "exact_ci" else "failed"]
    output = observations[-1]["result"]
    assert output["type"] == "function_call_output" and output["call_id"] == "quote-7"
    history = tmp_path / "history.sqlite"
    with TurnStore(history, read_only=True) as store:
        turn, = store.recover("review")
        messages = prepare_conversation_history(store.messages("review"))
    effects = turn["effects"]
    tool, = [item for item in effects if item["tool_call"] == call]
    models = [item for item in effects if item["tool_call"]["type"] == "model_request"]
    assert [item["tool_call"]["arguments"] for item in models] == [post["body"] for post in posts]
    assert all(item["status"] == "observed" for item in models)
    reads = (tmp_path / "entries").read_text().splitlines()
    assert [json.loads(entry) for entry in reads] == [{
        "start": 24, "end": 35, "max_selected_bytes": 11, "expected_sha256": digest}]
    grants = GrantStore(tmp_path / "grant.sqlite", read_only=True)
    receipt = grants.get_receipt(tool["effect_id"], "quote-7")
    assert receipt.revision == 2 and receipt.grant.consumed_at == 110
    admission, = [item for item in effects if item["tool_call"]["type"] == "world_admission"]
    evidence = admission["result"]["evidence"]
    assert evidence["tool"] == call["name"] and evidence["arguments"] == {} and evidence["claim"] == asdict(receipt)
    with closing(sqlite3.connect(tmp_path / "grant.sqlite")) as database:
        assert database.execute("SELECT grant_id, call_id, revision FROM plaino_grant_receipts").fetchall() == [
            ("quote-range", "quote-7", 2)]
    with closing(sqlite3.connect(history)) as database:
        publications, = database.execute(
            "SELECT count(*) FROM events WHERE session_id='review' AND kind='published'").fetchone()
        assert publications == int(case == "exact_ci")
        assert "Python 3.12" not in " ".join(database.iterdump())
        if case == "exact_ci":
            assert database.execute("SELECT json_extract(json_extract(result_json, '$.result.output'), '$.text') "
                                    "FROM effects WHERE call_id='quote-7'").fetchall() == [("Python 3.13",)]
        else:
            assert database.execute("SELECT count(*) FROM effects WHERE call_id='quote-7' "
                                    "AND result_json IS NULL").fetchone() == (1,)
    captured = json.dumps([posts, observations, effects, messages])
    for forbidden in ("Python 3.12", "Docs:", "original.sqlite", "team:1"):
        assert forbidden not in captured
    if case == "exact_ci":
        assert json.loads(output["output"]) == PHRASE | {"start": 24, "end": 35}
        assert tool["result"] == {"result": output, "dispatch": observations[-1]}
        assert posts[1]["body"]["previous_response_id"] == "parent-7" and posts[1]["body"]["input"] == [output]
        assert messages == [{"role": "user", "content": "Compare versions."},
                            {"role": "assistant", "content": RANGE_ANSWER}]
        assert installed_host('''
from plaino.session import prepare_conversation_history
from plaino.store import TurnStore
with TurnStore("history.sqlite", read_only=True) as store:
    print(prepare_conversation_history(store.messages("review"))[-1]["content"])
''') == RANGE_ANSWER
        print(messages[-1]["content"])
    else:
        assert json.loads(output["output"]) == {"error": {
            "code": "handler_error", "message": "Handler raised an exception; effects may have occurred.",
            "exception_type": "ValueError"}}
        assert tool["status"] == "unknown" and tool["result"] is None
        publication, = [item for item in effects if item["tool_call"]["type"] == "stream_publication"]
        assert publication["status"] == "unknown" and turn["response"] is None and not messages
        assert "3.13" not in captured
        print(f"{turn['status']}: {len(reads)} read, {publications} publications")


def test_installed_exact_ci_range_reaches_continuation(tmp_path, installed_host, provider):
    run_ci_range_turn(tmp_path, installed_host, provider, "exact_ci")


def test_installed_cached_neighbor_stops_granted_range(tmp_path, installed_host, provider):
    run_ci_range_turn(tmp_path, installed_host, provider, "cached_neighbor")


def test_installed_lines_admit_plain_results_and_actual_utf8(installed_host):
    result = installed_host(r'''
from dataclasses import asdict, replace
from hashlib import sha256
from plaino import Record
from plaino.archive_tool import archive_lines_tool

source = Source("old", "release-note", "r1", "user")
body = "Use Python 3.12\n\u00e9\U0001f680\n"
good = Passage(source, 16, 19, "\u00e9\U0001f680\n")

class CachedArchive(EvidenceStore):
    calls = 0
    returned = good

    def select_lines(self, pin, **arguments):
        self.calls += 1
        assert super().select_lines(pin, **arguments) == good
        return self.returned

class OtherPassage(Passage):
    pass

class OtherSource(Source):
    pass

class OtherText(str):
    pass

archive = CachedArchive("original.sqlite", allowed_scopes=["old"])
archive.archive([Record(source, body)])
tool = archive_lines_tool(archive, source=source, binding="archive:1", max_selected_bytes=16,
                          expected_sha256=sha256(body.encode()).hexdigest())
arguments = dict(start_line=2, end_line=2, max_bytes=7)
tool.preflight(**arguments)
assert archive.calls == 0
assert tool.execute(**arguments) == {"kind": "evidence", "source": asdict(source),
                                    "start": 16, "end": 19, "text": "\u00e9\U0001f680\n"}
bad = [None, {"text": "rejected payload"}, Record(source, good.text),
       OtherPassage(source, 16, 19, good.text),
       replace(good, source=OtherSource("old", "release-note", "r1", "user")),
       replace(good, text="\ud800xx"), replace(good, text="xx\udfff"),
       Passage(source, 16, 20, "\u00e9" * 4)]
for field in ("scope", "key", "revision", "role"):
    bad.append(replace(good, source=replace(source, **{field: "rejected payload"})))
    malformed_source = replace(source)
    object.__setattr__(malformed_source, field, OtherText(getattr(source, field)))
    bad.append(replace(good, source=malformed_source))
    malformed_source = replace(source)
    object.__delattr__(malformed_source, field)
    bad.append(replace(good, source=malformed_source))
for field, value in [("start", True), ("end", True), ("start", 16.0), ("end", 19.0),
                     ("start", -1), ("end", -1), ("start", 20), ("end", 16),
                     ("text", OtherText(good.text)), ("text", b"bad"), ("text", "bad length")]:
    malformed = replace(good)
    object.__setattr__(malformed, field, value)
    bad.append(malformed)
for field in ("source", "start", "end", "text"):
    malformed = replace(good)
    object.__delattr__(malformed, field)
    bad.append(malformed)
for returned in bad:
    archive.returned = returned
    before = archive.calls
    try:
        tool.execute(**arguments)
    except ValueError as error:
        assert type(error) is ValueError and str(error) == "archive line result does not match approval"
        assert error.__cause__ is None and error.__context__ is None
    else:
        raise AssertionError("disclosed an unapproved result")
    assert archive.calls == before + 1
archive.returned = Passage(source, 0, 16, "Use Python 3.12\n")
assert tool.execute(**(arguments | {"max_bytes": 16}))["text"] == "Use Python 3.12\n"
print("plain line results admitted; source, shape and UTF-8 overflow rejected; line mapping remains trusted")
''')
    assert result == ("plain line results admitted; source, shape and UTF-8 overflow rejected; "
                      "line mapping remains trusted")


def run_line_result_turn(tmp_path, installed_host, provider, owner, case):
    pin = Source("old", "release-note", "r1", "user")
    body = "Use Python 3.12\nUse Python 3.13\n"
    digest = sha256(body.encode("utf-8")).hexdigest()
    original = tmp_path / "original.sqlite"
    EvidenceStore(original, allowed_scopes=["old"]).archive([Record(pin, body)])
    original_before = original.read_bytes()
    rules = tmp_path / "rules.sqlite"
    adopt_cli_rule(rules, "Use Python 3.13")
    adopt_cli_rule(rules, "Use Python 3.14")
    authority = GoverningStore(rules, read_only=True).load("catalogue")
    base, posts, replies = provider
    endpoint = base.removesuffix("/v1") + "/history/v1"
    call = tool_call("quote-7", "read_archived_lines", json.dumps(ARGS))
    valid = case == "line_clean"
    replies.append(completed() | {"id": "parent-7", "output": [call]} if owner == "direct" else
                   sse_reply(sse_wire(tool_stream(call, identity="parent-7"))))
    if valid:
        replies.append(completed(ANSWER) if owner == "direct" else sse_reply(sse_wire(events("final", ANSWER))))
    observations = json.loads(installed_host(RUN_HOST, endpoint, digest, case, "first", "", call["name"], owner))
    assert [post["path"] for post in posts] == ["/history/v1/responses"] * (2 if valid else 1)
    assert posts[0]["body"]["input"] == [{"role": "user", "content": [{
        "type": "input_text", "text": "Compare versions."}]}]
    assert "previous_response_id" not in posts[0]["body"] and "3.13" not in json.dumps(posts[0])
    assert all(post["body"]["instructions"] == "Use Python 3.14" and
               post["body"]["stream"] == (owner == "stream") for post in posts)
    assert [event["phase"] for event in observations] == ["attempted", "completed" if valid else "failed"]
    assert observations[-1]["handler_started"] is True
    output = observations[-1]["result"]
    assert output["type"] == "function_call_output" and output["call_id"] == "quote-7"
    history = tmp_path / "history.sqlite"
    grants_path = tmp_path / "grant.sqlite"
    with TurnStore(history, read_only=True) as store:
        turn, = store.recover("review")
        messages = prepare_conversation_history(store.messages("review"))
    tool, = [effect for effect in turn["effects"] if effect["tool_call"] == call]
    models = [effect for effect in turn["effects"] if effect["tool_call"]["type"] == "model_request"]
    assert len(models) == (2 if valid else 1) and all(effect["status"] == "observed" for effect in models)
    receipt = GrantStore(grants_path, read_only=True).get_receipt(tool["effect_id"], "quote-7")
    assert receipt.revision == 2 and receipt.grant.grant_id == "quote" and receipt.grant.consumed_at == 110
    with closing(sqlite3.connect(grants_path)) as database:
        receipts = database.execute("SELECT grant_id, call_id, revision FROM plaino_grant_receipts").fetchall()
        grants_before = list(database.iterdump())
    assert receipts == [("quote", "quote-7", 2)]
    with closing(sqlite3.connect(history)) as database:
        publications = database.execute(
            "SELECT count(*) FROM events WHERE session_id='review' AND kind='published'").fetchone()[0]
        assert publications == int(valid)
        assert database.execute("SELECT count(*) FROM messages WHERE session_id='review'").fetchone() == (int(valid),)
        assert database.execute("SELECT count(*) FROM effects WHERE call_id='quote-7' "
                                "AND result_json IS NULL").fetchone() == (int(not valid),)
        history_before = list(database.iterdump())
    reads = (tmp_path / "entries").read_text().splitlines()
    assert [json.loads(entry) for entry in reads] == [{"start_line": 2, "end_line": 2,
                                                    "max_selected_bytes": 16, "expected_sha256": digest}]
    if valid:
        assert json.loads(output["output"]) == {"kind": "evidence", "source": asdict(pin),
                                                "start": 16, "end": 32, "text": "Use Python 3.13\n"}
        assert posts[1]["body"]["previous_response_id"] == "parent-7" and posts[1]["body"]["input"] == [output]
        expected_result = output if owner == "direct" else {"result": output, "dispatch": observations[-1]}
        assert tool["result"] == expected_result
        assert messages == [{"role": "user", "content": "Compare versions."},
                            {"role": "assistant", "content": ANSWER}]
        answer = installed_host('''
from plaino.session import prepare_conversation_history
from plaino.store import TurnStore
with TurnStore("history.sqlite", read_only=True) as store:
    print(prepare_conversation_history(store.messages("review"))[-1]["content"])
''')
        assert answer == ANSWER
        print(answer)
    else:
        assert json.loads(output["output"]) == {"error": {
            "code": "handler_error", "message": "Handler raised an exception; effects may have occurred.",
            "exception_type": "ValueError"}}
        assert turn["status"] == "needs_reconciliation" and turn["response"] is None and not messages
        assert tool["status"] == "unknown" and tool["result"] is None
        status = json.loads(installed_host('''
import runpy
extra = ["--durable-stream"] if sys.argv[1] == "stream" else []
sys.argv = ["plaino.cli", "--state", "history.sqlite", "--session-id", "review", "--state-status", *extra]
runpy.run_module("plaino.cli", run_name="__main__")
''', owner))
        retained, = status["turns"]
        assert retained["turn_id"] == turn["turn_id"] and retained["status"] == "needs_reconciliation"
        assert {"effect_id": tool["effect_id"], "call_id": "quote-7", "status": "unknown"} in retained["effects"]
        prior_posts = len(posts)
        for returning_owner in ("direct", "stream"):
            assert json.loads(installed_host(RUN_HOST, endpoint, digest, case, "restart", "",
                                            call["name"], returning_owner)) == []
        assert len(posts) == prior_posts and (tmp_path / "entries").read_text().splitlines() == reads
        with closing(sqlite3.connect(history)) as database:
            assert list(database.iterdump()) == history_before
        with closing(sqlite3.connect(grants_path)) as database:
            assert list(database.iterdump()) == grants_before
        rows = [statement for statement in history_before + grants_before if statement.startswith("INSERT")]
        captured = json.dumps([posts, observations, rows, status])
        for forbidden in ("CACHED PRIVATE!", "restricted", "appendix", "r2", "assistant", "Use Python 3.12", "Use Python 3.13"):
            assert forbidden not in captured
        raw_history = history.read_bytes()
        for forbidden in (b"CACHED PRIVATE!", b"restricted", b"appendix", b"r2", b"Use Python 3.12", b"Use Python 3.13",
                          b'"role":"assistant"', b'"role": "assistant"'):
            assert forbidden not in raw_history
        print(f"{retained['status']}: {len(reads)} read, {len(receipts)} receipt, {publications} publications; "
              f"reentry requests={len(posts) - prior_posts}")
    assert original.read_bytes() == original_before
    assert GoverningStore(rules, read_only=True).load("catalogue") == authority


@pytest.mark.parametrize("owner", ["direct", "stream"])
def test_installed_archive_line_result_keeps_approved_pin(tmp_path, installed_host, provider, owner):
    run_line_result_turn(tmp_path, installed_host, provider, owner, "line_clean")


@pytest.mark.parametrize("owner", ["direct", "stream"])
@pytest.mark.parametrize("case", ["line_scope", "line_key", "line_revision", "line_role", "line_foreign", "line_oversized"])
def test_installed_invalid_archive_line_result_fences_reentry(tmp_path, installed_host, provider, owner, case):
    run_line_result_turn(tmp_path, installed_host, provider, owner, case)
