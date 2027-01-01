"""Restart a real interrupted CLI reconciliation against a scripted SSE peer."""

from contextlib import closing
from dataclasses import replace
from hashlib import sha256
import json
from shutil import copyfile
import sqlite3
import subprocess
import sys

import pytest

from plaino.reconciliation_resume import IncompleteMarker, finish_incomplete_marker, inspect_incomplete_marker
from plaino.store import TurnStore
from test_cli import adopt_cli_rule, installed_cli, provider, saved_state_snapshot, sse_reply, sse_wire, stream_events
from test_cli_reentry import assert_fenced, inspect_status, terminal


WINDOW = {"limit": 1, "max_effects": 4, "max_bytes": 1_000_000}
FAULT = """
CREATE TRIGGER interrupt_marker BEFORE INSERT ON events
WHEN NEW.kind='observation' AND EXISTS (
    SELECT 1 FROM effects WHERE effect_id=NEW.effect_id
    AND json_extract(tool_call_json,'$.type')='stream_reconciliation'
)
BEGIN SELECT RAISE(ABORT, 'marker interrupted'); END
"""


def execute(state, statement):
    with closing(sqlite3.connect(state)) as connection, connection:
        connection.execute(statement)


@pytest.fixture
def interrupted(tmp_path, terminal, provider):
    return interrupt_reconciliation(tmp_path, terminal, provider)


def interrupt_reconciliation(tmp_path, terminal, provider, *, sparse_item=False, snapshot=None, events=None):
    state, rules = tmp_path / "resume.sqlite", tmp_path / "rules.sqlite"
    adopt_cli_rule(rules, "Use Python 3.13")
    if events is None:
        events = stream_events("Unfinished preview", status="incomplete")
    if sparse_item:
        events.insert(1, {"type": "response.api_call.metrics", "remaining": 30})
        events.insert(1, {"type": "provider.api_calls_remaining", "remaining": 30})
        events.insert(1, {"type": "response.in_progress", "response": {"id": "resp_fixture",
                          "output": [{"id": "msg_fixture", "type": "message"}]}})
        events.insert(2, {"type": "provider.opaque", "output_index": 0,
                          "item": {"id": "msg_fixture", "type": "reasoning"}})
        events.insert(-1, {"type": "response.output_item.done", "output_index": 0,
                           "item": {"id": "msg_fixture", "status": "incomplete"}})
    if snapshot is not None:
        events.insert(1, snapshot)
    provider[2].append(sse_reply(sse_wire(events)))
    first = terminal(state, prompt="Old question?", rules=rules)
    preview = "Unfinished preview" if any(event["type"] == "response.output_text.delta" for event in events) else ""
    assert (first.returncode, first.stdout) == (1, preview)
    assert "displayed text is partial" in first.stderr
    turn, = inspect_status(terminal, state)
    model, publication, diagnostic = turn["effects"]
    receipt = {
        "session_id": "chat", "turn_id": turn["turn_id"],
        "effect_ids": [model["effect_id"], publication["effect_id"]],
        "provider": {"status": "incomplete", "response_id": "resp_fixture", "readback_id": "lookup-5"},
        "publication": {"status": "not_published"},
        "authority": {"actor": "operator", "decision": "allow_new_turn"},
    }
    source = tmp_path / "original.json"
    source.write_text(json.dumps(receipt), encoding="utf-8")
    execute(state, FAULT)
    stopped = terminal(state, "--reconcile-turn", turn["turn_id"], "--reconciliation", source)
    assert stopped.returncode == 1 and "not fully recorded" in stopped.stderr
    execute(state, "DROP TRIGGER interrupt_marker")
    pending, = assert_fenced(terminal, state, rules)
    assert pending["status"] == "needs_reconciliation" and pending["turn_id"] == turn["turn_id"]
    assert [effect["status"] for effect in pending["effects"]] == ["observed"] * 3 + ["unknown"]
    marker_id = pending["effects"][-1]["effect_id"]
    with closing(sqlite3.connect(state)) as connection:
        rows = connection.execute("SELECT effect_id, result_json FROM effects ORDER BY rowid").fetchall()
        assert [identity for identity, result in rows] == [*receipt["effect_ids"], diagnostic["effect_id"], marker_id]
        assert [json.loads(result) for identity, result in rows[:2]] == [
            {"schema": "plaino.streaming.reconciliation/1", "evidence": receipt}
        ] * 2
        assert rows[-1][1] is None
        assert connection.execute("SELECT count(*) FROM messages").fetchone() == (0,)
    assert len(provider[1]) == 1
    selection = {"session_id": "chat", "turn_id": turn["turn_id"], "marker_id": marker_id}
    return state, rules, selection, receipt


HOST = """
import json, sys
from dataclasses import asdict
sys.path.insert(0, sys.argv[1])
from plaino.store import TurnStore
from plaino.reconciliation_resume import IncompleteMarker, inspect_incomplete_marker, finish_incomplete_marker

options = json.load(sys.stdin)
reviewed = options.pop('reviewed', None)
with TurnStore(sys.argv[2], read_only=reviewed is None) as store:
    if reviewed is None:
        print(json.dumps(asdict(inspect_incomplete_marker(store, **options))))
    else:
        finish_incomplete_marker(store, IncompleteMarker(**reviewed), **options)
"""


@pytest.mark.parametrize("metadata", [
    pytest.param({"type": "provider.usage", "response_id": None}, id="null-top-response-id"),
    pytest.param({"type": "provider.usage", "response": {"id": None}}, id="null-nested-response-id"),
    pytest.param({"type": "response.in_progress", "response": {"id": "resp_fixture", "output": [
        {"id": "msg_fixture", "type": "message", "call_id": None}]}}, id="null-message-call-id"),
    {"type": "provider.usage", "response": {"output": 7}},
    {"type": "provider.usage", "response": {"output": 7, "status": "provider-final"}},
    pytest.param({"type": "provider.usage", "item": {"type": "quota", "remaining": 30}}, id="opaque-no-id"),
    pytest.param({"type": "provider.usage", "item_id": "msg_fixture", "item": {"type": "quota"}}, id="opaque-top-id"),
    *[pytest.param({"type": f"response.output_item.{phase}", "output_index": 0, **identity,
                   "item": {"status": "incomplete", **nested}}, id=f"declaration-{phase}-{placement}")
      for phase in ("added", "done") for placement, identity, nested in (
          ("top", {"item_id": "msg_fixture"}, {}), ("nested", {}, {"id": "msg_fixture"}))],
    *[pytest.param({"type": "provider.usage", "item": {"id": "msg_fixture", field: "metadata"}}, id=f"opaque-{field}")
      for field in ("name", "arguments", "input")],
])
def test_finish_incomplete_reply_marker_after_restart(tmp_path, installed_cli, terminal, provider, metadata):
    state, rules, selection, receipt = interrupt_reconciliation(tmp_path, terminal, provider, sparse_item=True,
        snapshot=metadata)
    destination, target = installed_cli
    posts, replies = provider[1:]
    def host(**options):
        return subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-W", "error", "-c", HOST, target, state],
            cwd=destination, input=json.dumps({**WINDOW, **options}), capture_output=True,
            encoding="utf-8", timeout=15,
        )

    original = saved_state_snapshot(state)
    inspected = host(**selection)
    assert (inspected.returncode, inspected.stderr) == (0, "")
    reviewed = json.loads(inspected.stdout)
    assert reviewed == {
        **selection, "model_id": receipt["effect_ids"][0], "publication_id": receipt["effect_ids"][1],
        "diagnostic_id": original[1]["effects"][2][0], "response_id": "resp_fixture",
        "provider_status": "incomplete", "readback_id": "lookup-5", "publication_status": "not_published",
        "actor": "operator", "decision": "allow_new_turn", "snapshot_sha256": reviewed["snapshot_sha256"],
    }
    assert len(reviewed["snapshot_sha256"]) == 64
    wrong = {**receipt, "provider": {**receipt["provider"], "readback_id": "other"}}
    rejected = host(reviewed=reviewed, receipt=wrong)
    assert rejected.returncode == 1 and "ValueError: Review or original receipt" in rejected.stderr
    assert saved_state_snapshot(state) == original and len(posts) == 1
    execute(state, FAULT)
    failed = host(reviewed=reviewed, receipt=receipt)
    assert failed.returncode == 1 and "sqlite3.IntegrityError: marker interrupted" in failed.stderr
    execute(state, "DROP TRIGGER interrupt_marker")
    assert saved_state_snapshot(state) == original and len(posts) == 1
    finished = host(reviewed=reviewed, receipt=receipt)
    assert (finished.returncode, finished.stdout, finished.stderr) == (0, "", "")
    settled = saved_state_snapshot(state)
    repeated = host(reviewed=reviewed, receipt=receipt)
    assert repeated.returncode == 1 and "ValueError: Expected only" in repeated.stderr
    assert saved_state_snapshot(state) == settled
    turn, = inspect_status(terminal, state)
    assert turn["status"] == "reconciled" and turn["turn_id"] == selection["turn_id"]
    assert all(effect["status"] == "observed" for effect in turn["effects"])
    assert len(posts) == 1
    assert settled[1]["messages"] == [] and settled[1]["turns"] == original[1]["turns"]
    assert settled[1]["effects"][:-1] == original[1]["effects"][:-1]
    assert settled[1]["events"][:-1] == original[1]["events"]
    adopt_cli_rule(rules, "Use Python 3.14")
    answer = "New answer under 3.14."
    replies.append(sse_reply(sse_wire(stream_events(answer))))
    new = terminal(state, prompt="New question?", rules=rules)
    assert (new.returncode, new.stdout, new.stderr) == (0, answer + "\n", "")
    assert [post["path"] for post in posts] == ["/resume/v1/responses"] * 2
    assert posts[0]["body"]["instructions"] == "Use Python 3.13"
    assert posts[1]["body"] == {
        "model": "fixture-model", "stream": True, "instructions": "Use Python 3.14",
        "input": [{"role": "user", "content": [{"type": "input_text", "text": "New question?"}]}],
    }
    with closing(sqlite3.connect(state)) as connection:
        marker, = connection.execute(
            "SELECT effect_id, result_json FROM effects WHERE json_extract(tool_call_json,'$.type')"
            "='stream_reconciliation'"
        )
        assert marker[0] == selection["marker_id"]
        assert json.loads(marker[1]) == {"schema": "plaino.streaming.reconciliation/1", "evidence": receipt}
        assert connection.execute("SELECT payload_json FROM events WHERE effect_id=? AND kind='observation'",
                                  (marker[0],)).fetchall() == [(marker[1],)]
        assert connection.execute("SELECT response_json FROM turns WHERE turn_id=?",
                                  (selection["turn_id"],)).fetchone() == (None,)
        (content,), = connection.execute("SELECT content FROM messages WHERE session_id='chat'")
        assert json.loads(content)["messages"] == [
            {"role": "user", "content": "New question?"}, {"role": "assistant", "content": answer},
        ]


def test_bounded_review_and_lost_observation_acknowledgement(interrupted):
    state, _, selection, receipt = interrupted
    before = saved_state_snapshot(state)
    with TurnStore(state) as store:
        reviewed = inspect_incomplete_marker(store, **selection, **WINDOW)
        for change in ({"max_bytes": 1}, {"max_effects": 3}, {"after_id": 1}, {"upper_id": 0},
                       {"session_id": "other"}, {"turn_id": "other"}, {"marker_id": reviewed.model_id}):
            with pytest.raises(ValueError):
                inspect_incomplete_marker(store, **{**selection, **WINDOW, **change})
        with pytest.raises(ValueError, match="max_effects"):
            finish_incomplete_marker(store, reviewed, receipt=receipt, **{**WINDOW, "max_effects": 3})
        with pytest.raises(ValueError, match="Review"):
            finish_incomplete_marker(store, replace(reviewed, actor="new"), receipt=receipt, **WINDOW)
    assert saved_state_snapshot(state) == before

    class LostAcknowledgement(TurnStore):
        def record_observation(self, turn_id, effect_id, result):
            super().record_observation(turn_id, effect_id, result)
            raise OSError("acknowledgement lost")

    with LostAcknowledgement(state) as store, pytest.raises(OSError, match="acknowledgement lost"):
        finish_incomplete_marker(store, reviewed, receipt=receipt, **WINDOW)
    with TurnStore(state) as store:
        turn, = store.recovery_page("chat", **WINDOW)["rows"]
        marker = turn["effects"][-1]
        assert marker["effect_id"] == reviewed.marker_id and marker["status"] == "observed"
        assert marker["result"] == turn["effects"][0]["result"]
        with pytest.raises(ValueError, match="outstanding"):
            finish_incomplete_marker(store, reviewed, receipt=receipt, **WINDOW)
    after = saved_state_snapshot(state)[1]
    assert after["events"][:-1] == before[1]["events"] and not after["messages"]


@pytest.mark.parametrize(("mutation", "error"), [
    pytest.param("'$.output_events[2].event_type','response.completed',"
        "'$.output_events[2].response_status','completed'",
        "does not match the retained stream", id="contradictory-terminal"),
    pytest.param("'$.output_events[1].event.kind','tool_proposal',"
        "'$.output_events[1].event_type','response.function_call_arguments.delta'",
        "does not match the retained stream", id="contradictory-tool-proposal"),
    pytest.param("'$.raw_evidence[#-1].response.output[0].id','other-item'",
        "terminal item identity does not match stream", id="conflicting-item-identity"),
])
def test_conflicting_stream_evidence_leaves_marker_unknown(interrupted, terminal, provider, tmp_path, mutation, error):
    state, rules, selection, receipt = interrupted
    with TurnStore(state, read_only=True) as store:
        reviewed = inspect_incomplete_marker(store, **selection, **WINDOW)

    altered = copyfile(state, tmp_path / "conflicting-stream.sqlite")
    observation = "$.arguments.observation"
    execute(altered, "UPDATE effects SET tool_call_json=json_set(tool_call_json,"
            f"'{observation}',json_set(json_extract(tool_call_json,'{observation}'),{mutation})) WHERE rowid=3")
    before = saved_state_snapshot(altered)
    with TurnStore(altered, read_only=True) as store, pytest.raises(ValueError, match=error):
        inspect_incomplete_marker(store, **selection, **WINDOW)
    with TurnStore(altered) as store, pytest.raises(ValueError, match=error):
        finish_incomplete_marker(store, reviewed, receipt=receipt, **WINDOW)
    assert saved_state_snapshot(altered) == before
    turn, = assert_fenced(terminal, altered, rules)
    assert turn["status"] == "needs_reconciliation" and turn["effects"][-1]["status"] == "unknown"
    assert len(provider[1]) == 1


@pytest.mark.parametrize("item", [
    {"id": "msg_fixture", "type": "message", "call_id": "call_7"},
    {"id": "msg_fixture", "call_id": "call_7", "name": "write_file", "arguments": "{}"},
    {"id": "different", "type": "message"},
    {"id": "msg_fixture", "type": "reasoning"},
    {"id": "msg_fixture", "type": "function_call"},
    {"id": "msg_fixture", "type": "custom_tool_call"},
    "response.web_search_call.in_progress", "response.code_interpreter_call_code.delta",
    "response.mcp_list_tools.completed", "response.mcp_call.in_progress",
])
def test_conflicting_progress_snapshot_never_finishes(tmp_path, terminal, provider, item):
    snapshot = {"type": "response.in_progress", "response": {"id": "resp_fixture", "output": [item]}}
    if isinstance(item, str):
        snapshot = {"type": item}
    state, rules, selection, receipt = interrupt_reconciliation(tmp_path, terminal, provider, snapshot=snapshot)
    assert_refused(state, rules, selection, receipt, terminal, provider)


@pytest.mark.parametrize(("phase", "part"), [("added", "output_text"), ("done", "refusal")])
def test_content_part_cannot_retype_progress_snapshot(tmp_path, terminal, provider, phase, part):
    events = stream_events("", status="incomplete")
    events.pop(1)
    events[-1]["response"]["output"][0].pop("type")
    events.insert(1, {"type": f"response.content_part.{phase}", "item_id": "msg_fixture",
                      "output_index": 0, "content_index": 0, "part": {"type": part}})
    snapshot = {"type": "response.in_progress", "response": {"id": "resp_fixture",
                "output": [{"id": "msg_fixture", "type": "reasoning"}]}}
    state, rules, selection, receipt = interrupt_reconciliation(
        tmp_path, terminal, provider, snapshot=snapshot, events=events)
    assert_refused(state, rules, selection, receipt, terminal, provider)


@pytest.mark.parametrize("kind", ["response.created", "response.queued", "response.in_progress"])
@pytest.mark.parametrize("response", [{"output": 7}, {"status": "completed"}])
def test_malformed_real_snapshot_never_finishes(tmp_path, terminal, provider, kind, response):
    snapshot = {"type": kind, "response": {"id": "resp_fixture", **response}}
    state, rules, selection, receipt = interrupt_reconciliation(tmp_path, terminal, provider, snapshot=snapshot)
    assert_refused(state, rules, selection, receipt, terminal, provider)


def assert_refused(state, rules, selection, receipt, terminal, provider):
    before = saved_state_snapshot(state)
    with TurnStore(state, read_only=True) as store:
        row, = store.recovery_page("chat", **WINDOW)["rows"]
        model, publication, diagnostic, marker = row["effects"]
        candidate = IncompleteMarker(
            **selection, model_id=model["effect_id"], publication_id=publication["effect_id"],
            diagnostic_id=diagnostic["effect_id"], response_id="resp_fixture", provider_status="incomplete",
            readback_id="lookup-5", publication_status="not_published", actor="operator", decision="allow_new_turn",
            snapshot_sha256=sha256(json.dumps(row, sort_keys=True, ensure_ascii=False,
                                             separators=(",", ":")).encode()).hexdigest(),
        )
        with pytest.raises(ValueError, match="tool evidence|Conflicting stream"):
            inspect_incomplete_marker(store, **selection, **WINDOW)
    with TurnStore(state) as store, pytest.raises(ValueError, match="tool evidence|Conflicting stream"):
        finish_incomplete_marker(store, candidate, receipt=receipt, **WINDOW)
    assert saved_state_snapshot(state) == before
    assert_fenced(terminal, state, rules)
    assert len(provider[1]) == 1


def test_conflicts_and_stale_review_never_finish(interrupted, tmp_path):
    state, _, selection, receipt = interrupted
    with TurnStore(state, read_only=True) as store:
        reviewed = inspect_incomplete_marker(store, **selection, **WINDOW)
    corruptions = [
        "UPDATE turns SET request_json=json_remove(request_json,'$.limits')",
        "UPDATE turns SET request_json=json_set(request_json,'$.limits',NULL)",
        "UPDATE turns SET request_json=json_remove(request_json,'$.limits.max_events')",
        *[f"UPDATE turns SET request_json=json_set(request_json,'$.limits.{name}',1)"
          for name in ("max_events", "max_event_chars", "max_raw_evidence_chars", "max_output_events",
                       "max_output_chars", "max_depth", "max_nodes")],
        *["UPDATE effects SET tool_call_json=" + expression + " WHERE rowid=3" for expression in (
            "json_remove(tool_call_json,'$.arguments.observation.telemetry')",
            "json_remove(tool_call_json,'$.arguments.observation.telemetry.event_count')",
            "json_set(tool_call_json,'$.arguments.observation.cleanup_error','stream_close_failure')",
            "json_set(tool_call_json,'$.arguments.observation.telemetry.event_counts',"
            "json('{\"response.created\":1,\"response.function_call_arguments.delta\":1,\"response.incomplete\":1}'))",
            "json_set(tool_call_json,'$.arguments.observation.telemetry.event_counts',"
            "json('{\"response.created\":1,\"response.output_text.delta\":1,\"response.completed\":1}'))",
        )],
        "UPDATE turns SET response_json='{}'",
        "UPDATE turns SET request_json=json_set(request_json,'$.request.tools',json('[]'))",
        "UPDATE effects SET result_json=NULL WHERE rowid=2",
        "UPDATE effects SET result_json=json_set(result_json,'$.evidence.provider.readback_id','other') WHERE rowid=2",
        "UPDATE effects SET result_json=json_set(result_json,'$.evidence.effect_ids',json('[1,2]')) WHERE rowid<3",
        "UPDATE effects SET result_json=json_set(result_json,'$.evidence.authority.actor',' ') WHERE rowid<3",
        "UPDATE effects SET result_json=json_set(result_json,'$.evidence.authority.decision','deny') WHERE rowid<3",
        "UPDATE effects SET result_json=json_set(result_json,'$.evidence.publication.status','published') WHERE rowid<3",
        "UPDATE effects SET result_json='{}' WHERE rowid=3",
        "UPDATE effects SET call_id='wrong' WHERE rowid=4",
        "UPDATE effects SET tool_call_json=json_set(tool_call_json,'$.name','other') WHERE rowid=4",
        "UPDATE effects SET tool_call_json=json_set(tool_call_json,'$.arguments.model','other') WHERE rowid=1",
        "UPDATE effects SET tool_call_json=json_set(tool_call_json,'$.arguments.model_effect_id','other') WHERE rowid=2",
        "UPDATE effects SET tool_call_json=json_set(tool_call_json,'$.arguments.model_effect_id','other') WHERE rowid=3",
        *["UPDATE effects SET tool_call_json=json_set(tool_call_json,"
          f"'$.arguments.observation.raw_evidence{path}','other') WHERE rowid=3"
          for path in ("[0].response_id", "[0].response.id", "[#-1].response.id")],
        "UPDATE effects SET tool_call_json=json_set(tool_call_json,"
        "'$.arguments.observation.raw_evidence[#-1].response.output[0].type','function_call') WHERE rowid=3",
        "UPDATE effects SET rowid=5 WHERE rowid=3",
        "INSERT INTO effects SELECT 'extra',turn_id,'extra','{}',NULL FROM turns",
    ]
    window = {**WINDOW, "max_effects": 5}
    for index, change in enumerate(corruptions):
        altered = copyfile(state, tmp_path / f"conflict-{index}.sqlite")
        execute(altered, change)
        before = saved_state_snapshot(altered)
        with TurnStore(altered) as store:
            row, = store.recovery_page("chat", **window)["rows"]
            candidate = replace(reviewed, snapshot_sha256=sha256(json.dumps(
                row, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest())
            with pytest.raises(ValueError):
                inspect_incomplete_marker(store, **selection, **window)
            with pytest.raises(ValueError):
                finish_incomplete_marker(store, candidate, receipt=receipt, **window)
        assert saved_state_snapshot(altered) == before, change

    execute(state, "UPDATE turns SET request_json=json_set(request_json,'$.limits.max_events',987)")
    changed = saved_state_snapshot(state)
    with TurnStore(state) as store:
        current = inspect_incomplete_marker(store, **selection, **WINDOW)
        assert current == replace(reviewed, snapshot_sha256=current.snapshot_sha256)
        assert current.snapshot_sha256 != reviewed.snapshot_sha256
        with pytest.raises(ValueError, match="Review"):
            finish_incomplete_marker(store, reviewed, receipt=receipt, **WINDOW)
    assert saved_state_snapshot(state) == changed
