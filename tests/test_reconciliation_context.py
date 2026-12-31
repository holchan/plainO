"""A reconciled reply is selected evidence, never a past assistant answer."""

import copy
from contextlib import closing
import inspect
import json
import os
import sqlite3
import subprocess
import sys

import pytest

from plaino.context import Passage, Source
from plaino.reconciliation_context import read_reconciled_effect
from test_cli import adopt_cli_rule, installed_cli, provider, sse_reply, sse_wire, stream_events


def reconciled_row():
    session_id, turn_id = "chat", "turn-1"
    model_call, publication_call = f"{turn_id}:model:0", f"{turn_id}:publication"
    request = {"model": "fixture", "input": [{"role": "user", "content": "Old question"}], "stream": True}
    evidence = {
        "session_id": session_id, "turn_id": turn_id,
        "effect_ids": ["model-1", "publish-1"],
        "provider": {"status": "incomplete", "response_id": "resp-1", "readback_id": "retained-\u00e9", "extra": "private"},
        "publication": {"status": "not_published"},
        "authority": {"actor": "operator", "decision": "allow_new_turn"},
    }
    receipt = {"schema": "plaino.streaming.reconciliation/1", "evidence": evidence}
    model = {"effect_id": "model-1", "call_id": model_call,
             "tool_call": {"type": "model_request", "name": "responses.stream",
                           "call_id": model_call, "arguments": copy.deepcopy(request)},
             "status": "observed", "result": receipt}
    publication = {"effect_id": "publish-1", "call_id": publication_call,
                   "tool_call": {"type": "stream_publication", "name": "stream.publish", "call_id": publication_call,
                                 "arguments": {"model_effect_id": "model-1"}},
                   "status": "observed", "result": receipt}
    observation = {"schema": "plaino.streaming.observation/1", "status": "incomplete",
                   "terminal_status": "incomplete", "response_id": "resp-1",
                   "raw_evidence": [{"type": "response.incomplete",
                                     "response": {"id": "resp-1", "status": "incomplete",
                                                   "output": [{"type": "message", "text": "private preview"}]}}]}
    diagnostic_call = f"{turn_id}:evidence:evidence-1"
    diagnostic = {"effect_id": "evidence-1", "call_id": diagnostic_call,
                  "tool_call": {"type": "stream_evidence", "name": "stream.evidence", "call_id": diagnostic_call,
                                "arguments": {"model_effect_id": "model-1", "observation": observation}},
                  "status": "observed", "result": {"type": "stream_evidence_recorded"}}
    marker_call = f"{turn_id}:reconcile:reconcile-1"
    marker = {"effect_id": "reconcile-1", "call_id": marker_call,
              "tool_call": {"type": "stream_reconciliation", "name": "stream.reconcile",
                            "call_id": marker_call, "arguments": {}},
              "status": "observed", "result": receipt}
    return {"id": 1, "session_id": session_id, "turn_id": turn_id, "status": "reconciled",
            "request": {"schema": "plaino.streaming.proposal/1", "request": request},
            "response": None, "effects": [model, publication, diagnostic, marker]}


def project(row, *, max_effects=4, max_bytes=512):
    return read_reconciled_effect(row, session_id="chat", turn_id="turn-1",
                                  max_effects=max_effects, max_bytes=max_bytes)


def test_projects_only_bounded_reconciliation_fact_with_marker_provenance():
    row = reconciled_row()
    before = copy.deepcopy(row)
    expected = ('{"response_id":"resp-1","status":"incomplete","publication":"not_published",'
                '"readback_id":"retained-\u00e9"}')
    size = len(expected.encode("utf-8"))
    assert project(row, max_bytes=size) == Passage(
        Source("chat", "turn-1", "reconcile-1", "tool"), 0, len(expected), expected,
    )
    with pytest.raises(ValueError, match="max_bytes"):
        project(row, max_bytes=size - 1)
    with pytest.raises(ValueError, match="max_effects"):
        project(row, max_effects=3)
    assert row == before


@pytest.mark.parametrize("change", [
    lambda row: row.update(session_id="other"),
    lambda row: row.update(turn_id="foreign"),
    lambda row: row.update(status="needs_reconciliation"),
    lambda row: row.update(response={"text": "published"}),
    lambda row: row.pop("response"),
    lambda row: row["effects"].pop(),
    lambda row: row["effects"].append(copy.deepcopy(row["effects"][0])),
    lambda row: row["request"]["request"].update(tools=[]),
    lambda row: row["effects"][0]["tool_call"]["arguments"].update(fragment="extra"),
    lambda row: row["effects"][0].update(call_id="foreign-call"),
    lambda row: row["effects"][1].update(effect_id="model-1"),
    lambda row: row["effects"][1]["tool_call"].update(type="tool_call"),
    lambda row: row["effects"][1]["tool_call"]["arguments"].update(model_effect_id="other"),
    lambda row: row["effects"][2].update(result={}),
    lambda row: row["effects"][2]["tool_call"].update(arguments=None),
    lambda row: row["effects"][2]["tool_call"]["arguments"]["observation"]["raw_evidence"][-1]
        .update(type="response.completed"),
    lambda row: row["effects"][2]["tool_call"]["arguments"]["observation"]["raw_evidence"][-1]
        ["response"].update(output=[{"type": "function_call"}]),
    lambda row: row["effects"][3].update(status="unknown"),
    lambda row: row["effects"][3]["result"]["evidence"]["provider"].update(response_id="foreign"),
    lambda row: row["effects"][3]["result"]["evidence"]["effect_ids"].reverse(),
    lambda row: row["effects"][3]["result"]["evidence"]["authority"].update(decision="deny"),
    lambda row: row["effects"][3]["result"]["evidence"]["publication"].update(status="published"),
    lambda row: row["effects"][0].update(result={"different": True}),
    lambda row: row["effects"][1].pop("result"),
])
def test_rejects_malformed_ambiguous_or_unmatched_reconciliation_rows(change):
    row = reconciled_row()
    change(row)
    with pytest.raises(ValueError) as rejected:
        project(row, max_effects=8)
    assert "private" not in str(rejected.value)


def test_rejects_duplicate_terminal_and_embedded_tool_call_even_when_links_match():
    row = reconciled_row()
    raw = row["effects"][2]["tool_call"]["arguments"]["observation"]["raw_evidence"]
    raw.append(raw[0])
    with pytest.raises(ValueError):
        project(row)

    row = reconciled_row()
    request = row["request"]["request"]
    request["input"][0]["content"] = [{"type": "function_call", "name": "private"}]
    row["effects"][0]["tool_call"]["arguments"] = copy.deepcopy(request)
    with pytest.raises(ValueError):
        project(row)


def test_checks_only_protocol_links_across_the_entire_retained_stream():
    row = reconciled_row()
    expected = project(row)
    foreign = {"previous_response_id": "private-parent", "response_id": "private-response"}
    request = row["request"]["request"]
    request["input"][0]["content"] = json.dumps(foreign)
    row["effects"][0]["tool_call"]["arguments"] = copy.deepcopy(request)
    raw = row["effects"][2]["tool_call"]["arguments"]["observation"]["raw_evidence"]
    created = {"id": "resp-1", "previous_response_id": None, "metadata": foreign}
    item = {"type": "reasoning", "response_id": "resp-1"}
    terminal = raw[-1]["response"]
    message = terminal["output"][0]
    message.update(response_id="resp-1", text=json.dumps(foreign))
    raw[:0] = [{"type": "response.created", "response": created},
               {"type": "response.output_item.done", "item": item}]
    assert project(row) == expected

    for target, field in ((created, "previous_response_id"), (terminal, "previous_response_id"),
                          (item, "response_id"), (message, "response_id")):
        with pytest.MonkeyPatch.context() as change:
            change.setitem(target, field, foreign[field])
            with pytest.raises(ValueError) as rejected:
                project(row)
            assert "private" not in str(rejected.value)


def returning_host():
    import json
    import sys
    from plaino.context import Passage, Source
    from plaino.context_budget import OptionalEvidence
    from plaino.conversation_context import ConversationBinding, prepare_conversation_context
    from plaino.governing_state import GoverningStore
    from plaino.reconciliation_context import read_reconciled_effect
    from plaino.responses import ResponsesClient
    from plaino.session import prepare_conversation_history
    from plaino.store import TurnStore
    from plaino.streaming_store import DurableStreamingTurnRunner

    state, rules, url, turn_id, phase = sys.argv[1:]
    client = ResponsesClient(url, api_key="fixture-key")
    with TurnStore(state, read_only=True) as store:
        runner = DurableStreamingTurnRunner(client, store)
        row, = runner.recovery_page("chat", limit=1, max_effects=4, max_bytes=1_000_000)["rows"]
        assert prepare_conversation_history(store.messages("chat")) == []
    try:
        fact = read_reconciled_effect(row, session_id="chat", turn_id=turn_id,
                                      max_effects=4, max_bytes=512)
    except ValueError:
        assert phase == "pending" and row["status"] == "needs_reconciliation"
        print("projection blocked")
        return
    assert phase == "follow-up" and row["status"] == "reconciled"
    authority = GoverningStore(rules, read_only=True).load("catalogue")
    question = Passage(Source("chat", "current", "new", "user"), 0, 18, "Which version now?")
    quote = Passage(Source("chat", "archive", "1", "assistant"), 0, 13, "Optional note")

    def prepare(slots):
        return prepare_conversation_context(
            ConversationBinding("catalogue", "chat", authority.revision), authority=authority,
            current_input=question, required_effects=(fact,), selected=(OptionalEvidence(quote),),
            model="fixture-model", max_items=slots, max_bytes=1000, max_request_bytes=4000,
        )

    try:
        prepare(2)
    except ValueError as error:
        assert "max_items" in str(error)
    else:
        raise AssertionError("required fact was dropped")
    prepared = prepare(3)
    omitted, = prepared.plan.omitted
    assert omitted.passage == quote and omitted.reason == "item_limit"
    assert prepared.origins == ("governing", "required_effect", "current_input")
    with TurnStore(state) as store:
        runner = DurableStreamingTurnRunner(client, store)
        result = runner.run("chat", question.text, model="fixture-model",
                            prepared_context=prepared, authority=authority)
        assert result.stream_result.status == "completed"
        assert [turn["status"] for turn in runner.recover("chat")] == ["reconciled", "published"]
        assert prepare_conversation_history(store.messages("chat")) == result.publication["messages"]
    print(json.dumps([fact.text, result.publication["messages"][-1]["content"]]))


def test_installed_reuse_reconciled_incomplete_cli_outcome(installed_cli, provider, tmp_path):
    destination, target = installed_cli
    state, governing = tmp_path / "resume.sqlite", tmp_path / "rules.sqlite"
    url = provider[0].removesuffix("/v1") + "/resume/v1"
    requests, replies = provider[1:]
    adopt_cli_rule(governing, "Use Python 3.13.")

    def installed(program, *args):
        bootstrap = f"import sys; sys.path.insert(0, {str(target)!r})\n"
        return subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-W", "error", "-c", bootstrap + program, *args],
            cwd=destination, env={**os.environ, "CHAT_KEY": "fixture-key"},
            input="", capture_output=True, encoding="utf-8", timeout=20,
        )

    def cli(*args):
        return installed("import runpy; runpy.run_module('plaino.cli', run_name='__main__')",
                         "--state", state, *args)

    def reply(response_id, text, status):
        events = stream_events(text, status=status)
        for event in (events[0], events[-1]):
            event["response"]["id"] = response_id
        replies.append(sse_reply(sse_wire(events)))

    chat = ("--durable-stream", "--governing-state", governing, "--project-scope", "catalogue",
            "--base-url", url, "--api-key-env", "CHAT_KEY", "--model", "fixture-model")
    reply("r1", "Discarded preview", "incomplete")
    first = cli(*chat, "What version should I use?")
    assert first.returncode == 1 and "Discarded preview" in first.stdout, first.stderr
    assert len(requests) == 1 and requests[0]["body"]["instructions"] == "Use Python 3.13."
    with closing(sqlite3.connect(state)) as database:
        (turn_id, old_response), = database.execute("SELECT turn_id, response_json FROM turns")
        assert old_response is None
        model, publication, diagnostic = database.execute(
            "SELECT effect_id, tool_call_json, result_json FROM effects WHERE turn_id=? ORDER BY rowid",
            (turn_id,),
        )
        assert model[2] is publication[2] is None
        terminal = json.loads(diagnostic[1])["arguments"]["observation"]["raw_evidence"][-1]
        assert terminal["type"] == "response.incomplete" and terminal["response"]["id"] == "r1"
    host = inspect.getsource(returning_host) + "\nreturning_host()"
    pending = installed(host, state, governing, url, turn_id, "pending")
    assert pending.returncode == 0 and pending.stdout.strip() == "projection blocked", pending.stderr
    blocked = cli(*chat, "Do not send yet")
    assert blocked.returncode == 1 and "no work sent" in blocked.stderr
    assert len(requests) == 1
    receipt = {
        "session_id": "chat", "turn_id": turn_id, "effect_ids": [model[0], publication[0]],
        "provider": {"status": terminal["response"]["status"], "response_id": terminal["response"]["id"],
                     "readback_id": "retained-terminal"},
        "publication": {"status": "not_published"},
        "authority": {"actor": "operator", "decision": "allow_new_turn"},
    }
    receipt_path = tmp_path / "readback.json"
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
    reconciled = cli("--reconcile-turn", turn_id, "--reconciliation", receipt_path)
    assert reconciled.returncode == 0 and '"status": "reconciled"' in reconciled.stdout, reconciled.stderr
    assert len(requests) == 1
    adopt_cli_rule(governing, "Use Python 3.14.")
    reply("r2", "Use 3.14.", "completed")
    completed = installed(host, state, governing, url, turn_id, "follow-up")
    assert completed.returncode == 0, completed.stderr
    text, answer = json.loads(completed.stdout)
    assert text == ('{"response_id":"r1","status":"incomplete","publication":"not_published",'
                    '"readback_id":"retained-terminal"}')
    assert answer == "Use 3.14."
    assert [post["path"] for post in requests] == ["/resume/v1/responses"] * 2
    with closing(sqlite3.connect(state)) as database:
        old, new = database.execute(
            "SELECT turn_id, request_json, response_json FROM turns WHERE session_id='chat' ORDER BY rowid"
        )
        assert old[0] == turn_id and old[2] is None and new[2] is not None
        (marker_id, result), = database.execute(
            "SELECT effect_id, result_json FROM effects WHERE turn_id=? "
            "AND json_extract(tool_call_json,'$.type')='stream_reconciliation'", (turn_id,),
        )
        assert json.loads(result)["evidence"] == receipt
        (saved,), = database.execute("SELECT content FROM messages WHERE session_id='chat'")
        assert saved == new[2] and "Discarded preview" not in saved
        assert json.loads(saved)["messages"] == [
            {"role": "user", "content": "Which version now?"}, {"role": "assistant", "content": answer},
        ]
    source = {"scope": "chat", "key": turn_id, "revision": marker_id, "role": "tool"}
    envelope = {"kind": "evidence", "source": source, "start": 0, "end": len(text), "text": text}
    encoded = json.dumps(envelope, separators=(",", ":"))
    assert requests[1]["body"] == {
        "model": "fixture-model", "stream": True, "instructions": "Use Python 3.14.",
        "input": [{"role": "user", "content": [{"type": "input_text", "text": encoded}]},
                  {"role": "user", "content": [{"type": "input_text", "text": "Which version now?"}]}],
    }
    context = json.loads(new[1])["context"]
    assert context["origins"] == ["governing", "required_effect", "current_input"]
    assert context["binding"]["authority_revision"] == 2
    assert context["provenance"][1] == {
        "item_index": 1, "kind": "evidence", "source": source, "start": 0, "end": len(text),
        "request_path": ["input", 0, "content", 0, "text"], "request_start": 0, "request_end": len(encoded),
    }
    fact = json.loads(text)
    print(f"response={fact['response_id']}; {fact['status']}; {fact['publication']}; next={answer}")


def retain_legacy_parent(database, diagnostic_id, call):
    raw = call["arguments"]["observation"]["raw_evidence"]
    assert raw[0]["type"] == "response.created" and raw[-1]["type"] == "response.incomplete"
    assert raw[0]["response"]["id"] == raw[-1]["response"]["id"]
    raw[-1]["response"]["previous_response_id"] = "other-project"
    values = json.dumps(call), diagnostic_id
    with database:
        effect = database.execute("UPDATE effects SET tool_call_json=? WHERE effect_id=?", values)
        attempt = database.execute(
            "UPDATE events SET payload_json=? WHERE effect_id=? AND kind='attempt'", values,
        )
        assert effect.rowcount == attempt.rowcount == 1


def conflicting_host():
    import json
    import sys
    from plaino.reconciliation_context import read_reconciled_effect
    from plaino.responses import ResponsesClient
    from plaino.session import prepare_conversation_history
    from plaino.store import TurnStore
    from plaino.streaming_store import DurableStreamingTurnRunner

    state, turn_id, url = sys.argv[1:]
    client = ResponsesClient(url, api_key="fixture-key")
    with TurnStore(state, read_only=True) as store:
        runner = DurableStreamingTurnRunner(client, store)
        prior, row = runner.recovery_page("release", limit=2, max_effects=8,
                                          max_bytes=1_000_000)["rows"]
        assert prior["status"] == "published" and row["status"] == "reconciled"
        assert row["turn_id"] == turn_id and row["response"] is None
        assert prepare_conversation_history(store.messages("release")) == [
            {"role": "user", "content": "Which runtime?"},
            {"role": "assistant", "content": "Use 3.13."},
        ]
        try:
            read_reconciled_effect(row, session_id="release", turn_id=turn_id,
                                   max_effects=4, max_bytes=512)
        except ValueError as error:
            assert "other-project" not in str(error) and "Discarded preview" not in str(error)
            assert DurableStreamingTurnRunner(client, store).recover("unrelated") == []
            print("release: conflicting response; follow-up not sent")
            return
    raise AssertionError("foreign response was projected")


def test_installed_refuse_foreign_reconciled_effect(installed_cli, provider, tmp_path):
    destination, target = installed_cli
    state, governing = tmp_path / "release.sqlite", tmp_path / "rules.sqlite"
    url = provider[0].removesuffix("/v1") + "/release/v1"
    requests, replies = provider[1:]

    def installed(program, *args):
        bootstrap = f"import sys; sys.path.insert(0, {str(target)!r})\n"
        return subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-W", "error", "-c", bootstrap + program, *args],
            cwd=destination, env={**os.environ, "CHAT_KEY": "fixture-key"},
            input="", capture_output=True, encoding="utf-8", timeout=20,
        )

    def cli(*args):
        return installed("import runpy; runpy.run_module('plaino.cli', run_name='__main__')",
                         "--state", state, "--session-id", "release", *args)

    chat = ("--durable-stream", "--governing-state", governing, "--project-scope", "catalogue",
            "--base-url", url, "--api-key-env", "CHAT_KEY", "--model", "fixture-model")
    adopt_cli_rule(governing, "Use Python 3.13.")
    replies.append(sse_reply(sse_wire(stream_events("Use 3.13."))))
    first = cli(*chat, "Which runtime?")
    assert first.returncode == 0 and "Use 3.13." in first.stdout, first.stderr
    adopt_cli_rule(governing, "Use Python 3.14.")
    events = stream_events("Discarded preview", status="incomplete")
    for event in (events[0], events[-1]):
        event["response"]["id"] = "release-cutoff"
    replies.append(sse_reply(sse_wire(events)))
    second = cli(*chat, "Which runtime now?")
    assert second.returncode == 1 and "Discarded preview" in second.stdout, second.stderr
    assert [post["body"]["instructions"] for post in requests] == ["Use Python 3.13.", "Use Python 3.14."]
    assert "previous_response_id" not in requests[1]["body"]
    with closing(sqlite3.connect(state)) as database:
        (turn_id,), = database.execute("SELECT turn_id FROM turns WHERE response_json IS NULL")
        model, publication, diagnostic = database.execute(
            "SELECT effect_id, tool_call_json FROM effects WHERE turn_id=? ORDER BY rowid", (turn_id,),
        )
    receipt = {
        "session_id": "release", "turn_id": turn_id, "effect_ids": [model[0], publication[0]],
        "provider": {"status": "incomplete", "response_id": "release-cutoff", "readback_id": "review-1"},
        "publication": {"status": "not_published"},
        "authority": {"actor": "operator", "decision": "allow_new_turn"},
    }
    receipt_path = tmp_path / "readback.json"
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
    settled = cli("--reconcile-turn", turn_id, "--reconciliation", receipt_path)
    assert settled.returncode == 0 and '"status": "reconciled"' in settled.stdout, settled.stderr
    with closing(sqlite3.connect(state)) as database:
        retain_legacy_parent(database, diagnostic[0], json.loads(diagnostic[1]))

    with closing(sqlite3.connect(state.as_uri() + "?mode=ro", uri=True)) as database:
        earlier, cutoff = database.execute(
            "SELECT turn_id, response_json FROM turns WHERE session_id='release' ORDER BY rowid"
        )
        assert earlier[1] is not None and cutoff == (turn_id, None)
        (saved,), = database.execute("SELECT content FROM messages WHERE session_id='release'")
        assert saved == earlier[1] and "Discarded preview" not in saved
        settled_model, settled_publication, retained, marker = database.execute(
            "SELECT effect_id, tool_call_json, result_json FROM effects WHERE turn_id=? ORDER BY rowid", (turn_id,),
        )
        assert settled_model[:2] == model and settled_publication[:2] == publication
        assert retained[0] == diagnostic[0]
        raw = json.loads(retained[1])["arguments"]["observation"]["raw_evidence"]
        assert raw[-1]["response"]["id"] == receipt["provider"]["response_id"]
        assert raw[-1]["response"]["previous_response_id"] == "other-project"
        assert json.loads(marker[1])["type"] == "stream_reconciliation"
        assert json.loads(marker[2])["evidence"] == receipt
        assert settled_model[2] == settled_publication[2] == marker[2]
        before = tuple(database.iterdump())
    host = inspect.getsource(conflicting_host) + "\nconflicting_host()"
    refused = installed(host, state, turn_id, url)
    assert refused.returncode == 0, refused.stderr
    assert refused.stdout.strip() == "release: conflicting response; follow-up not sent"
    assert [post["path"] for post in requests] == ["/release/v1/responses"] * 2
    with closing(sqlite3.connect(state.as_uri() + "?mode=ro", uri=True)) as database:
        assert tuple(database.iterdump()) == before
    print(refused.stdout.strip())
