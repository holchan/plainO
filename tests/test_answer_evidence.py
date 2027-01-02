from contextlib import closing
from copy import deepcopy
from dataclasses import FrozenInstanceError, replace
import json
from pathlib import Path
import shutil
import sqlite3

import pytest

from plaino.answer_evidence import select_inspected_answer
from plaino.event_output import EventOutputLimits
from plaino.store import TurnStore
from plaino.stream_readback import StreamReadback
from plaino.streaming_store import DurableStreamingTurnError, DurableStreamingTurnRunner
from test_cli import adopt_cli_rule, installed_cli, saved_state_snapshot, sse_reply, sse_wire, stream_events
from test_responses import json_reply, provider
from test_streaming_store import events
from test_stream_readback import installed_stream_host


@pytest.fixture
def interrupted(tmp_path):
    class Client:
        def stream(self, payload):
            prefix = events("resp-77")[:2]
            yield from prefix
            yield {**prefix[1], "type": "response.refusal.delta", "content_index": 1}
            yield {"type": "response.output_item.added", "output_index": 1,
                   "item": {"id": "msg-2", "role": "assistant", "type": "message", "content": []}}

    path = tmp_path / "partial.sqlite"
    with TurnStore(path) as store:
        store.create_session("chat")
        with pytest.raises(DurableStreamingTurnError, match="stream_unknown"):
            DurableStreamingTurnRunner(Client(), store).run("chat", "Check")
    with TurnStore(path, read_only=True) as store:
        row, = store.recovery_page("chat", limit=1, max_bytes=100_000, max_effects=3)["rows"]
    response = events("resp-77", "Final.")[-1]["response"]
    first, = response["output"]
    first["content"].append({"type": "refusal", "refusal": "No."})
    response["output"].append({**first, "id": "msg-2", "content": [{"type": "output_text", "text": "End."}]})
    model, _, evidence = row["effects"]
    receipt = StreamReadback("chat", row["turn_id"], model["effect_id"], model["call_id"], "unknown",
                             evidence["effect_id"], evidence["call_id"], "resp-77", response)
    return row, receipt, evidence["tool_call"]["arguments"]["observation"]["raw_evidence"]


def assert_rejected(row, receipt, **options):
    before = deepcopy((row, receipt))
    with pytest.raises(ValueError, match=r"\ACannot verify the inspected answer against the interrupted stream\Z"):
        select_inspected_answer(row, receipt, **options)
    assert (row, receipt) == before


def test_ordered_get_parts_at_exact_combined_limits(interrupted):
    row, receipt, raw = interrupted
    before = deepcopy((row, receipt))
    batch = [*raw, {"type": "response.completed", "response": receipt.observation}]
    sizes = [len(json.dumps(event, separators=(",", ":"))) for event in batch]
    limits = EventOutputLimits(max_events=len(batch), max_event_chars=max(sizes), max_total_chars=sum(sizes))
    parts = select_inspected_answer(row, receipt, limits=limits)
    assert (row, receipt) == before
    assert isinstance(parts, tuple)
    assert [(part.item_id, part.output_index, part.content_index, part.kind, part.text) for part in parts] == [
        ("msg-1", 0, 0, "output_text", "Final."), ("msg-1", 0, 1, "refusal", "No."),
        ("msg-2", 1, 0, "output_text", "End.")]
    for part in parts:
        assert (part.session_id, part.turn_id, part.response_id) == ("chat", row["turn_id"], "resp-77")
        assert (part.model_effect_id, part.model_call_id) == (receipt.effect_id, receipt.call_id)
        assert (part.evidence_effect_id, part.evidence_call_id) == (receipt.evidence_effect_id, receipt.evidence_call_id)
        assert part.output_path == f"/output/{part.output_index}"
        assert part.content_path == f"/output/{part.output_index}/content/{part.content_index}"
    for key in ("max_events", "max_total_chars", "max_event_chars"):
        assert_rejected(row, receipt, limits=replace(limits, **{key: getattr(limits, key) - 1}))
    receipt.observation["output"][0]["content"][0]["text"] = "mutated"
    assert parts[0].text == "Final."
    with pytest.raises(FrozenInstanceError):
        parts[0].text = "changed"


@pytest.mark.parametrize("metric", [{"type": "response.tokens_per_call.reported", "value": 17},
                                    {"type": "response.model_call.latency", "milliseconds": 5},
                                    {"tool_calls": 0, "value": "response.web_search_call.in_progress"},
                                    {"part": {"type": "latency", "milliseconds": 8}}])
def test_preserve_inherited_positions_across_reasoning_and_metrics(interrupted, metric):
    row, receipt, raw = interrupted
    for event in raw[1:]:
        event["output_index"] += 1
    del raw[2]["output_index"]
    raw.insert(1, {"type": "response.output_item.added", "output_index": 0,
                   "item": {"id": "r-1", "type": "reasoning", "summary": [], "content": []}})
    raw.append({**raw[1], "type": "future.provider.metric", **metric})
    receipt.observation["output"].insert(0, {"id": "r-1", "type": "reasoning", "status": "completed",
                                             "summary": [{"type": "summary_text", "text": "Not the answer"}]})
    parts = select_inspected_answer(row, receipt)
    assert [(part.output_index, part.text) for part in parts] == [(1, "Final."), (1, "No."), (2, "End.")]


def test_sparse_annotation_requires_output_text(interrupted):
    row, receipt, raw = interrupted
    raw[2] = {"type": "response.output_text.annotation.added", "item_id": "msg-1",
              "content_index": 1, "annotation_index": 0}
    assert_rejected(row, receipt)
    receipt.observation["output"][0]["content"][1] = {"type": "output_text", "text": "Cited."}
    assert select_inspected_answer(row, receipt)[1].text == "Cited."
    del raw[1]
    assert_rejected(row, receipt)


@pytest.mark.parametrize("snapshot", ["delta", "private", "summary"])
def test_summary_only_reasoning_before_answer(interrupted, snapshot):
    row, receipt, raw = interrupted
    raw[1:] = [{**raw[1], "type": "response.reasoning_text.delta", "item_id": "rs-1"},
               {**raw[1], "item_id": "msg-2", "output_index": 1}]
    if snapshot == "private":
        raw.insert(2, {"type": "response.output_item.done", "output_index": 0, "item": {
            "id": "rs-1", "status": "completed", "content": [{"type": "reasoning_text", "text": "note"}]}})
    if snapshot == "summary":
        raw[1] = {"type": "response.output_item.done", "output_index": 0, "item": {
            "id": "rs-1", "status": "completed", "summary": [{"type": "summary_text", "text": "note"}]}}
        receipt.observation["output"][0]["id"] = "rs-1"
        assert_rejected(row, receipt)
    reasoning = {"id": "rs-1", "type": "reasoning", "status": "completed", "summary": []}
    receipt.observation["output"][0] = reasoning
    part, = select_inspected_answer(row, receipt)
    assert (part.content_path, part.text) == ("/output/1/content/0", "End.")
    reasoning["content"] = [{"type": "reasoning_text", "function_call": {"name": "lookup"}}]
    assert_rejected(row, receipt)
    del reasoning["content"]
    reasoning["id"] = "different"
    assert_rejected(row, receipt)


@pytest.mark.parametrize("event", [
    {"type": "response.web_search_call.in_progress", "item_id": "msg-2"},
    {"type": "response.shell_call_command.done", "command_index": 0, "command": "fixture"},
    {"type": "response.shell_call_output_content.delta", "item_id": "msg-2", "delta": {"stdout": "fixture"}},
    {"type": "response.compaction.compacting", "item_id": "msg-2"},
    {"type": "response.reasoning_summary_text.delta", "summary_index": 0, "delta": "note"},
    {"type": "response.reasoning_summary_text.delta", "summary_index": 0, "delta": "note", "item_id": "msg-2"},
])
def test_non_message_cannot_become_assistant_text(interrupted, event):
    row, receipt, raw = interrupted
    raw[3] = {**event, "output_index": 1}
    assert_rejected(row, receipt)


def test_structured_calls_are_not_text(interrupted):
    row, receipt, raw = interrupted
    first, last = receipt.observation["output"]
    last.update(tool_calls=[], function_call=None)
    nested = raw[1]["item"] = deepcopy(first)
    part = last["content"][0]
    part["text"] = "function_call"
    declared, progress = part.copy(), deepcopy(receipt.observation["output"])
    raw.append({**raw[1], "type": "response.content_part.added", "part": declared})
    raw.append({"type": "response.in_progress", "response": {"output": progress}})
    extension = {"type": "response.output_item.updated", "item": deepcopy(last)}
    raw.append(extension)
    assert select_inspected_answer(row, receipt)[-1].text == "function_call"
    call = {"name": "read", "arguments": "{}"}
    for target in (raw[3]["item"], last, part, declared, nested, extension, extension["item"]):
        target["function_call"] = call
        assert_rejected(row, receipt)
        del target["function_call"]
    for change in ({"call_id": "tool"}, {"type": "reasoning"}, {"role": "user"}):
        raw[1]["item"] = {**nested, **change}
        assert_rejected(row, receipt)
    raw[1]["item"] = nested
    progress[1]["content"][0]["tool_calls"] = [call]
    assert_rejected(row, receipt)


def test_reject_changed_receipt_and_unrelated_or_settled_row(interrupted):
    row, receipt, raw = interrupted
    for field in ("session_id", "turn_id", "effect_id", "call_id", "evidence_effect_id",
                  "evidence_call_id", "response_id", "local_status"):
        assert_rejected(row, replace(receipt, **{field: "different"}))
    model, publication, evidence = row["effects"]
    observation = evidence["tool_call"]["arguments"]["observation"]
    for target, changes in [
        (row, {"response": {}}), (row, {"status": "published"}), (row, {"effects": [model, evidence]}),
        (model, {"status": "observed", "result": {}}), (publication, {"result": {}}),
        (publication["tool_call"], {"call_id": "other"}), (evidence, {"result": {"type": "other"}}),
        (publication["tool_call"]["arguments"], {"model_effect_id": "other"}),
        (evidence["tool_call"]["arguments"], {"model_effect_id": "other"}),
        (observation, {"terminal_status": "completed"}), (observation, {"response_id": "other"}),
        (raw[0]["response"], {"id": "other"}),
    ]:
        with pytest.MonkeyPatch.context() as patch:
            for key, value in changes.items():
                patch.setitem(target, key, value)
            assert_rejected(row, receipt)
    for request in (row["request"]["request"], model["tool_call"]["arguments"]):
        request["tools"] = [{"type": "function", "name": "read"}]
    assert_rejected(row, receipt)


@pytest.mark.parametrize("nested", [False, True])
def test_reject_conflicting_or_incomplete_originals_as_a_whole(interrupted, nested):
    row, receipt, raw = interrupted
    response = receipt.observation
    first, last = response["output"]
    if nested:
        raw[1]["item"] = {**deepcopy(first), "content": first["content"][:1]}
        assert_rejected(row, receipt)
        del raw[1]["item_id"], raw[2]
        raw[1]["item"] = deepcopy(first)
        raw[1]["item"]["content"][1]["refusal"] = "Preview"
        assert select_inspected_answer(row, receipt)[1].text == "No."
    for changes in [
        {"id": "foreign"}, {"status": "incomplete"}, {"error": {"message": "private"}},
        {"incomplete_details": {"reason": "max_output_tokens"}}, {"incomplete_details": {}},
        {"output": [first]}, {"output": [last, first]}, {"output": [first, last, first]},
        {"output": [first, {**last, "id": "foreign"}]}, {"output": [first, {**last, "role": "user"}]},
        {"output": [first, {**last, "status": "in_progress"}]},
        {"output": [first, last, {**last, "id": "msg-3", "content": [{"type": "output_text", "text": "UNSEEN"}]}]},
        {"output": [first, {**last, "tool_calls": [{"name": "read"}]}]},
        {"output": [{**first, "content": first["content"][:1]}, last]},
        {"output": [{**first, "content": first["content"][:1] * 2}, last]},
        {"output": [{**first, "content": first["content"][::-1]}, last]},
        {"output": [first, last, {"type": "function_call", "id": "tool", "call_id": "call",
                                  "name": "read", "arguments": "{}", "status": "completed"}]},
    ]:
        assert_rejected(row, replace(receipt, observation={**response, **changes}))
    raw[-1]["item"]["content"] = [{"type": "refusal", "refusal": "private"}]
    assert_rejected(row, receipt)
    raw[-1]["item"]["content"] = []
    for event in ({"type": "response.completed", "response": response},
                  {"type": "response.output_item.updated", "output_index": 2, "item": {
                      "id": "fc-1", "type": "function_call", "call_id": "call-1", "name": "write", "arguments": "{}"}}):
        raw.append(event)
        assert_rejected(row, receipt)
        raw.pop()
    raw.insert(1, {"type": "response.in_progress", "item_id": "msg-1", "call_id": "tool"})
    assert_rejected(row, receipt)


INSPECT = """
import json
from plaino import answer_evidence, providers, responses, store as journal, stream_readback

path, endpoint, draft_path = sys.argv[1:]
client = responses.ResponsesClient(endpoint, timeout=3)
caps = providers.ProviderCapabilities(outcome_inspection=True)
provider = providers.ResponsesProvider(client, capabilities=caps, inspect=client.retrieve)
window = dict(limit=1, max_effects=3, max_bytes=100_000)
with journal.TurnStore(path, read_only=True) as store:
    row, = store.recovery_page("chat", **window)["rows"]
    receipt = stream_readback.inspect_stream_attempt(store, provider, session_id="chat", turn_id=row["turn_id"],
                                                    effect_id=row["effects"][0]["effect_id"], **window)
with journal.TurnStore(path, read_only=True) as store:
    fresh, = store.recovery_page("chat", **window)["rows"]
    try:
        parts = answer_evidence.select_inspected_answer(fresh, receipt)
    except ValueError:
        print("Unverified answer")
        sys.exit(1)
    print("Remote answer:", "".join(part.text for part in parts), flush=True)
    assert not store.messages("chat")
    draft = stream_readback.prepare_stream_reconciliation(store, receipt, readback_id="lookup-77",
                                                         actor="operator", decision="allow_new_turn", **window)
    Path(draft_path).write_text(json.dumps(draft), encoding="utf-8")
"""


def test_installed_verify_remote_answer_before_cli_reconciliation(installed_stream_host, tmp_path):
    prefix = events("resp-77")[:2]
    streams = iter((prefix, prefix, stream_events("Fresh answer.")))

    def respond(handler):
        if handler.command == "GET":
            answer = events("resp-77", "Use Python 3.14")[-1]["response"]
            if handler.path.startswith("/conflict/"):
                answer["output"][0]["id"] = "other-item"
            json_reply(answer)(handler)
        else:
            sse_reply(sse_wire(next(streams)))(handler)

    def cli(*args):
        return installed_stream_host("runpy.run_module('plaino.cli', run_name='__main__')", "--state", state, *args)

    with provider(respond) as (base, requests):
        for scenario in ("conflict", "matched"):
            state, rules, draft = (tmp_path / (scenario + suffix) for suffix in (".sqlite", "-rules.sqlite", ".json"))
            endpoint = f"{base}/{scenario}/v1"
            chat = ["--model", "fixture-model", "--base-url", endpoint, "--api-key-env", "CHAT_KEY",
                    "--durable-stream", "--governing-state", rules, "--project-scope", "catalogue"]
            adopt_cli_rule(rules, "Use Python 3.13")
            stopped = cli(*chat, "First question")
            assert (stopped.returncode, stopped.stdout) == (1, b"Preview is not the answer"), stopped.stderr
            assert b"displayed text is partial" in stopped.stderr
            before = saved_state_snapshot(state)
            assert not before[1]["messages"]
            with closing(sqlite3.connect(state)) as database:
                turn_id, = database.execute("SELECT turn_id FROM turns WHERE response_json IS NULL").fetchone()
                assert database.execute("SELECT count(*) FROM effects WHERE result_json IS NULL").fetchone() == (2,)
                original, = database.execute(
                    "SELECT tool_call_json FROM effects WHERE result_json IS NOT NULL").fetchone()
                assert json.loads(original)["arguments"]["observation"]["raw_evidence"] == prefix
                assert database.execute("SELECT count(*) FROM events WHERE kind='attempt' AND payload_json=?",
                                        (original,)).fetchone() == (1,)
            adopt_cli_rule(rules, "Use Python 3.14")
            inspected = installed_stream_host(INSPECT, state, endpoint, draft)
            assert not inspected.stderr and saved_state_snapshot(state) == before, inspected.stderr
            print(inspected.stdout.decode().rstrip())
            if scenario == "conflict":
                assert inspected.returncode == 1 and inspected.stdout.splitlines() == [b"Unverified answer"]
                assert not draft.exists()
                status = cli("--state-status", "--durable-stream")
                assert status.returncode == 0 and not status.stderr, status.stderr
                assert json.loads(status.stdout)["turns"][0]["status"] == "needs_reconciliation"
                print(status.stdout.decode().rstrip())
                blocked = cli(*chat, "Do not duplicate")
                assert (blocked.returncode, blocked.stdout) == (1, b"") and b"no work sent" in blocked.stderr
                assert saved_state_snapshot(state) == before
                artifact = Path(".state/atdd-answer-conflict.sqlite")
                artifact.parent.mkdir(exist_ok=True)
                shutil.copyfile(state, artifact)
                continue

            assert inspected.returncode == 0 and inspected.stdout.splitlines() == [b"Remote answer: Use Python 3.14"]
            applied = cli("--reconcile-turn", turn_id, "--reconciliation", draft)
            assert applied.returncode == 0 and not applied.stderr, applied.stderr
            assert json.loads(applied.stdout)["turns"][0]["status"] == "reconciled"
            assert not saved_state_snapshot(state)[1]["messages"] and len(requests) == 4
            fresh = cli(*chat, "New question")
            assert fresh.returncode == 0 and fresh.stdout.splitlines() == [b"Fresh answer."], fresh.stderr
            with closing(sqlite3.connect(state)) as database:
                assert database.execute("SELECT response_json FROM turns WHERE turn_id=?",
                                        (turn_id,)).fetchone() == (None,)
                assert database.execute("SELECT count(*) FROM effects WHERE result_json IS NULL").fetchone() == (0,)
                assert database.execute("SELECT count(*) FROM effects WHERE tool_call_json=?",
                                        (original,)).fetchone() == (1,)
                (message,), = database.execute("SELECT content FROM messages")
                assert json.loads(message)["messages"] == [{"role": "user", "content": "New question"},
                                                          {"role": "assistant", "content": "Fresh answer."}]
    assert [(request["method"], request["path"]) for request in requests] == [
        ("POST", "/conflict/v1/responses"), ("GET", "/conflict/v1/responses/resp-77"),
        ("POST", "/matched/v1/responses"), ("GET", "/matched/v1/responses/resp-77"), ("POST", "/matched/v1/responses"),
    ]
    for index, prompt, rule in [(0, "First question", "3.13"), (2, "First question", "3.13"), (4, "New question", "3.14")]:
        assert json.loads(requests[index]["body"]) == {
            "model": "fixture-model", "stream": True, "instructions": "Use Python " + rule,
            "input": [{"role": "user", "content": [{"type": "input_text", "text": prompt}]}],
        }
