"""Cross-session quotation from persisted streaming and dispatch evidence."""

from contextlib import closing
import sqlite3
import hashlib
import json

import pytest

from plaino.authority import propose
from plaino.context import Passage, Record, Source, select
from plaino.context_budget import OptionalEvidence
from plaino.conversation_context import ConversationBinding, prepare_conversation_context
from plaino.evidence_store import EvidenceStore, ScopeDeniedError
from plaino.governing_state import GoverningStore
from plaino.session import ToolObservations
from plaino.store import TurnStore
from plaino.streaming_store import DurableStreamingTurnError
from plaino.tool_memory import ToolAcquisition, ToolMemoryError, import_tool_output
from plaino.tools import ToolRegistry
from test_streaming_store import (
    append_call, counting_tools, create_database, events, fail_write, remove_write_failure,
    round_provider, runner, tool_call, tool_stream,
)


def adopt(governing, revision, text):
    rule = Record(Source("project", "runtime", str(revision), "user"), text)
    decision = Record(Source("project", "decision", str(revision), "user"), "Adopt.")
    proposal = propose(governing.load("project"), "runtime", select(rule, start=0, end=len(text)))
    governing.record_proposal(str(revision), proposal, original_record=rule)
    governing.adopt("project", str(revision), expected_revision=revision,
                    decision=select(decision, start=0, end=6), current_record=rule)


def test_quote_saved_tool_output(tmp_path):
    turns_path, archive_path, rules_path = (tmp_path / name for name in ("turns.sqlite", "archive.sqlite", "rules.sqlite"))
    governing = GoverningStore(rules_path)
    adopt(governing, 0, "Python 3.13")
    (tmp_path / "private.txt").write_text("PRIVATE sibling", encoding="utf-8")
    (tmp_path / "runtime.txt").write_text("Use Python 3.13 here", encoding="utf-8")
    reads = []
    observations = ToolObservations()
    tools = ToolRegistry(observe=observations)
    def read_file(path):
        reads.append(path)
        return {"text": (tmp_path / path).read_text(encoding="utf-8")}
    tools.register("read_file", "Read a document", {
        "type": "object", "properties": {"path": {"type": "string"}},
        "required": ["path"], "additionalProperties": False,
    }, read_file)
    calls = tool_stream(tool_call("read-1", arguments='{"path":"private.txt"}'),
                        tool_call("read-2", arguments='{ "path": "runtime.txt" }'))
    body = '{"text":"Use Python 3.13 here"}'
    with round_provider(calls, events("final", "Read both.")) as (base, requests):
        with TurnStore(turns_path) as store:
            store.create_session("old")
            result = runner(store, base, tools=tools, tool_observations=observations).run(
                "old", "Compare files", instructions="Python 3.13", max_tool_rounds=1)
        assert requests[1]["input"] == [
            {"type": "function_call_output", "call_id": "read-1", "output": '{"text":"PRIVATE sibling"}'},
            {"type": "function_call_output", "call_id": "read-2", "output": body},
        ]
        assert reads == ["private.txt", "runtime.txt"]
        dispatches = observations.events()
        archive = EvidenceStore(archive_path, allowed_scopes=("old",))
        with TurnStore(turns_path, read_only=True) as turns:
            attempt, = (event for event in turns.events("old") if event["type"] == "attempt"
                        and event["data"]["call_id"] == "read-2")
            effect_id = attempt["effect_id"]
            selection = dict(session_id="old", turn_id=result.turn_id, effect_id=effect_id,
                             call_id="read-2", limit=1, max_effects=5, max_bytes=100_000,
                             max_output_bytes=len(body.encode()))
            saved = import_tool_output(archive, turns, **selection)
            key = f'tool-output/1:["{result.turn_id}","{effect_id}","read-2","read_file"]'
            pin = Source("old", key, hashlib.sha256(body.encode()).hexdigest(), "tool")
            assert saved == ToolAcquisition(pin, 1)
            reopened = EvidenceStore(archive_path, allowed_scopes=("old",))
            assert reopened.records("old", max_records=1, max_archive_bytes=1000) == (Record(pin, body),)
            with closing(sqlite3.connect(archive_path)) as db:
                assert db.execute("SELECT scope, source_key, revision, role, original_text FROM plaino_evidence_records").fetchall() == [
                    ("old", key, hashlib.sha256(body.encode()).hexdigest(), "tool", body)]
            repeat = import_tool_output(reopened, turns, **selection)
            assert repeat == ToolAcquisition(pin, 0)

        quote = reopened.select(pin, start=13, end=24, max_selected_bytes=11)
        assert quote == Passage(pin, 13, 24, "Python 3.13")
        adopt(governing, 1, "Python 3.14")
        draft = Record(Source("new", "draft", "1", "user"), "Which version?")
        prepared = prepare_conversation_context(
            ConversationBinding("project", "new", 2), authority=GoverningStore(rules_path).load("project"),
            current_input=select(draft, start=0, end=len(draft.text)), selected=(OptionalEvidence(quote),),
            model="fixture", max_items=4, max_bytes=2000, max_request_bytes=4000,
        )
        payload = prepared.request.payload
        framed = payload["input"][0]["content"][0]["text"]
        evidence = json.loads(framed)
        assert evidence == {"kind": "evidence", "source": {
            "scope": "old", "key": key, "revision": pin.revision, "role": "tool",
        }, "start": 13, "end": 24, "text": "Python 3.13"}
        assert payload == {"model": "fixture", "instructions": "Python 3.14", "input": [
            {"role": "user", "content": [{"type": "input_text", "text": framed}]},
            {"role": "user", "content": [{"type": "input_text", "text": "Which version?"}]},
        ]}
        assert (len(requests), observations.events(), reads) == (2, dispatches, ["private.txt", "runtime.txt"])
    call_id = json.loads(evidence["source"]["key"].removeprefix("tool-output/1:"))[2]
    print(f"call={call_id} quote={evidence['text']} current={payload['instructions']} "
          f"repeat={repeat.inserted_count}")


ORIGINAL = '{ "status": "unknown", "text": "caf\u00e9 \U0001f680 \\u0061", "number": 1.00 }\r\n'
SELECTION = dict(session_id="source", turn_id='turn:"a', effect_id="part:2", call_id="call:\u03bb",
                 limit=1, after_id=1, upper_id=2, max_effects=4, max_bytes=5000,
                 max_output_bytes=len(ORIGINAL.encode()))


def save_example(path, *, proposal="plaino.streaming.proposal/1", attempt=None, dispatch=None,
                 captured=None, outcome=None, terminal=None, continuation=None, published=True,
                 reconciled=False, marker_model="model-0", proposed=None, final_effect="model-1",
                 round_effect="model-1", contradiction=None, round_index=0, middle_link=None):
    call = tool_call("call:\u03bb", arguments='{ "path": "private.txt" }')
    result = {"type": "function_call_output", "call_id": call["call_id"], "output": ORIGINAL, **(outcome or {})}
    calls, results = [call], [result]
    if middle_link is not None:
        calls.insert(0, tool_call("read-1"))
        results.insert(0, {"type": "function_call_output", "call_id": "read-1", "output": "first body"})
    requests = [{"model": "fixture", "stream": True}] + [
        {"model": "fixture", "stream": True, "previous_response_id": f"resp-{index}",
         "input": [{**output, **(continuation or {})}]} for index, output in enumerate(results)]
    if middle_link is not None:
        requests[1]["previous_response_id"] = middle_link
    responses = [{"id": f"resp-{index}", "status": "completed", "output": [item] if item else []}
                 for index, item in enumerate([*calls, None])]
    streams = [{"schema": "plaino.streaming.observation/1", "status": "completed",
                "terminal_status": "completed", "response_id": response["id"], "raw_evidence": [
                    {"type": "response.created", "response": {"id": response["id"]}},
                    *[{"type": "response.output_item.done", "response_id": response["id"],
                       "output_index": 0, "item": dict(item)} for item in response["output"]],
                    {"type": "response.completed", "response": response}]} for response in responses]
    evidence = streams[round_index]["raw_evidence"]
    if contradiction == "response_error":
        responses[round_index]["error"] = {"code": "server_error"}
    elif contradiction == "identity":
        evidence[0]["response"]["id"] = "other-response"
    elif contradiction in ("arguments", "name", "id", "call_id"):
        evidence[1]["item"][contradiction] = "different"
    elif contradiction == "arguments_done":
        evidence.insert(1, {"type": "response.function_call_arguments.done", "response_id": responses[round_index]["id"],
                            "item_id": calls[round_index]["id"], "output_index": 0, "arguments": "different"})
    elif contradiction:
        evidence.insert(0, {"type": contradiction, "response": {"id": responses[round_index]["id"],
                                                               "status": "failed", "output": []}})
    with TurnStore(path) as store:
        store.create_session("source")
        store.begin_turn("source", "earlier", {})
        store.publish_turn("earlier", {})
        store.begin_turn("source", 'turn:"a', {"schema": proposal, "request": requests[0] | (proposed or {})})
        for index, (request, stream) in enumerate(zip(requests, streams)):
            store.record_attempt('turn:"a', f"model-{index}", {
                "type": "model_request", "name": "responses.stream", "call_id": f'turn:"a:model:{index}',
                "arguments": request})
            if index == 0 and marker_model is not None:
                store.record_attempt('turn:"a', "publication", {"type": "stream_publication", "name": "stream.publish",
                    "call_id": 'turn:"a:publication', "arguments": {"model_effect_id": marker_model}})
            store.record_observation('turn:"a', f"model-{index}", stream)
            if index < len(calls):
                item, output = calls[index], results[index]
                selected = index == len(calls) - 1
                observation = {"dispatch": {"phase": "completed", "handler_started": True,
                    "call": {key: item[key] for key in ("call_id", "name", "arguments")} | (captured or {}),
                    "result": output | (terminal or {}), **(dispatch or {})}, "result": output}
                if reconciled:
                    observation = {"schema": "plaino.streaming.reconciliation/1", "evidence": observation}
                store.record_attempt('turn:"a', "part:2" if selected else "part:1", item | (attempt or {}))
                store.record_observation('turn:"a', "part:2" if selected else "part:1", observation)
        if published:
            if marker_model is not None:
                store.record_observation('turn:"a', "publication", {"type": "stream_publication_recorded"})
            store.publish_turn('turn:"a', {"schema": "plaino.session.turn/1", "responses": responses,
                "rounds": [{"effect_id": round_effect if index == len(streams) - 1 else f"model-{index}",
                            "request": request, "stream": stream}
                           for index, (request, stream) in enumerate(zip(requests, streams))],
                "stream": streams[-1], "effect_id": final_effect})


def test_page_and_body_limits_preserve_literal_unicode_and_existing_archive(tmp_path):
    path, memory = tmp_path / "turns.db", tmp_path / "memory.db"
    save_example(path)
    archive = EvidenceStore(memory, allowed_scopes=("source", "other"))
    existing = Record(Source("source", "manual", "1", "user"), "keep")
    archive.archive([existing])
    denied = EvidenceStore(memory, allowed_scopes=("other",))
    with TurnStore(path, read_only=True) as turns:
        with pytest.raises(ScopeDeniedError):
            import_tool_output(denied, turns, **SELECTION)
        for changes in ({"session_id": "other"}, {"turn_id": "earlier"}, {"effect_id": "missing"},
                        {"call_id": "other"}, {"after_id": 0}, {"upper_id": 1}):
            with pytest.raises(ToolMemoryError):
                import_tool_output(archive, turns, **(SELECTION | changes))
        for field, value in (("max_bytes", 10), ("max_effects", 0), ("max_output_bytes", True),
                             ("max_output_bytes", len(ORIGINAL.encode()) - 1)):
            with pytest.raises(ValueError, match=field):
                import_tool_output(archive, turns, **(SELECTION | {field: value}))
        reopened = EvidenceStore(memory, allowed_scopes=("source", "other"))
        assert reopened.records("source", max_records=1, max_archive_bytes=100) == (existing,)
        assert reopened.sources("other", max_sources=0, max_metadata_bytes=0) == ()
        saved = import_tool_output(archive, turns, **SELECTION)
        key = 'tool-output/1:["turn:\\"a","part:2","call:\u03bb","read_file"]'
        pin = Source("source", key, hashlib.sha256(ORIGINAL.encode()).hexdigest(), "tool")
        assert saved == ToolAcquisition(pin, 1)
        assert reopened.get(pin) == Record(pin, ORIGINAL)
        with pytest.raises(ToolMemoryError, match="max_output_bytes"):
            import_tool_output(archive, turns, **(SELECTION | {"max_output_bytes": len(ORIGINAL.encode()) - 1}))
        assert reopened.records("source", max_records=2, max_archive_bytes=1000) == (existing, Record(pin, ORIGINAL))


@pytest.mark.parametrize("changes", [
    {"marker_model": None}, {"marker_model": "model-1"}, {"proposed": {"stream": False}},
    {"proposed": {"model": "different"}}, {"final_effect": "part:2"},
    {"round_effect": [], "final_effect": []}, {"proposal": "plaino.session.proposal/1"},
    {"published": False}, {"reconciled": True}, {"attempt": {"type": "dispatch_observation"}},
    {"attempt": {"name": "other"}, "captured": {"name": "other"}}, {"dispatch": {"phase": "failed"}},
    {"dispatch": {"handler_started": 1}}, {"captured": {"name": "other"}},
    {"captured": {"arguments": '{"path":"private.txt"}'}}, {"captured": {"call_id": "another"}},
    {"outcome": {"call_id": "another"}}, {"outcome": {"output": {"text": "parsed"}}},
    {"outcome": {"type": "message"}}, {"terminal": {"output": ORIGINAL.strip()}},
    {"continuation": {"output": "sibling"}},
    *[{"contradiction": kind, "round_index": index} for index in (0, 1) for kind in (
        "error", "response.failed", "response.cancelled", "response.incomplete", "response_error")],
    {"middle_link": "other-session", "final_effect": "model-2", "round_effect": "model-2"},
    *[{"middle_link": "resp-0", "final_effect": "model-2", "round_effect": "model-2",
       "round_index": 1, "contradiction": kind} for kind in (
           "identity", "arguments", "name", "id", "call_id", "arguments_done")],
])
def test_reject_incomplete_or_inconsistent_evidence_before_archive(tmp_path, changes):
    path, memory = tmp_path / "turns.db", tmp_path / "memory.db"
    save_example(path, **changes)
    archive = EvidenceStore(memory, allowed_scopes=("source",))
    existing = Record(Source("source", "manual", "1", "user"), "keep")
    archive.archive([existing])
    with TurnStore(path, read_only=True) as turns, pytest.raises(ToolMemoryError):
        import_tool_output(archive, turns, **(SELECTION | {"max_effects": 6, "max_bytes": 20_000}))
    assert EvidenceStore(memory, allowed_scopes=("source",)).records(
        "source", max_records=1, max_archive_bytes=100) == (existing,)


def test_valid_middle_round_with_consistent_completed_declarations(tmp_path):
    path = tmp_path / "turns.db"
    save_example(path, middle_link="resp-0", final_effect="model-2", round_effect="model-2")
    archive = EvidenceStore(tmp_path / "archive.db", allowed_scopes=("source",))
    with TurnStore(path, read_only=True) as turns:
        saved = import_tool_output(archive, turns, **(SELECTION | {"max_effects": 6, "max_bytes": 20_000}))
    assert saved.inserted_count == 1 and archive.get(saved.source).text == ORIGINAL


def test_generic_publication_after_rollback_cannot_establish_stream_publication(tmp_path):
    path, memory, log = tmp_path / "turns.db", tmp_path / "memory.db", tmp_path / "log"
    create_database(path)
    fail_write(path, "NEW.kind = 'published'")
    tools, observations = counting_tools(log)
    with round_provider(tool_stream(append_call()), events("final")) as (base, requests):
        with TurnStore(path) as store:
            durable = runner(store, base, tools=tools, tool_observations=observations)
            with pytest.raises(DurableStreamingTurnError, match="publication_write_failed") as failure:
                durable.run("chat", "Append once")
            remove_write_failure(path)
            turn_id = failure.value.turn_id
            durable.reconcile("chat", turn_id, {"published": False})
            store.publish_turn(turn_id, failure.value.pending_observation)
        archive = EvidenceStore(memory, allowed_scopes=("chat",))
        with TurnStore(path, read_only=True) as turns:
            turn, = turns.recover("chat")
            effects = {item["call_id"]: item for item in turn["effects"]}
            assert turn["status"] == "published"
            assert effects[f"{turn_id}:publication"]["result"]["schema"] == "plaino.streaming.reconciliation/1"
            with pytest.raises(ToolMemoryError):
                import_tool_output(archive, turns, session_id="chat", turn_id=turn_id, call_id="write-1",
                                   effect_id=effects["write-1"]["effect_id"], limit=1, max_effects=5,
                                   max_bytes=100_000, max_output_bytes=2000)
        assert len(requests) == 2 and log.read_text(encoding="utf-8") == "first\n"
    reopened = EvidenceStore(memory, allowed_scopes=("chat",))
    assert reopened.sources("chat", max_sources=0, max_metadata_bytes=0) == ()


def test_handler_failure_diagnostics_and_reconciliation_cannot_supply_a_quote(tmp_path):
    path = tmp_path / "turns.db"
    archive = EvidenceStore(tmp_path / "archive.db", allowed_scopes=("old",))
    observations = ToolObservations()
    tools = ToolRegistry(observe=observations)
    attempts = []
    def interrupted():
        attempts.append("started")
        raise OSError("lost acknowledgement")
    tools.register("read_file", "Read", {"type": "object", "properties": {},
                                         "additionalProperties": False, "required": []}, interrupted)
    with round_provider(tool_stream(tool_call())) as (base, requests), TurnStore(path) as store:
        store.create_session("old")
        durable = runner(store, base, tools=tools, tool_observations=observations)
        with pytest.raises(DurableStreamingTurnError, match="needs_reconciliation"):
            durable.run("old", "Read")
        turn, = store.recover("old")
        effects = {item["tool_call"]["type"]: item for item in turn["effects"]}
        assert effects["function_call"]["status"] == "unknown"
        assert effects["dispatch_observation"]["result"]["dispatch"]["phase"] == "failed"
        for state in ("needs_reconciliation", "reconciled"):
            assert durable.recover("old")[0]["status"] == state
            with TurnStore(path, read_only=True) as turns:
                for kind in ("function_call", "dispatch_observation"):
                    effect = effects[kind]
                    with pytest.raises(ToolMemoryError):
                        import_tool_output(archive, turns, session_id="old", turn_id=turn["turn_id"],
                                           effect_id=effect["effect_id"], call_id=effect["call_id"],
                                           limit=1, max_effects=5, max_bytes=100_000, max_output_bytes=2000)
            if state == "needs_reconciliation":
                durable.reconcile("old", turn["turn_id"], {"operator": "checked", "published": False})
        assert (attempts, len(requests)) == (["started"], 1)
    assert archive.sources("old", max_sources=0, max_metadata_bytes=0) == ()
