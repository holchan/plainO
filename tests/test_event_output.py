"""Hand-authored Responses dictionaries, real formatter, and installed boundary."""

from copy import deepcopy
from contextlib import closing, redirect_stderr, redirect_stdout
import hashlib
from io import StringIO
import inspect
import json
import logging
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import traceback

import pytest

from plaino.cancellation import CancellationRequested, CancellationToken
from plaino.event_output import (
    EventOutputLimits, ResponsesEventAdapter, adapt_response_events,
)
from plaino.formatting import SourceRef, format_events
from plaino.streaming_turn import StreamingTurn, StreamingTurnLimits


def terminal(status="completed", text="Store café ☕ and e\u0301."):
    return {
        "type": f"response.{status}", "sequence_number": 8,
        "response": {"id": "resp_1", "status": status, "output": [
            {"id": "msg_1", "type": "message", "role": "assistant",
             "status": "completed", "content": [{"type": "output_text", "text": text}]},
        ]},
    }


def delta(text="Store café ", sequence=3):
    return {"type": "response.output_text.delta", "sequence_number": sequence,
            "item_id": "msg_1", "output_index": 0, "content_index": 0, "delta": text}


def readable(outputs, view="messages"):
    return format_events([output.event for output in outputs], view=view)


def item_evidence(item_type=None, *, item_id="msg_1", output_index=0,
                  event_type="response.output_item.added", call_id=None):
    item = {"id": item_id}
    if item_type is not None:
        item["type"] = item_type
    if call_id is not None:
        item["call_id"] = call_id
    return {"type": event_type, "output_index": output_index, "item": item}


_TYPE_CHANGES = [
    ("function_call", "message"), ("custom_tool_call", "message"),
    ("reasoning", "message"), ("message", "function_call"),
    ("message", "custom_tool_call"), ("message", "reasoning"),
    ("function_call", "custom_tool_call"), ("custom_tool_call", "function_call"),
    ("future_kind", "message"), ("message", "future_kind"),
]
_TYPED_EVENTS = [
    ("response.output_text.delta", "delta", "message"),
    ("response.output_text.done", "text", "message"),
    ("response.refusal.delta", "delta", "message"),
    ("response.refusal.done", "refusal", "message"),
    ("response.function_call_arguments.delta", "delta", "function_call"),
    ("response.function_call_arguments.done", "arguments", "function_call"),
    ("response.custom_tool_call_input.delta", "delta", "custom_tool_call"),
    ("response.custom_tool_call_input.done", "input", "custom_tool_call"),
]
_REASONING_EVENTS = [
    "response.reasoning.delta", "response.reasoning.done",
    "response.reasoning_text.delta", "response.reasoning_text.done",
    "response.reasoning_summary_text.delta", "response.reasoning_summary_text.done",
    "response.reasoning_summary_part.added", "response.reasoning_summary_part.done",
]


def assert_type_conflict(action):
    with pytest.raises(ValueError) as failure:
        action()
    assert type(failure.value) is ValueError
    assert failure.value.args == ("item type changed",)
    assert failure.value.__cause__ is None
    assert failure.value.__suppress_context__
    return failure.value


def assert_content_kind_conflict(action):
    with pytest.raises(ValueError) as failure:
        action()
    assert type(failure.value) is ValueError
    assert failure.value.args == ("content part kind changed",)
    assert failure.value.__cause__ is None
    assert failure.value.__suppress_context__
    return failure.value


def content_evidence(kind, family="delta", text="Preview", *, item_id="msg_1",
                     output_index=0, content_index=0):
    field = "delta" if family == "delta" else {"output_text": "text", "refusal": "refusal"}[kind]
    return {"type": f"response.{kind}.{family}", "response_id": "resp_1",
            "item_id": item_id, "output_index": output_index,
            "content_index": content_index, field: text}


def part_declaration(kind="refusal", family="added", text="Preview", *, content_index=0):
    field = {"output_text": "text", "refusal": "refusal"}[kind]
    return {"type": f"response.content_part.{family}", "response_id": "resp_1",
            "item_id": "msg_1", "output_index": 0, "content_index": content_index,
            "part": {"type": kind, field: text}}


def test_refusal_declaration_rejects_completed_output_text_before_publication():
    adapter = ResponsesEventAdapter("resp_1")
    earlier, = adapter.feed(part_declaration())
    assert earlier.event.kind == "metadata" and earlier.event.text is None
    assert not earlier.event.complete and readable((earlier,)).text == ""
    assert_content_kind_conflict(lambda: adapter.feed(terminal(text="Accepted")))
    assert adapter.response_status == "in_progress"
    final = terminal()
    final["response"]["output"][0]["content"] = [{"type": "refusal", "refusal": "Refused"}]
    finished = adapter.feed(final)
    answer, = [o for o in finished if o.event.complete]
    assert answer.event.text == "Refused"
    assert (answer.item_id, answer.output_index, answer.content_index) == ("msg_1", 0, 0)
    assert answer.event.reference == SourceRef(
        "responses", "events/1/response/output/0/content/0", "resp_1", 8,
    )
    assert readable((earlier,) + finished).text == "Assistant:\nRefused"


def test_matching_declarations_remain_exact_metadata_at_independent_positions():
    fixtures = [part_declaration("output_text", "added", ""),
                part_declaration("refusal", "done", "Refused \U0001f680 e\u0301", content_index=1),
                part_declaration("output_text", "done", "Changed preview \U0001f680")]
    before = deepcopy(fixtures)
    adapter = ResponsesEventAdapter("resp_1", origin="fixture", turn="turn-2")
    earlier = tuple(o for e in fixtures for o in adapter.feed(e))
    assert [json.loads(o.event.raw) for o in earlier] == before
    assert [(o.item_id, o.output_index, o.content_index) for o in earlier] == [
        ("msg_1", 0, 0), ("msg_1", 0, 1), ("msg_1", 0, 0),
    ]
    assert all(o.event.kind == "metadata" and o.event.text is None and not o.event.complete
               for o in earlier)
    assert readable(earlier).text == ""
    fixtures[1]["part"]["refusal"] = "Caller mutation"
    assert json.loads(earlier[1].event.raw) == before[1]
    final = terminal(text="Answer")
    final["response"]["output"][0]["content"].append({"type": "refusal", "refusal": "Refused"})
    finished = adapter.feed(final)
    answers = [o for o in finished if o.event.complete]
    assert [(o.event.text, o.output_index, o.content_index) for o in answers] == [
        ("Answer", 0, 0), ("Refused", 0, 1),
    ]
    assert answers[1].event.reference == SourceRef(
        "fixture", "events/3/response/output/0/content/1", "turn-2", 8,
    )
    assert readable(earlier + finished).text == "Assistant:\nAnswer\n\nAssistant:\nRefused"


@pytest.mark.parametrize("case", ["declaration_first", "payload_first", "terminal_first"])
def test_declaration_kind_conflicts_preserve_status_and_prior_evidence(case):
    adapter = ResponsesEventAdapter("resp_1")
    if case == "declaration_first":
        first = part_declaration("output_text", "done", "")
        bad = terminal()
        bad["response"]["output"][0]["content"] = [{"type": "refusal", "refusal": "Refused"}]
    else:
        first = terminal(text="Accepted") if case == "terminal_first" else content_evidence("output_text")
        bad = part_declaration("refusal", "done")
    earlier = adapter.feed(first)
    before = deepcopy(earlier)
    assert_content_kind_conflict(lambda: adapter.feed(bad))
    assert earlier == before
    assert adapter.response_status == ("completed" if case == "terminal_first" else "in_progress")
    matching = part_declaration("output_text", "added", "Different text")
    late, = adapter.feed(matching)
    assert late.input_index == 1 and not late.event.complete
    assert late.disposition == ("late" if case == "terminal_first" else "accepted")
    if case == "terminal_first":
        assert adapter.feed(first)[0].disposition == "duplicate"
        changed = terminal(text="Late answer")
        assert adapter.feed(changed)[0].disposition == "late"
        assert readable(earlier + (late,)).text == "Assistant:\nAccepted"


@pytest.mark.parametrize("change", [
    {"item_id": None}, {"item_id": ""}, {"output_index": None}, {"output_index": True},
    {"content_index": None}, {"content_index": -1}, {"part": None}, {"part": []},
])
def test_malformed_declarations_leave_exact_budgets_and_identities_available(change):
    first = part_declaration("output_text")
    bad = part_declaration("refusal", "done")
    bad.update(item_id="new", output_index=1, call_id="call-new")
    bad.update(change)
    before = deepcopy(bad)
    reuse = [item_evidence("reasoning", item_id="new", output_index=2, call_id="call-other"),
             item_evidence("function_call", item_id="other", output_index=1, call_id="call-new")]
    valid = [first] + reuse
    budget = sum(len(json.dumps(e, ensure_ascii=True, separators=(",", ":"))) for e in valid)
    adapter = ResponsesEventAdapter("resp_1", limits=EventOutputLimits(
        max_events=len(valid), max_total_chars=budget,
    ))
    earlier = adapter.feed(first)
    with pytest.raises((TypeError, ValueError)):
        adapter.feed(bad)
    assert bad == before and json.loads(earlier[0].event.raw) == first
    assert adapter.response_status == "in_progress"
    admitted = earlier + tuple(o for e in reuse for o in adapter.feed(e))
    assert [json.loads(o.event.raw) for o in admitted] == valid
    assert [o.input_index for o in admitted] == [0, 1, 2]
    with pytest.raises(ValueError, match="^stream exceeds event budget$"):
        adapter.feed({"type": "overflow"})


def test_declarations_require_explicit_positions_even_when_item_index_is_known():
    adapter = ResponsesEventAdapter("resp_1")
    adapter.feed(item_evidence("message"))
    for field in ("item_id", "output_index", "content_index"):
        bad = part_declaration()
        del bad[field]
        with pytest.raises(ValueError):
            adapter.feed(bad)
    minimal = part_declaration()
    minimal["part"] = {"type": "refusal"}
    admitted, = adapter.feed(minimal)
    assert admitted.input_index == 1 and admitted.event.text is None
    assert_content_kind_conflict(lambda: adapter.feed(terminal(text="Accepted")))


@pytest.mark.parametrize("declaration_first", [False, True])
def test_declarations_imply_message_type_and_reject_item_type_conflicts_atomically(declaration_first):
    declaration = part_declaration()
    proposal = item_evidence("function_call", call_id="call-new")
    first, bad = (declaration, proposal) if declaration_first else (proposal, declaration)
    sizes = [len(json.dumps(e, ensure_ascii=True, separators=(",", ":"))) for e in (first, bad)]
    budget = sizes[0] + max(sizes)
    adapter = ResponsesEventAdapter("resp_1", limits=EventOutputLimits(max_events=2, max_total_chars=budget))
    earlier = adapter.feed(first)
    before = deepcopy(earlier)
    assert_type_conflict(lambda: adapter.feed(bad))
    assert earlier == before and adapter.response_status == "in_progress"
    repeated, = adapter.feed(first)
    assert repeated.input_index == 1 and json.loads(repeated.event.raw) == first


def test_declaration_content_conflict_does_not_reserve_call_or_charge_exact_budget():
    first = part_declaration("refusal")
    bad = part_declaration("output_text", "done")
    bad["call_id"] = "call-rejected"
    reuse = item_evidence("function_call", item_id="tool", output_index=1, call_id="call-rejected")
    final = terminal()
    final["response"]["output"][0]["content"] = [{"type": "refusal", "refusal": "Refused"}]
    valid = [first, reuse, final]
    budget = sum(len(json.dumps(e, ensure_ascii=True, separators=(",", ":"))) for e in valid)
    adapter = ResponsesEventAdapter("resp_1", limits=EventOutputLimits(max_events=4, max_total_chars=budget))
    earlier = adapter.feed(first)
    assert_content_kind_conflict(lambda: adapter.feed(bad))
    outputs = earlier + adapter.feed(reuse) + adapter.feed(final)
    assert [json.loads(o.event.raw) for o in outputs if o.event.raw is not None] == valid
    assert readable(outputs).text == "Assistant:\nRefused"
    with pytest.raises(ValueError, match="^stream exceeds total character budget$"):
        adapter.feed({"type": "overflow"})


@pytest.mark.parametrize("matching", [False, True])
def test_streaming_turn_consumes_declarations_and_closes_once_without_retry(matching):
    first = part_declaration("refusal", "done", "Preview \U0001f680 e\u0301")
    final = terminal(text="Accepted")
    if matching:
        final["response"]["output"][0]["content"] = [{"type": "refusal", "refusal": "Refused"}]
    fixtures = [first, final]
    before = deepcopy(fixtures)

    class DictionaryStream:
        def __init__(self):
            self.read_count = self.close_count = 0

        def __iter__(self):
            return self

        def __next__(self):
            assert self.read_count < 2, "must not pull beyond the terminal"
            event = fixtures[self.read_count]
            self.read_count += 1
            return event

        def close(self):
            self.close_count += 1

    class DictionaryClient:
        def __init__(self):
            self.payloads = []
            self.stream_object = DictionaryStream()

        def stream(self, payload):
            self.payloads.append(payload)
            return self.stream_object

    client = DictionaryClient()
    payload = {"model": "fixture-model", "input": "Explain labels"}
    turn = StreamingTurn(client, payload, response_id="resp_1", origin="dictionary-stream", turn="turn-7")
    result = turn.run()
    assert result.status == result.telemetry["status"] == ("completed" if matching else "failed")
    assert result.error == (None if matching else "malformed_event")
    assert result.terminal_status == ("completed" if matching else None)
    assert result.cleanup_error is None
    assert result.raw_evidence == tuple(before if matching else before[:1])
    assert result.telemetry["event_count"] == (2 if matching else 1)
    assert [json.loads(o.event.raw) for o in result.output_events if o.event.raw is not None] == list(result.raw_evidence)
    assert result.output_events[0].event.reference == SourceRef("dictionary-stream", "events/0", "turn-7", None)
    answers = [o for o in result.output_events if o.event.complete]
    if matching:
        answer, = answers
        assert (answer.item_id, answer.output_index, answer.content_index, answer.event.text) == ("msg_1", 0, 0, "Refused")
        assert answer.event.reference == SourceRef(
            "dictionary-stream", "events/1/response/output/0/content/0", "turn-7", 8,
        )
    else:
        assert len(result.output_events) == 1 and answers == []
    assert readable(result.output_events).text == ("Assistant:\nRefused" if matching else "")
    assert turn.run() is turn.close() is result
    assert client.payloads == [payload]
    assert client.stream_object.read_count == 2 and client.stream_object.close_count == 1
    assert fixtures == before


@pytest.mark.parametrize("first_kind,last_kind", [("output_text", "refusal"), ("refusal", "output_text")])
@pytest.mark.parametrize("first_family", ["delta", "done"])
@pytest.mark.parametrize("last_family", ["delta", "done"])
def test_content_position_cannot_change_kind(first_kind, last_kind, first_family, last_family):
    first = content_evidence(first_kind, first_family, "Answer", item_id="m")
    bad = content_evidence(last_kind, last_family, "Refused", item_id="m")
    first["response_id"] = bad["response_id"] = "r"
    before = deepcopy([first, bad])
    adapter = ResponsesEventAdapter("r")
    earlier, = adapter.feed(first)
    raw = earlier.event.raw
    assert_content_kind_conflict(lambda: adapter.feed(bad))
    assert [first, bad] == before
    assert json.loads(earlier.event.raw) == before[0]
    assert earlier.event.raw == raw and earlier.event.text == "Answer"
    assert earlier.event.reference.source == "events/0"
    assert not earlier.event.complete and readable((earlier,)).text == ""
    assert adapter.response_status == "in_progress"
    repeated, = adapter.feed(first)
    assert repeated.event.reference.source == "events/1"
    assert repeated.event.text == "Answer" and not repeated.event.complete


@pytest.mark.parametrize("kind,other", [("output_text", "refusal"), ("refusal", "output_text")])
@pytest.mark.parametrize("family", ["delta", "done"])
def test_empty_content_evidence_establishes_kind_before_terminal(kind, other, family):
    first = content_evidence(kind, family, "")
    bad = terminal(text="Must not publish")
    bad["response"]["output"][0]["content"] = [
        {"type": other, {"output_text": "text", "refusal": "refusal"}[other]: "Must not publish"},
    ]
    final = terminal()
    final["response"]["output"][0]["content"] = [
        {"type": kind, {"output_text": "text", "refusal": "refusal"}[kind]: "Literal \U0001f680 e\u0301"},
    ]
    before = deepcopy([first, bad, final])
    adapter = ResponsesEventAdapter("resp_1")
    earlier, = adapter.feed(first)
    assert earlier.event.text == "" and not earlier.event.complete
    assert json.loads(earlier.event.raw) == before[0]
    assert_content_kind_conflict(lambda: adapter.feed(bad))
    assert adapter.response_status == "in_progress"
    finished = adapter.feed(final)
    assert finished[0].event.reference.source == "events/1"
    assert finished[-1].event.reference.source == "events/1/response/output/0/content/0"
    assert sum(output.event.complete for output in finished) == 1
    assert readable((earlier,) + finished).text == "Assistant:\nLiteral \U0001f680 e\u0301"
    assert [first, bad, final] == before
    assert json.loads(earlier.event.raw) == before[0]


@pytest.mark.parametrize("kind,other", [("output_text", "refusal"), ("refusal", "output_text")])
@pytest.mark.parametrize("status", ["completed", "incomplete", "failed", "cancelled"])
@pytest.mark.parametrize("boundary", ["events", "characters"])
def test_terminal_content_conflict_rolls_back_prefix_correlations_and_exact_budgets(
    kind, other, status, boundary,
):
    first = content_evidence(kind, text="Earlier \U0001f680 e\u0301", item_id="established", output_index=3)
    bad = terminal(status, text="Rejected prefix")
    bad["response"]["output"].extend([
        {"id": "new_a", "type": "function_call", "call_id": "call_a"},
        {"id": "new_b", "type": "custom_tool_call", "call_id": "call_b"},
        {"id": "established", "type": "message", "role": "assistant", "status": "completed",
         "content": [{"type": other, {"output_text": "text", "refusal": "refusal"}[other]: "Conflict"}]},
    ])
    bad_before = deepcopy(bad)
    # Reuse every staged position, type, call and content kind differently.
    reuse = [
        content_evidence("refusal", "done", "New preview"),
        item_evidence("reasoning", item_id="new_a", output_index=2, call_id="call_b"),
        item_evidence("function_call", item_id="new_b", output_index=1, call_id="call_a"),
    ]
    final = terminal(text="Unused")
    final["response"]["output"][0]["content"] = [{"type": "refusal", "refusal": "Literal \U0001f680 e\u0301 answer"}]
    final["response"]["output"].extend([
        {"id": "new_b", "type": "function_call"}, {"id": "new_a", "type": "reasoning"},
        {"id": "established", "type": "message", "role": "assistant", "status": "incomplete",
         "content": [{"type": kind, {"output_text": "text", "refusal": "refusal"}[kind]: "Changed wording"}]},
    ])
    valid = [first] + reuse + [final]
    before = deepcopy(valid)
    budget = sum(len(json.dumps(e, ensure_ascii=True, separators=(",", ":"))) for e in valid)
    adapter = ResponsesEventAdapter("resp_1", limits=EventOutputLimits(
        max_events=len(valid) + (boundary == "characters"), max_total_chars=budget,
    ))
    earlier = adapter.feed(first)
    earlier_raw = earlier[0].event.raw
    assert_content_kind_conflict(lambda: adapter.feed(bad))
    assert adapter.response_status == "in_progress"
    assert bad == bad_before and earlier[0].event.raw == earlier_raw
    assert json.loads(earlier_raw) == before[0]
    outputs = earlier + tuple(o for e in valid[1:] for o in adapter.feed(e))
    assert [(o.item_id, o.call_id, o.output_index) for o in outputs[1:4]] == [
        ("msg_1", None, 0), ("new_a", "call_b", 2), ("new_b", "call_a", 1),
    ]
    assert [o.event.reference.source for o in outputs[4:]] == [
        "events/4", "events/4/response/output/0", "events/4/response/output/0/content/0",
        "events/4/response/output/1", "events/4/response/output/2", "events/4/response/output/3",
        "events/4/response/output/3/content/0",
    ]
    assert [json.loads(o.event.raw) for o in outputs if o.event.raw is not None] == before
    assert valid == before and adapter.response_status == "completed"
    assert sum(o.event.complete for o in outputs) == 1
    assert readable(outputs).text == "Assistant:\nLiteral \U0001f680 e\u0301 answer"
    with pytest.raises(ValueError) as failure:
        adapter.feed({"type": "new"})
    assert failure.value.args == (("stream exceeds event budget" if boundary == "events"
                                   else "stream exceeds total character budget"),)


@pytest.mark.parametrize("terminal_only", [False, True])
def test_content_kinds_are_independent_and_terminal_establishes_late_correlations(terminal_only):
    positions = [("msg_1", 0, 0, "output_text", ""),
                 ("msg_1", 0, 1, "refusal", "Refused \U0001f680 e\u0301"),
                 ("msg_2", 1, 0, "refusal", "Other item")]
    final = terminal(text="")
    final["response"]["output"][0]["content"].extend([
        {"type": "refusal", "refusal": positions[1][-1]},
        {"type": "future_text", "text": "Opaque", "part": {"type": "refusal"}},
    ])
    final["response"]["output"].append({
        "id": "msg_2", "type": "message", "role": "assistant", "status": "completed",
        "content": [{"type": "refusal", "refusal": "Other item"}],
    })
    adapter = ResponsesEventAdapter("resp_1", origin="fixture", turn="turn-2")
    fixtures = []
    if not terminal_only:
        for item_id, oi, ci, kind, text in positions:
            for family in ("delta", "done"):
                fixtures.append(content_evidence(kind, family, "Different preview \U0001f680",
                                                 item_id=item_id, output_index=oi, content_index=ci))
    fixtures.append(final)
    before = deepcopy(fixtures)
    outputs = tuple(o for e in fixtures for o in adapter.feed(e))
    completed = [o for o in outputs if o.event.complete]
    assert [(o.item_id, o.output_index, o.content_index, o.event.text) for o in completed] == [
        (item_id, oi, ci, text) for item_id, oi, ci, kind, text in positions
    ]
    for output, (_, oi, ci, _, _) in zip(completed, positions):
        assert output.event.reference == SourceRef(
            "fixture", f"events/{len(fixtures) - 1}/response/output/{oi}/content/{ci}", "turn-2", 8,
        )
    assert readable(outputs).text == "Assistant:\n\n\nAssistant:\nRefused \U0001f680 e\u0301\n\nAssistant:\nOther item"
    for item_id, oi, ci, kind, text in positions:
        other = "refusal" if kind == "output_text" else "output_text"
        for family in ("delta", "done"):
            assert_content_kind_conflict(lambda: adapter.feed(content_evidence(
                other, family, "Conflict", item_id=item_id, output_index=oi, content_index=ci,
            )))
            late, = adapter.feed(content_evidence(kind, family, "Changed wording", item_id=item_id,
                                                  output_index=oi, content_index=ci))
            assert late.disposition == "late" and not late.event.complete
    duplicate = adapter.feed(final)
    changed = deepcopy(final)
    changed["response"]["output"][0]["content"] = [{"type": "refusal", "refusal": "Late"}]
    changed["response"]["output"][1]["content"].append({"type": "refusal", "refusal": "Late new position"})
    late_terminal = adapter.feed(changed)
    assert duplicate[0].disposition == "duplicate" and late_terminal[0].disposition == "late"
    assert len(duplicate) == len(late_terminal) == 1
    # Unknown parts and ignored late snapshots do not establish content kinds.
    for item_id, oi, ci in [("msg_1", 0, 2), ("msg_2", 1, 1)]:
        assert adapter.feed(content_evidence("output_text", item_id=item_id, output_index=oi,
                                             content_index=ci))[0].disposition == "late"
    assert readable(outputs + duplicate + late_terminal).text == readable(outputs).text
    assert fixtures == before
    # Correlation belongs to one adapter, even for the same response and item IDs.
    assert ResponsesEventAdapter("resp_1").feed(content_evidence("refusal"))[0].disposition == "accepted"


@pytest.mark.parametrize("event_type", ["response.future", "response.content_part.added",
                                        "response.content_part.done", "response.output_item.done"])
def test_content_kinds_are_not_inferred_from_extension_fields(event_type):
    fixture = {"type": event_type, "item_id": "msg_1", "output_index": 0, "content_index": 0,
               "text": "Opaque", "refusal": "Opaque", "part": {"type": "refusal", "refusal": "Opaque"},
               "item": {"id": "msg_1", "type": "message", "role": "assistant",
                        "content": [{"type": "refusal", "refusal": "Opaque"}]}}
    if event_type.startswith("response.content_part."):
        fixture["part"]["type"] = "future_part"
    before = deepcopy(fixture)
    adapter = ResponsesEventAdapter("resp_1")
    first, = adapter.feed(fixture)
    assert first.event.kind == "metadata" and first.event.text is None
    adapter.feed(content_evidence("output_text"))
    assert adapter.feed(fixture)[0].event.kind == "metadata"
    finished = adapter.feed(terminal(text="Accepted"))
    assert readable(finished).text == "Assistant:\nAccepted"
    assert fixture == before and json.loads(first.event.raw) == before


@pytest.mark.parametrize("family", ["delta", "done"])
@pytest.mark.parametrize("raise_errors", [False, True])
def test_streaming_turn_closes_once_on_content_kind_conflict(family, raise_errors):
    fixtures = [delta("Admitted \U0001f680 e\u0301 preview"),
                content_evidence("refusal", family, "private-refusal-marker"),
                terminal(text="Must not be pulled")]
    before = deepcopy(fixtures)

    class DictionaryStream:
        def __init__(self):
            self.read_count = self.close_count = 0

        def __iter__(self):
            return self

        def __next__(self):
            assert self.read_count < 2, "must stop before pulling the later terminal"
            event = fixtures[self.read_count]
            self.read_count += 1
            return event

        def close(self):
            self.close_count += 1

    class DictionaryClient:
        def __init__(self):
            self.stream_object = DictionaryStream()
            self.payloads = []

        def stream(self, payload):
            self.payloads.append(payload)
            return self.stream_object

    client = DictionaryClient()
    payload = {"model": "fixture-model", "input": "Explain labels"}
    turn = StreamingTurn(client, payload, response_id="resp_1", origin="dictionary-stream", turn="turn-7")
    if raise_errors:
        error = assert_content_kind_conflict(lambda: turn.run(raise_errors=True))
        assert "private-refusal-marker" not in "".join(traceback.format_exception(error))
        result = turn.result
    else:
        result = turn.run()
    assert result.status == result.telemetry["status"] == "failed"
    assert result.error == "malformed_event"
    assert result.terminal_status is result.cleanup_error is None
    assert result.raw_evidence == (before[0],)
    earlier, = result.output_events
    assert json.loads(earlier.event.raw) == before[0]
    assert earlier.event.text == "Admitted \U0001f680 e\u0301 preview"
    assert earlier.event.reference == SourceRef("dictionary-stream", "events/0", "turn-7", 3)
    assert not earlier.event.complete and earlier.response_status == "in_progress"
    assert readable(result.output_events).text == ""
    assert result.telemetry["event_count"] == 1
    assert result.telemetry["event_counts"] == {"response.output_text.delta": 1}
    assert turn.run() is turn.run(raise_errors=True) is turn.close() is result
    assert client.payloads == [payload]
    assert client.stream_object.read_count == 2 and client.stream_object.close_count == 1
    assert fixtures == before


@pytest.mark.parametrize("old_type,new_type", _TYPE_CHANGES)
@pytest.mark.parametrize("status", ["completed", "incomplete", "failed", "cancelled"])
def test_terminal_cannot_change_established_item_type(old_type, new_type, status):
    adapter = ResponsesEventAdapter("resp_1")
    earlier = adapter.feed(item_evidence(old_type, call_id="fake-private-call-marker"))
    bad = terminal(status, text="fake-private-body-marker")
    bad["response"]["output"][0]["type"] = new_type
    before = deepcopy(bad)
    assert_type_conflict(lambda: adapter.feed(bad))
    assert bad == before
    assert adapter.response_status == "in_progress"
    assert readable(earlier).text == ""
    valid = terminal(text="Accepted answer")
    valid["response"]["output"][0]["type"] = old_type
    finished = adapter.feed(valid)
    assert finished[0].event.reference.source == "events/1"
    assert finished[1].call_id == "fake-private-call-marker"
    assert readable(earlier + finished).text == (
        "Assistant:\nAccepted answer" if old_type == "message" else ""
    )


@pytest.mark.parametrize("old_type,new_type", _TYPE_CHANGES)
@pytest.mark.parametrize("first,last", [("added", "done"), ("done", "added")])
def test_added_and_done_item_types_must_agree(old_type, new_type, first, last):
    adapter = ResponsesEventAdapter("resp_1")
    adapter.feed(item_evidence(old_type, event_type=f"response.output_item.{first}"))
    assert_type_conflict(lambda: adapter.feed(item_evidence(
        new_type, event_type=f"response.output_item.{last}",
    )))
    accepted, = adapter.feed(item_evidence(old_type, event_type=f"response.output_item.{last}"))
    assert accepted.event.reference.source == "events/1"
    assert not accepted.event.complete


@pytest.mark.parametrize("event_type,field,implied", _TYPED_EVENTS)
@pytest.mark.parametrize("established", ["message", "function_call", "custom_tool_call",
                                         "reasoning", "future_kind"])
def test_typed_payload_families_check_and_establish_item_type(event_type, field, implied, established):
    fixture = {"type": event_type, "item_id": "msg_1", "output_index": 0,
               "content_index": 0, field: "Exact \U0001f680 e\u0301"}
    adapter = ResponsesEventAdapter("resp_1")
    adapter.feed(item_evidence(established))
    if established != implied:
        assert_type_conflict(lambda: adapter.feed(fixture))
    else:
        output, = adapter.feed(fixture)
        assert (output.event.text, output.event.kind, output.event.complete) == (
            "Exact \U0001f680 e\u0301", "assistant" if implied == "message" else "tool_proposal", False,
        )
    # The same family also establishes its type when no declaration preceded it.
    fresh = ResponsesEventAdapter("resp_1")
    fresh.feed(fixture)
    different = "reasoning" if implied == "message" else "message"
    assert_type_conflict(lambda: fresh.feed(item_evidence(different)))
    same, = fresh.feed(item_evidence(implied, event_type="response.output_item.done"))
    assert same.event.reference.source == "events/1"
    assert fixture[field] == "Exact \U0001f680 e\u0301"


@pytest.mark.parametrize("first_type,first_field,first_kind", _TYPED_EVENTS)
@pytest.mark.parametrize("last_type,last_field,last_kind", _TYPED_EVENTS)
def test_payload_families_cannot_change_each_others_implied_type(
    first_type, first_field, first_kind, last_type, last_field, last_kind,
):
    adapter = ResponsesEventAdapter("resp_1")
    repeated_declaration = first_type == last_type == "response.function_call_arguments.done"
    first_text = "Later evidence" if repeated_declaration else "Earlier preview"
    adapter.feed({"type": first_type, "item_id": "msg_1", "output_index": 0,
                  "content_index": 0, first_field: first_text})
    last = {"type": last_type, "item_id": "msg_1", "content_index": 0,
            last_field: "Later evidence"}  # carry forward the output index
    if first_kind != last_kind:
        assert_type_conflict(lambda: adapter.feed(last))
    elif first_kind == "message" and first_type.split(".")[1] != last_type.split(".")[1]:
        assert_content_kind_conflict(lambda: adapter.feed(last))
    else:
        output, = adapter.feed(last)
        assert output.event.text == "Later evidence"
        assert output.event.reference.source == "events/1"
        assert not output.event.complete


@pytest.mark.parametrize("boundary", ["events", "characters"])
@pytest.mark.parametrize("reasoning_event", [None, "response.reasoning_text.delta"])
def test_terminal_type_conflict_rolls_back_snapshot_prefix_and_exact_budgets(boundary, reasoning_event):
    prefix = [delta("Earlier \U0001f680 e\u0301 preview"), item_evidence(
        "reasoning", item_id="established", output_index=3,
    )]
    if reasoning_event:
        prefix[1] = {"type": reasoning_event, "item_id": "established", "output_index": 3,
                     "delta": "Private reasoning stays raw"}
    bad = terminal(text="fake-private-body-marker")
    bad["response"]["output"].extend([
        {"id": "new_a", "type": "function_call", "call_id": "call_a"},
        {"id": "new_b", "type": "custom_tool_call", "call_id": "call_b"},
        {"id": "established", "type": "message"},
    ])
    bad_before = deepcopy(bad)
    # Contradict every staged type, call and position from the rejected batch.
    reuse_a = item_evidence("reasoning", item_id="new_a", output_index=2, call_id="call_b")
    reuse_b = item_evidence("message", item_id="new_b", output_index=1, call_id="call_a")
    omitted = {"type": "response.future", "item_id": "new_a"}
    final = terminal(text="Final answer differs from preview \U0001f680 e\u0301")
    final["response"]["output"].extend([
        {"id": "new_b", "type": "message"}, {"id": "new_a", "type": "reasoning"},
        {"id": "established", "type": "reasoning"},
    ])
    # A non-assistant message is opaque; no content list is required.
    valid = prefix + [reuse_a, reuse_b, omitted, final]
    before = deepcopy(valid)
    budget = sum(len(json.dumps(e, ensure_ascii=True, separators=(",", ":"))) for e in valid)
    adapter = ResponsesEventAdapter("resp_1", limits=EventOutputLimits(
        max_events=len(valid) + (boundary == "characters"), max_total_chars=budget,
    ))
    outputs = tuple(o for e in prefix for o in adapter.feed(e))
    earlier, earlier_raw = outputs, tuple(o.event.raw for o in outputs)
    assert len(json.dumps(bad, separators=(",", ":"))) < budget
    assert_type_conflict(lambda: adapter.feed(bad))
    assert outputs == earlier and bad == bad_before
    assert adapter.response_status == "in_progress"
    later = adapter.feed(reuse_a) + adapter.feed(reuse_b) + adapter.feed(omitted)
    assert [(o.event.reference.source, o.item_id, o.call_id, o.output_index) for o in later] == [
        ("events/2", "new_a", "call_b", 2), ("events/3", "new_b", "call_a", 1),
        ("events/4", "new_a", "call_b", 2),
    ]
    finished = adapter.feed(final)
    assert [o.event.reference.source for o in finished] == [
        "events/5", "events/5/response/output/0", "events/5/response/output/0/content/0",
        "events/5/response/output/1", "events/5/response/output/2", "events/5/response/output/3",
    ]
    assert [(o.item_id, o.call_id, o.output_index) for o in finished[-3:]] == [
        ("new_b", "call_a", 1), ("new_a", "call_b", 2), ("established", None, 3),
    ]
    outputs += later + finished
    assert [json.loads(o.event.raw) for o in outputs if o.event.raw is not None] == before
    assert valid == before
    assert tuple(o.event.raw for o in earlier) == earlier_raw
    assert readable(earlier).text == ""
    assert readable(outputs).text == "Assistant:\nFinal answer differs from preview \U0001f680 e\u0301"
    assert sum(o.event.complete for o in outputs) == 1
    with pytest.raises(ValueError) as failure:
        adapter.feed({"type": "new"})
    assert str(failure.value) == ("stream exceeds event budget" if boundary == "events"
                                  else "stream exceeds total character budget")


@pytest.mark.parametrize("item_type,kind", [
    ("message", "metadata"), ("function_call", "tool_proposal"),
    ("custom_tool_call", "tool_proposal"), ("reasoning", "reasoning"),
    ("future_kind", "metadata"),
])
@pytest.mark.parametrize("learn_at", ["added", "done", "terminal"])
def test_same_kind_and_types_first_learned_late_preserve_exact_occurrences(item_type, kind, learn_at):
    first = item_evidence(item_type if learn_at == "added" else None, call_id="call_9")
    done = item_evidence(item_type if learn_at != "terminal" else None,
                         event_type="response.output_item.done")
    final = terminal(text="Exact \U0001f680 e\u0301 answer")
    final["response"]["output"][0]["type"] = item_type
    fixtures = [first, done, final]
    before = deepcopy(fixtures)
    adapter = ResponsesEventAdapter("resp_1", origin="fixture", turn="turn-2")
    outputs = tuple(o for e in fixtures for o in adapter.feed(e))
    assert [o.event.reference.source for o in outputs] == [
        "events/0", "events/1", "events/2", "events/2/response/output/0",
    ] + (["events/2/response/output/0/content/0"] if item_type == "message" else [])
    assert [o.event.kind for o in outputs[:4]] == [
        kind if learn_at == "added" else "metadata",
        kind if learn_at != "terminal" else "metadata", "metadata", kind,
    ]
    assert [o.call_id for o in outputs[:4]] == ["call_9", "call_9", None, "call_9"]
    assert [json.loads(o.event.raw) for o in outputs if o.event.raw is not None] == before
    assert fixtures == before
    assert readable(outputs).text == ("Assistant:\nExact \U0001f680 e\u0301 answer"
                                      if item_type == "message" else "")
    assert sum(o.event.complete for o in outputs) == int(item_type == "message")
    late, = adapter.feed(item_evidence(item_type, event_type="response.output_item.done"))
    omitted, = adapter.feed(item_evidence())
    assert (late.disposition, late.event.kind, late.call_id) == ("late", kind, "call_9")
    assert (omitted.disposition, omitted.event.kind, omitted.call_id) == ("late", "metadata", "call_9")
    assert_type_conflict(lambda: adapter.feed(item_evidence(
        "reasoning" if item_type != "reasoning" else "message",
    )))
    # Later terminal arrays do not revalidate or establish semantic correlations.
    duplicate, = adapter.feed(deepcopy(final))
    changed = deepcopy(final)
    changed["response"]["output"][0]["type"] = "late_opaque_type"
    late_terminal, = adapter.feed(changed)
    assert [(o.event.reference.source, o.disposition) for o in (duplicate, late_terminal)] == [
        ("events/5", "duplicate"), ("events/6", "late"),
    ]
    retained, = adapter.feed(item_evidence(item_type))
    assert (retained.event.reference.source, retained.disposition, retained.event.kind) == (
        "events/7", "late", kind,
    )
    assert adapter.response_status == "completed"
    assert readable(outputs + (late, omitted, duplicate, late_terminal)).text == readable(outputs).text
    assert all(o.event.reference.origin == "fixture" and o.event.reference.turn == "turn-2"
               for o in outputs)


def test_missing_terminal_types_do_not_clear_semantics_or_gain_assistant_content():
    adapter = ResponsesEventAdapter("resp_1")
    outputs = adapter.feed(item_evidence("message"))
    final = terminal(text="Unselected content")
    del final["response"]["output"][0]["type"]
    finished = adapter.feed(final)
    assert len(finished) == 2 and not any(o.event.complete for o in finished)
    assert json.loads(finished[0].event.raw) == final
    assert readable(outputs + finished).text == ""
    assert_type_conflict(lambda: adapter.feed(item_evidence("function_call")))


def test_unknown_extension_fields_do_not_infer_semantics_and_adapters_are_independent():
    for event_type in ("response.future", "response.content_part.added", "response.future_reasoning.delta"):
        adapter = ResponsesEventAdapter("resp_1")
        extension = {"type": event_type, "output_index": 0, "item_type": "reasoning", "call_id": "call_9",
                     "item": {"id": "msg_1", "type": "function_call"},
                     "part": {"type": "custom_tool_call"}}
        before = deepcopy(extension)
        earlier = adapter.feed(extension)
        finished = adapter.feed(terminal(text="Independent answer"))
        assert readable(earlier + finished).text == "Assistant:\nIndependent answer"
        assert extension == before and json.loads(earlier[0].event.raw) == before
    # The same response/item/call may have a different kind in another adapter.
    separate = ResponsesEventAdapter("resp_1")
    proposal, = separate.feed(item_evidence("custom_tool_call", call_id="call_9"))
    assert (proposal.event.kind, proposal.event.complete, proposal.call_id) == ("tool_proposal", False, "call_9")


@pytest.mark.parametrize("event_type", _REASONING_EVENTS)
@pytest.mark.parametrize("message_type,field", [
    ("response.output_text.delta", "delta"), ("response.refusal.done", "refusal"),
])
def test_reasoning_families_establish_type_without_trusting_extension_fields(event_type, message_type, field):
    reasoning = {"type": event_type, "item_id": "reason_1", "delta": "Exact \U0001f680 e\u0301",
                 "item": {"type": "function_call"}, "item_type": "message"}
    bad = {"type": message_type, "item_id": "reason_1", "output_index": 0,
           "call_id": "new_call", "content_index": 0, field: "Must not become assistant text"}
    valid = item_evidence("message", item_id="msg_1", call_id="new_call")
    final = terminal(text="Independent answer \U0001f680 e\u0301")
    final["response"]["output"].append({"id": "reason_1", "type": "reasoning"})
    fixtures = [reasoning, valid, final]
    before = deepcopy(fixtures)
    budget = sum(len(json.dumps(e, ensure_ascii=True, separators=(",", ":"))) for e in fixtures)
    adapter = ResponsesEventAdapter("resp_1", limits=EventOutputLimits(max_events=3, max_total_chars=budget))
    earlier, = adapter.feed(reasoning)
    assert (earlier.event.kind, earlier.event.text, earlier.output_index) == ("reasoning", None, None)
    assert_type_conflict(lambda: adapter.feed(bad))
    # The rejected message's new call and index remain available for a distinct item.
    outputs = (earlier,) + adapter.feed(valid) + adapter.feed(final)
    assert [o.event.reference.source for o in outputs] == [
        "events/0", "events/1", "events/2", "events/2/response/output/0",
        "events/2/response/output/0/content/0", "events/2/response/output/1",
    ]
    assert outputs[1].call_id == outputs[3].call_id == "new_call"
    assert readable(outputs).text == "Assistant:\nIndependent answer \U0001f680 e\u0301"
    assert [json.loads(o.event.raw) for o in outputs if o.event.raw is not None] == before
    assert fixtures == before


@pytest.mark.parametrize("event_type", _REASONING_EVENTS)
@pytest.mark.parametrize("terminated", [False, True])
def test_reasoning_families_check_existing_types_and_preserve_first_terminal(event_type, terminated):
    adapter = ResponsesEventAdapter("resp_1")
    earlier = adapter.feed(terminal(text="Accepted answer") if terminated else item_evidence("message"))
    bad = {"type": event_type, "item_id": "msg_1", "output_index": 0, "delta": "Private body"}
    assert_type_conflict(lambda: adapter.feed(bad))
    # Without an identity, reasoning metadata does not reserve a type for arbitrary extensions.
    anonymous = {"type": event_type, "item": {"type": "function_call"}, "delta": "\U0001f680 e\u0301"}
    accepted, = adapter.feed(anonymous)
    assert (accepted.event.reference.source, accepted.event.kind, accepted.item_id, accepted.disposition) == (
        "events/1", "reasoning", None, "late" if terminated else "accepted",
    )
    assert json.loads(accepted.event.raw) == anonymous
    assert adapter.response_status == ("completed" if terminated else "in_progress")
    assert readable(earlier + (accepted,)).text == ("Assistant:\nAccepted answer" if terminated else "")


@pytest.mark.parametrize("event_type", _REASONING_EVENTS)
@pytest.mark.parametrize("terminated", [False, True])
def test_repeated_reasoning_evidence_can_first_establish_type_late(event_type, terminated):
    first = terminal(text="Unselected content") if terminated else item_evidence(call_id="call_9")
    if terminated:
        first["response"]["output"][0].pop("type")
        first["response"]["output"][0]["call_id"] = "call_9"
    reasoning = {"type": event_type, "item_id": "msg_1", "delta": "Exact \U0001f680 e\u0301"}
    adapter = ResponsesEventAdapter("resp_1")
    earlier = adapter.feed(first)
    repeated = adapter.feed(reasoning) + adapter.feed(deepcopy(reasoning))
    assert [(o.event.reference.source, o.event.kind, o.event.text, o.item_id,
             o.call_id, o.output_index, o.disposition) for o in repeated] == [
        (f"events/{i}", "reasoning", None, "msg_1", "call_9", 0,
         "late" if terminated else "accepted") for i in (1, 2)
    ]
    assert all(json.loads(o.event.raw) == reasoning and not o.event.complete for o in repeated)
    assert readable(earlier + repeated).text == ""
    assert_type_conflict(lambda: adapter.feed(item_evidence("message")))
    same, = adapter.feed(item_evidence("reasoning", event_type="response.output_item.done"))
    assert (same.event.reference.source, same.event.kind, same.call_id) == ("events/3", "reasoning", "call_9")
    assert adapter.response_status == ("completed" if terminated else "in_progress")


def test_terminal_only_stream_preserves_distinct_item_kinds_and_exact_answer():
    fixture = terminal(text="Terminal only \U0001f680 e\u0301")
    fixture["response"]["output"].extend([
        {"id": "fc", "type": "function_call", "call_id": "call_f"},
        {"id": "cc", "type": "custom_tool_call", "call_id": "call_c"},
        {"id": "rs", "type": "reasoning"}, {"id": "future", "type": "future_kind"},
        {"id": "untyped"},
    ])
    before = deepcopy(fixture)
    adapter = ResponsesEventAdapter("resp_1")
    outputs = adapter.feed(fixture)
    assert [(o.event.reference.source, o.event.kind, o.item_id, o.call_id) for o in outputs] == [
        ("events/0", "metadata", None, None),
        ("events/0/response/output/0", "metadata", "msg_1", None),
        ("events/0/response/output/0/content/0", "assistant", "msg_1", None),
        ("events/0/response/output/1", "tool_proposal", "fc", "call_f"),
        ("events/0/response/output/2", "tool_proposal", "cc", "call_c"),
        ("events/0/response/output/3", "reasoning", "rs", None),
        ("events/0/response/output/4", "metadata", "future", None),
        ("events/0/response/output/5", "metadata", "untyped", None),
    ]
    assert readable(outputs).text == "Assistant:\nTerminal only \U0001f680 e\u0301"
    assert sum(o.event.complete for o in outputs) == 1
    assert fixture == before and json.loads(outputs[0].event.raw) == before
    assert_type_conflict(lambda: adapter.feed(item_evidence("message", item_id="fc", output_index=1)))
    late, = adapter.feed(item_evidence("message", item_id="untyped", output_index=5))
    assert late.disposition == "late" and late.event.reference.source == "events/1"


@pytest.mark.parametrize("raise_errors", [False, True])
@pytest.mark.parametrize("shape", ["item", "payload", "terminal"])
@pytest.mark.parametrize("established_via", ["response.output_item.added", "response.reasoning_text.delta"])
def test_streaming_turn_fails_and_closes_once_on_semantic_conflict(
    shape, raise_errors, established_via, capsys, caplog,
):
    private_item, private_call, private_body = (
        "fake-private-item-marker", "fake-private-call-marker", "fake-private-body-marker",
    )
    prefix = [delta("Admitted \U0001f680 e\u0301 preview"), item_evidence(
        "function_call", item_id=private_item, output_index=1, call_id=private_call,
    )]
    established_kind = "tool_proposal"
    expected_counts = {"response.output_text.delta": 1, "response.output_item.added": 1}
    if established_via == "response.reasoning_text.delta":
        prefix[1] = {"type": established_via, "item_id": private_item, "output_index": 1,
                     "call_id": private_call, "delta": private_body}
        established_kind = "reasoning"
        # Telemetry's bounded vocabulary groups this family under `other`.
        expected_counts = {"response.output_text.delta": 1, "other": 1}
    if shape == "item":
        bad = item_evidence("message", item_id=private_item, output_index=1)
        bad["item"]["body"] = private_body
    elif shape == "payload":
        bad = {"type": "response.output_text.done", "item_id": private_item,
               "output_index": 1, "content_index": 0, "text": private_body}
    else:
        bad = terminal(text=private_body)
        bad["response"]["output"].append({"id": private_item, "type": "message"})
    fixtures = prefix + [bad, terminal(text="Must not be pulled")]
    before = deepcopy(fixtures)

    class DictionaryStream:
        def __init__(self):
            self.read_count = self.close_count = 0

        def __iter__(self):
            return self

        def __next__(self):
            assert self.read_count < 3, "must stop before pulling the later terminal"
            event = fixtures[self.read_count]
            self.read_count += 1
            return event

        def close(self):
            self.close_count += 1

    class DictionaryClient:
        def __init__(self):
            self.stream_object = DictionaryStream()
            self.payloads = []

        def stream(self, payload):
            self.payloads.append(payload)
            return self.stream_object

    client = DictionaryClient()
    samples = iter([10.0, 10.25, 10.5, 10.75])
    payload = {"model": "fixture-model", "input": "Explain labels"}
    turn = StreamingTurn(client, payload, response_id="resp_1", origin="dictionary-stream",
                         turn="turn-7", clock=samples.__next__)
    if raise_errors:
        error = assert_type_conflict(lambda: turn.run(raise_errors=True))
        diagnostics = str(error) + repr(error) + "".join(traceback.format_exception(error))
        result = turn.result
    else:
        result = turn.run()
        diagnostics = ""
    assert result.status == "failed" and result.error == "malformed_event"
    assert result.terminal_status is result.cleanup_error is None
    assert result.raw_evidence == tuple(before[:2])
    assert [json.loads(o.event.raw) for o in result.output_events] == before[:2]
    assert [o.event.reference for o in result.output_events] == [
        SourceRef("dictionary-stream", "events/0", "turn-7", 3),
        SourceRef("dictionary-stream", "events/1", "turn-7", None),
    ]
    assert [(o.input_index, o.event_type, o.event.kind, o.event.text, o.item_id,
             o.call_id, o.output_index, o.content_index, o.status) for o in result.output_events] == [
        (0, "response.output_text.delta", "assistant", "Admitted \U0001f680 e\u0301 preview",
         "msg_1", None, 0, 0, "in_progress"),
        (1, established_via, established_kind, None, private_item, private_call, 1, None, "unknown"),
    ]
    assert all(not o.event.complete and o.response_id == "resp_1" and o.response_status == "in_progress"
               and o.disposition == "accepted" for o in result.output_events)
    assert readable(result.output_events).text == ""
    assert result.telemetry == {
        "status": "failed", "time_to_first_event_seconds": 0.25,
        "time_to_first_text_seconds": 0.25, "total_latency_seconds": 0.75,
        "usage": {"input_tokens": None, "output_tokens": None, "cached_tokens": None},
        "event_count": 2, "event_counts": expected_counts,
    }
    assert turn.run() is turn.run(raise_errors=True) is turn.close() is result
    assert client.payloads == [payload]
    assert client.stream_object.read_count == 3 and client.stream_object.close_count == 1
    assert fixtures == before
    diagnostics += json.dumps({"error": result.error, "cleanup_error": result.cleanup_error,
                               "telemetry": result.telemetry})
    captured = capsys.readouterr()
    diagnostics += captured.out + captured.err + caplog.text
    assert all(marker not in diagnostics for marker in (private_item, private_call, private_body))
    assert captured.out == captured.err == caplog.text == ""


def test_unicode_deltas_snapshots_and_source_order_reach_real_formatter():
    fixtures = [
        {"type": "response.created", "sequence_number": 0,
         "response": {"id": "resp_1", "status": "in_progress"}},
        delta(), delta("☕ and e\u0301.", 2),  # no sequence sorting
        {"type": "response.output_text.done", "sequence_number": 6,
         "item_id": "msg_1", "output_index": 0, "content_index": 0,
         "text": "Store café ☕ and e\u0301."},
        terminal(),
    ]
    before = deepcopy(fixtures)
    outputs = adapt_response_events(fixtures, response_id="resp_1", origin="request-7", turn="turn-2")
    assert fixtures == before
    assert [o.input_index for o in outputs] == [0, 1, 2, 3, 4, 4, 4]
    assert [o.event.text for o in outputs[:4]] == [None, "Store café ", "☕ and e\u0301.", "Store café ☕ and e\u0301."]
    assert [o.event.reference.sequence for o in outputs[:4]] == [0, 3, 2, 6]
    assert sum(o.event.complete for o in outputs) == 1
    assert outputs[-1].event.reference == SourceRef(
        "request-7", "events/4/response/output/0/content/0", "turn-2", 8,
    )
    assert (outputs[-1].response_id, outputs[-1].item_id,
            outputs[-1].output_index, outputs[-1].content_index) == ("resp_1", "msg_1", 0, 0)
    rendered = readable(outputs)
    assert rendered.text == "Assistant:\nStore café ☕ and e\u0301."
    assert rendered.mappings[-1].reference == outputs[-1].event.reference
    assert json.loads(outputs[2].event.raw) == fixtures[2]
    assert all(o.event.raw_format == "json" for o in outputs)


@pytest.mark.parametrize("text", [
    "\U0001f680", "e\u0301", "", r"\ud800\udfff", "\ud7ff\ue000", "\U0010ffff",
])
def test_scalar_text_and_literal_escape_spellings_remain_exact(text):
    response_id, item_id, call_id = "resp-" + text, "item-" + text, "call-" + text
    fixtures = [
        {"type": "response.output_text.delta", "sequence_number": 0,
         "item_id": item_id, "call_id": call_id, "output_index": 0,
         "content_index": 0, "delta": text, "unknown": [{text: text}]},
        {"type": "response.completed", "sequence_number": 1, "response": {
            "id": response_id, "status": "completed", "output": [{
                "id": item_id, "type": "message", "role": "assistant",
                "status": "completed", "content": [{"type": "output_text", "text": text}],
            }],
        }},
    ]
    before = deepcopy(fixtures)
    outputs = adapt_response_events(
        fixtures, response_id=response_id, origin="source-" + text, turn="turn-" + text,
    )
    assert fixtures == before
    assert [json.loads(o.event.raw) for o in outputs if o.event.raw is not None] == before
    assert all(o.event.raw.isascii() for o in outputs if o.event.raw is not None)
    assert [outputs[0].event.text, outputs[-1].event.text] == [text, text]
    assert outputs[0].call_id == outputs[-2].call_id == call_id
    assert outputs[-1].event.reference == SourceRef(
        "source-" + text, "events/1/response/output/0/content/0", "turn-" + text, 1,
    )
    assert readable(outputs).text == "Assistant:\n" + text


@pytest.mark.parametrize("bad_text", ["\ud800", "\udbff", "\udc00", "\udfff", "\ud83d\ude80"])
@pytest.mark.parametrize("field", ["response_id", "origin", "turn"])
def test_constructor_rejects_surrogate_labels_without_payload_or_chain(field, bad_text):
    labels = {"response_id": "resp_1", field: "private-label-" + bad_text}
    with pytest.raises(ValueError) as failure:
        ResponsesEventAdapter(**labels)
    assert failure.value.args == ("text must contain only Unicode scalar values",)
    assert failure.value.__cause__ is None
    assert failure.value.__context__ is None


@pytest.mark.parametrize("bad_text", ["\ud800", "\udbff", "\udc00", "\udfff", "\ud83d\ude80"])
@pytest.mark.parametrize("shape", ["nested_value", "nested_key", "delta", "arguments", "terminal"])
@pytest.mark.parametrize("terminated", [False, True])
def test_surrogate_rejection_preserves_occurrences_correlations_and_exact_budgets(
    bad_text, shape, terminated,
):
    first = terminal(text="Earlier answer") if terminated else delta("Earlier preview")
    payload = "private-evidence-" + bad_text
    bad = {"type": "response.future", "item_id": "new_a", "output_index": 1,
           "call_id": "call_a"}
    if shape == "nested_value":
        bad["unknown"] = [{"nested": [payload]}]
    elif shape == "nested_key":
        bad["unknown"] = [{payload: "value"}]
    elif shape in ("delta", "arguments"):
        bad.update(type=("response.output_text.delta" if shape == "delta"
                         else "response.function_call_arguments.delta"),
                   content_index=0, delta=payload)
    else:
        # The last output item is bad, after valid content and new correlations.
        bad = {"type": "response.completed", "response": {
            "id": "resp_1", "status": "completed", "output": [
                {"id": "msg_1", "type": "message", "role": "assistant",
                 "status": "completed", "content": [{"type": "output_text", "text": "Unpublished"}]},
                {"id": "new_a", "type": "function_call", "call_id": "call_a"},
                {"id": "new_b", "type": "message", "role": "assistant", "call_id": "call_b",
                 "status": "completed", "content": [{"type": "output_text", "text": payload}]},
            ],
        }}
    bad_before = deepcopy(bad)
    # Independent events reuse rejected IDs with different calls and positions.
    reuse_a = {"type": "response.future", "item_id": "new_a", "output_index": 2,
               "call_id": "call_b"}
    reuse_b = {"type": "response.future", "item_id": "new_b", "output_index": 1,
               "call_id": "call_a"}
    omitted = {"type": "response.future", "item_id": "new_a"}
    final = terminal(text="Earlier answer" if terminated else "Later answer")
    if not terminated:
        final["response"]["output"].extend([
            {"id": "new_b", "type": "function_call"},
            {"id": "new_a", "type": "custom_tool_call"},
        ])
    valid = [first, reuse_a, reuse_b, omitted, final]
    before = deepcopy(valid)
    budget = sum(len(json.dumps(e, ensure_ascii=True, separators=(",", ":"))) for e in valid)
    adapter = ResponsesEventAdapter("resp_1", limits=EventOutputLimits(
        max_events=5, max_total_chars=budget,
    ))
    outputs = list(adapter.feed(first))
    earlier = tuple(outputs)
    with pytest.raises(ValueError) as failure:
        outputs.extend(adapter.feed(bad))
    assert failure.value.args == ("text must contain only Unicode scalar values",)
    assert failure.value.__cause__ is None
    assert failure.value.__context__ is None
    assert tuple(outputs) == earlier
    assert bad == bad_before
    assert adapter.response_status == ("completed" if terminated else "in_progress")
    later = adapter.feed(reuse_a) + adapter.feed(reuse_b) + adapter.feed(omitted)
    assert [(o.event.reference.source, o.item_id, o.call_id, o.output_index) for o in later] == [
        ("events/1", "new_a", "call_b", 2),
        ("events/2", "new_b", "call_a", 1),
        ("events/3", "new_a", "call_b", 2),
    ]
    finished = adapter.feed(final)
    assert [o.event.reference.source for o in finished] == (["events/4"] if terminated else [
        "events/4", "events/4/response/output/0", "events/4/response/output/0/content/0",
        "events/4/response/output/1", "events/4/response/output/2",
    ])
    if not terminated:
        assert [(o.item_id, o.call_id, o.output_index) for o in finished[-2:]] == [
            ("new_b", "call_a", 1), ("new_a", "call_b", 2),
        ]
    assert finished[0].disposition == ("duplicate" if terminated else "accepted")
    outputs.extend(later + finished)
    assert [json.loads(o.event.raw) for o in outputs if o.event.raw is not None] == before
    assert valid == before
    assert adapter.response_status == "completed"
    assert sum(o.event.complete for o in outputs) == 1
    assert readable(outputs).text == "Assistant:\n" + ("Earlier answer" if terminated else "Later answer")


def test_completed_arguments_cannot_be_replaced_when_output_index_is_inherited():
    adapter = ResponsesEventAdapter("resp_1")
    first = {"type": "response.function_call_arguments.done", "item_id": "msg_1",
             "content_index": 0, "arguments": "Earlier preview"}
    adapter.feed({**first, "output_index": 0})
    with pytest.raises(ValueError, match="^function arguments changed$"):
        adapter.feed({**first, "arguments": "Later evidence"})
    output, = adapter.feed(first)
    assert output.event.text == "Earlier preview"
    assert output.event.reference.source == "events/1"
    assert output.output_index == 0
    assert not output.event.complete


@pytest.mark.parametrize("change,reason", [
    ({"name": "read"}, "function name changed"),
    ({"arguments": '{"start":1}'}, "function arguments changed"),
])
def test_changed_function_rolls_back_whole_terminal_and_exact_budget(change, reason):
    operation = {"name": "inspect", "arguments": '{"start": 1}'}
    first = {"type": "response.function_call_arguments.done", "item_id": "known",
             "output_index": 2, **operation}
    final = terminal()
    final["response"]["output"] = [
        {"id": "first", "call_id": "left", "type": "function_call", "status": "completed",
         "name": "select", "arguments": "{}"},
        {"id": "second", "call_id": "right", "type": "function_call", "status": "completed",
         "name": "search", "arguments": "[]"},
        {"id": "known", "call_id": "last", "type": "function_call", "status": "completed", **operation},
    ]
    rejected = deepcopy(final)
    left, right, last = rejected["response"]["output"]
    left["id"], right["id"] = right["id"], left["id"]
    last.update(change)
    budget = sum(len(json.dumps(event, separators=(",", ":"))) for event in (first, final))
    adapter = ResponsesEventAdapter("resp_1", limits=EventOutputLimits(max_events=2, max_total_chars=budget))
    preview, = adapter.feed(first)
    with pytest.raises(ValueError) as failure:
        adapter.feed(rejected)
    assert failure.value.args == (reason,)
    assert failure.value.__suppress_context__
    assert adapter.response_status == "in_progress"
    assert json.loads(preview.event.raw) == first
    source, *items = adapter.feed(final)
    assert source.event.reference.source == "events/1"
    assert json.loads(source.event.raw) == final
    assert [(item.item_id, item.call_id, item.output_index) for item in items] == [
        ("first", "left", 0), ("second", "right", 1), ("known", "last", 2),
    ]
    assert adapter.response_status == "completed"


@pytest.mark.parametrize("missing", ["item", "type", "status", "call_id", "name", "arguments"])
def test_first_completed_terminal_requires_explicit_finalized_call(missing):
    call = {"type": "function_call", "status": "completed", "id": "private-item",
            "call_id": "private-call", "name": "private-name", "arguments": ""}
    done = {"type": "response.output_item.done", "output_index": 1, "item": call}
    final = terminal(text="Final answer")
    final["response"]["output"].append(call)
    rejected = deepcopy(final)
    rejected["response"]["output"][0]["id"] = "unused"
    if missing == "item":
        rejected["response"]["output"].pop()
    else:
        del rejected["response"]["output"][1][missing]
    budget = sum(len(json.dumps(event, separators=(",", ":"))) for event in (done, final))
    adapter = ResponsesEventAdapter("resp_1", limits=EventOutputLimits(max_events=2, max_total_chars=budget))
    proposal, = adapter.feed(done)
    assert proposal.event.kind == "tool_proposal" and not proposal.event.complete
    with pytest.raises(ValueError, match="^completed response does not preserve finalized function call$"):
        adapter.feed(rejected)
    assert adapter.response_status == "in_progress"
    outputs = adapter.feed(final)
    assert outputs[0].event.reference.source == "events/1"
    assert json.loads(outputs[0].event.raw) == final
    assert readable(outputs).text == "Assistant:\nFinal answer"


@pytest.mark.parametrize("change", [
    "omit", "move", "type", "status", "id", "call_id", "name", "input",
    "missing-type", "missing-status", "missing-id", "missing-call_id",
    "missing-name", "missing-input",
])
@pytest.mark.parametrize("payload", ["", " \tcaf\u00e9 e\u0301\x00\\input\r\n"])
def test_finalized_custom_membership_rejection_is_atomic(change, payload):
    call = {"type": "custom_tool_call", "status": "completed", "id": "private-item",
            "call_id": "private-call", "name": "private-edit", "input": payload}
    done = {"type": "response.output_item.done", "output_index": 2, "item": call}
    final = terminal(text="Final answer")
    final["response"]["padding"] = "x" * 200
    final["response"]["output"].insert(0, {
        "id": "first", "call_id": "read", "type": "function_call",
        "status": "completed", "name": "read_file", "arguments": "{}"})
    final["response"]["output"].append(call)
    rejected = deepcopy(final)
    del rejected["response"]["padding"]
    output = rejected["response"]["output"]
    output[0]["id"] = "spare"
    if change == "omit":
        output.pop(2)
    elif change == "move":
        output[1], output[2] = output[2], output[1]
    elif change.startswith("missing-"):
        del output[2][change.removeprefix("missing-")]
    else:
        output[2][change] = "changed"
    limits = EventOutputLimits(max_events=2, max_total_chars=sum(
        len(json.dumps(event, separators=(",", ":"))) for event in (done, final)))
    adapter = ResponsesEventAdapter("resp_1", limits=limits)
    proposal, = adapter.feed(done)
    assert proposal.event.kind == "tool_proposal" and not proposal.event.complete
    with pytest.raises(ValueError) as caught:
        adapter.feed(rejected)
    assert "budget" not in str(caught.value)
    assert all(private not in str(caught.value) for private in (
        "private-item", "private-call", "private-edit", "caf\u00e9"))
    assert adapter.response_status == "in_progress"
    outputs = adapter.feed(final)
    assert outputs[0].event.reference.source == "events/1"
    assert json.loads(outputs[0].event.raw) == final
    assert outputs[-1].event.kind == "tool_proposal" and not outputs[-1].event.complete
    assert readable(outputs).text == "Assistant:\nFinal answer"
    assert adapter.response_status == "completed"
    returned = None
    with pytest.raises(ValueError):
        returned = adapt_response_events([done, rejected], response_id="resp_1", limits=limits)
    assert returned is None
    assert adapt_response_events([done, final], response_id="resp_1", limits=limits) == (
        (proposal,) + outputs)


@pytest.mark.parametrize("field", ["name", "input"])
def test_conflicting_custom_finalization_cannot_replace_original(field):
    call = {"type": "custom_tool_call", "status": "completed", "id": "item",
            "call_id": "call", "name": "edit", "input": "original"}
    done = {"type": "response.output_item.done", "output_index": 0, "item": call}
    final = terminal()
    final["response"]["output"] = [call]
    changed = {**done, "item": {**call, field: "secret"}}
    limits = EventOutputLimits(max_events=3, max_total_chars=sum(
        len(json.dumps(event, separators=(",", ":"))) for event in (done, done, final)))
    adapter = ResponsesEventAdapter("resp_1", limits=limits)
    adapter.feed(done)
    with pytest.raises(ValueError, match="^finalized custom call changed$") as caught:
        adapter.feed(changed)
    assert caught.value.__cause__ is None and caught.value.__suppress_context__
    assert adapter.response_status == "in_progress"
    assert adapter.feed(done)[0].input_index == 1
    assert adapter.feed(final)[0].input_index == 2
    with pytest.raises(ValueError, match="^finalized custom call changed$"):
        adapt_response_events([done, changed, final], response_id="resp_1")


def test_custom_previews_unsuccessful_and_late_terminals_keep_existing_policy():
    call = {"type": "custom_tool_call", "status": "completed", "id": "preview",
            "call_id": "call", "name": "edit", "input": ""}
    done = {"type": "response.output_item.done", "output_index": 1, "item": call}
    previews = [
        {**done, "type": "response.output_item.added"},
        {**done, "item": {**call, "status": "incomplete"}},
        {"type": "response.custom_tool_call_input.delta", "item_id": "preview",
         "output_index": 1, "delta": "unfinalized"},
        {"type": "response.custom_tool_call_input.done", "item_id": "preview",
         "output_index": 1, "input": ""},
    ]
    for preview in previews:
        assert adapt_response_events([preview, terminal()], response_id="resp_1")[-1].event.complete
    for status in ("incomplete", "failed", "cancelled"):
        adapter = ResponsesEventAdapter("resp_1")
        adapter.feed(done)
        unsuccessful = terminal(status)
        assert not any(output.event.complete for output in adapter.feed(unsuccessful))
        duplicate, = adapter.feed(unsuccessful)
        assert duplicate.disposition == "duplicate"
        late, = adapter.feed(terminal())
        assert late.disposition == "late" and late.response_status != "completed"
    final = terminal()
    final["response"]["output"].append(call)
    adapter = ResponsesEventAdapter("resp_1")
    assert adapter.feed(final)[-1].event.kind == "tool_proposal"
    assert adapter.feed(done)[0].disposition == "late"
    assert adapter.feed(final)[0].disposition == "duplicate"
    assert adapter.feed(terminal())[0].disposition == "late"


def test_function_boundaries_do_not_require_membership_in_terminal():
    adapter = ResponsesEventAdapter("resp_1")
    call = {"type": "function_call", "status": "completed", "id": "preview",
            "call_id": "call", "name": "read", "arguments": "{}"}
    for event in (
        {"type": "response.output_item.added", "output_index": 1, "item": call},
        {"type": "response.function_call_arguments.delta", "item_id": "preview", "delta": "{"},
        {"type": "response.function_call_arguments.done", "item_id": "preview", "arguments": "{}"},
        {"type": "response.output_item.done", "output_index": 1,
         "item": {**call, "status": "incomplete"}},
    ):
        proposal, = adapter.feed(event)
        assert not proposal.event.complete
    assert adapter.feed(terminal())[0].response_status == "completed"


def test_unsuccessful_terminal_may_omit_finalized_call_and_remains_first():
    adapter = ResponsesEventAdapter("resp_1")
    adapter.feed({"type": "response.output_item.done", "output_index": 1,
                  "item": {"type": "function_call", "status": "completed", "id": "item",
                           "call_id": "call", "name": "read", "arguments": "{}"}})
    incomplete = terminal("incomplete")
    outputs = adapter.feed(incomplete)
    assert json.loads(outputs[0].event.raw) == incomplete
    assert not any(output.event.complete for output in outputs)
    late, = adapter.feed(terminal())
    assert late.disposition == "late" and late.response_status == "incomplete"


def test_function_previews_extensions_and_omissions_do_not_supply_complete_arguments():
    adapter = ResponsesEventAdapter("resp_1")
    added = item_evidence("function_call", call_id="call")
    added["item"].update(name="  ", arguments="placeholder")
    preview = {"type": "response.function_call_arguments.delta", "item_id": "msg_1",
               "output_index": 0, "delta": "partial", "name": "extension", "arguments": "other"}
    extension = {**added, "type": "future.tool", "item": {
        **added["item"], "name": "extension", "status": "completed", "arguments": "other"}}
    named = {**added, "item": {**added["item"], "name": "read"}}
    done = {**named, "type": "response.output_item.done"}
    with_name = {**done["item"], "status": "incomplete", "arguments": "preview"}
    for event in (added, preview, extension, named, {**done, "item": with_name}):
        output, = adapter.feed(event)
        assert not output.event.complete and json.loads(output.event.raw) == event
    with pytest.raises(ValueError, match="^function name changed$"):
        adapter.feed({**done, "item": {**with_name, "name": "read "}})
    adapter.feed({"type": "response.function_call_arguments.done", "item_id": "msg_1",
                  "output_index": 0, "arguments": ""})
    with pytest.raises(ValueError, match="^function arguments changed$"):
        adapter.feed({**done, "item": {**with_name, "status": "completed"}})
    final = terminal()
    final["response"]["output"] = [{"id": "msg_1", "type": "function_call", "status": "completed"}]
    source, proposal = adapter.feed(final)
    assert json.loads(source.event.raw) == final
    assert proposal.event.kind == "tool_proposal" and not proposal.event.complete
    assert readable([source, proposal]).text == ""


def test_terminal_only_function_binds_late_declarations_but_not_later_snapshots():
    final = terminal()
    item = {"id": "file", "type": "function_call", "status": "completed", "call_id": "call",
            "name": "read", "arguments": "{}"}
    final["response"]["output"] = [item]
    adapter = ResponsesEventAdapter("resp_1")
    assert len(adapter.feed(final)) == 2
    duplicate, = adapter.feed({**final, "sequence_number": 9})
    assert duplicate.disposition == "duplicate"
    other = deepcopy(final)
    other["response"]["output"][0].update(name="inspect", arguments="[]")
    late, = adapter.feed(other)
    assert late.disposition == "late" and json.loads(late.event.raw) == other
    done = {"type": "response.function_call_arguments.done", "item_id": "file",
            "output_index": 0, "name": "inspect", "arguments": "[]"}
    with pytest.raises(ValueError, match="^function name changed$"):
        adapter.feed({**done, "arguments": "{}"})
    with pytest.raises(ValueError, match="^function arguments changed$"):
        adapter.feed({**done, "name": "read"})
    assert adapter.feed({**done, "name": "read", "arguments": "{}"})[0].disposition == "late"
    independent = ResponsesEventAdapter("resp_1")
    independent.feed(other)
    assert independent.feed(done)[0].disposition == "late"


def test_tool_arguments_and_reasoning_never_become_effect_observations():
    fixtures = [
        {"type": "response.output_item.added", "output_index": 0,
         "item": {"id": "fc_1", "type": "function_call", "call_id": "call_9",
                  "name": "save_file", "arguments": "", "status": "in_progress"}},
        {"type": "response.function_call_arguments.delta", "item_id": "fc_1",
         "output_index": 0, "delta": '{"path":"café.txt"}'},
        {"type": "response.function_call_arguments.done", "item_id": "fc_1",
         "output_index": 0, "arguments": '{"path":"café.txt"}'},
        {"type": "response.reasoning_text.delta", "item_id": "rs_1",
         "output_index": 1, "content_index": 0, "delta": "hidden rationale"},
        {"type": "response.completed", "response": {
            "id": "resp_1", "status": "completed", "output": [
                {"id": "fc_1", "type": "function_call", "call_id": "call_9",
                 "status": "completed", "arguments": '{"path":"café.txt"}'},
                {"id": "rs_1", "type": "reasoning", "summary": []},
            ]}},
    ]
    outputs = adapt_response_events(fixtures, response_id="resp_1")
    assert readable(outputs).text == ""
    assert not any(o.event.complete or o.event.kind == "tool" for o in outputs)
    assert outputs[1].event.text == '{"path":"café.txt"}'
    assert outputs[1].call_id == outputs[2].call_id == outputs[-2].call_id == "call_9"
    assert outputs[3].event.kind == "reasoning"
    assert outputs[3].event.text is None
    assert "hidden rationale" in readable(outputs, "raw").text
    assert "save_file" in readable(outputs, "raw").text


@pytest.mark.parametrize("event_type,field", [
    ("response.custom_tool_call_input.delta", "delta"),
    ("response.custom_tool_call_input.done", "input"),
])
def test_custom_tool_payload_is_only_a_proposal(event_type, field):
    output = ResponsesEventAdapter("resp_1").feed({
        "type": event_type, "item_id": "custom_1", "call_id": "call_c",
        "output_index": 2, field: "delete('draft.txt')",
    })[0]
    assert (output.event.kind, output.event.text, output.event.complete) == (
        "tool_proposal", "delete('draft.txt')", False,
    )
    assert readable([output]).text == ""


@pytest.mark.parametrize("status,normalized", [("incomplete", "incomplete"), ("failed", "error"),
                                                ("cancelled", "incomplete")])
def test_incomplete_or_failed_response_cannot_publish_completed_item(status, normalized):
    adapter = ResponsesEventAdapter("resp_1")
    fixture = terminal(status)
    fixture["response"]["incomplete_details"] = {"reason": "max_output_tokens"}
    outputs = adapter.feed(fixture)
    assert adapter.response_status == normalized
    assert all(o.response_status == normalized for o in outputs)
    assert outputs[0].status == normalized
    assert outputs[-1].event.text == "Store café ☕ and e\u0301."
    assert not any(o.event.complete for o in outputs)
    assert readable(outputs).text == ""
    assert "max_output_tokens" in readable(outputs, "raw").text


def test_first_terminal_wins_and_late_conflicts_do_not_republish_text():
    adapter = ResponsesEventAdapter("resp_1")
    first = adapter.feed(terminal())
    duplicate_fixture = terminal()
    duplicate_fixture["sequence_number"] = 99
    duplicate = adapter.feed(duplicate_fixture)
    changed = adapter.feed(terminal(text="Different completed text"))
    failed = adapter.feed(terminal("failed"))
    late_delta = adapter.feed(delta("late"))
    assert [o.disposition for o in duplicate + changed + failed + late_delta] == [
        "duplicate", "late", "late", "late",
    ]
    assert all(not o.event.complete for o in duplicate + changed + failed + late_delta)
    assert adapter.response_status == "completed"
    assert failed[0].status == "error"
    assert failed[0].response_status == "completed"
    assert readable(first + duplicate + changed + failed + late_delta).text == "Assistant:\nStore café ☕ and e\u0301."


def test_completion_after_error_does_not_upgrade_partial_stream():
    adapter = ResponsesEventAdapter("resp_1")
    partial = adapter.feed(delta())
    failed = adapter.feed({"type": "error", "code": "server_error", "message": "stream interrupted"})
    late = adapter.feed(terminal())
    assert failed[0].status == adapter.response_status == "error"
    assert late[0].disposition == "late"
    assert readable(partial + failed + late).text == ""
    assert json.loads(failed[0].event.raw)["message"] == "stream interrupted"


def test_unknown_events_remain_raw_metadata_without_prose_or_completion():
    fixture = {"type": "response.future_widget.done", "item_id": "w_1", "call_id": "call_w",
               "output_index": 4, "text": "Pretend success", "status": "completed",
               "future_payload": {"answer": [1, None, True]}}
    output = ResponsesEventAdapter("resp_1").feed(fixture)[0]
    assert (output.event.kind, output.status, output.event.text, output.event.complete) == (
        "metadata", "unknown", None, False,
    )
    assert (output.item_id, output.call_id, output.output_index) == ("w_1", "call_w", 4)
    assert json.loads(output.event.raw) == fixture
    fixture["future_payload"]["answer"].append(2)
    assert json.loads(output.event.raw)["future_payload"]["answer"] == [1, None, True]
    assert readable([output]).mappings[0].omission == "unsupported_kind"
    assert "Pretend success" in readable([output], "raw").text


def test_refusal_and_empty_text_are_explicit_completed_assistant_content():
    fixture = terminal(text="")
    fixture["response"]["output"][0]["content"].append({"type": "refusal", "refusal": "Cannot comply."})
    outputs = ResponsesEventAdapter("resp_1").feed(fixture)
    assert readable(outputs).text == "Assistant:\n\n\nAssistant:\nCannot comply."
    assert outputs[-2].event.text == ""


def test_partial_item_and_unknown_content_cannot_be_promoted():
    fixture = terminal()
    fixture["response"]["output"][0]["status"] = "incomplete"
    fixture["response"]["output"][0]["content"].append({"type": "future_text", "text": "hidden"})
    outputs = ResponsesEventAdapter("resp_1").feed(fixture)
    assert readable(outputs).text == ""
    assert not any(o.event.complete for o in outputs)
    assert "future_text" in readable(outputs, "raw").text


@pytest.mark.parametrize("fixture,error", [
    ([], TypeError),
    ({"type": ""}, ValueError),
    ({"type": "error", "response_id": "resp_other"}, ValueError),
    ({"type": "error", "sequence_number": True}, ValueError),
    ({"type": "error", "output_index": -1}, ValueError),
    ({"type": "error", "item_id": "a", "item": {"id": "b"}}, ValueError),
    ({"type": "error", "x": float("nan")}, ValueError),
    ({"type": "error", "x": (1, 2)}, TypeError),
    ({"type": "error", 1: "key"}, TypeError),
    ({"type": "response.completed", "response": {"id": "resp_1", "status": "incomplete"}}, ValueError),
    ({"type": "response.completed", "response": {"id": "resp_1", "status": "completed"}}, TypeError),
    ({**delta(), "delta": {"private": "do not echo"}}, TypeError),
])
def test_rejection_is_atomic_and_does_not_echo_payload(fixture, error):
    adapter = ResponsesEventAdapter("resp_1")
    with pytest.raises(error) as failure:
        adapter.feed(fixture)
    assert "do not echo" not in str(failure.value)
    assert adapter.response_status == "in_progress"
    assert adapter.feed(terminal())[0].event.reference.source == "events/0"


def test_bad_terminal_content_does_not_commit_status_or_item_state():
    adapter = ResponsesEventAdapter("resp_1")
    bad = terminal()
    bad["response"]["output"][0]["content"][0]["text"] = 7
    with pytest.raises(TypeError, match="string payload"):
        adapter.feed(bad)
    assert adapter.response_status == "in_progress"
    assert readable(adapter.feed(terminal())).text == "Assistant:\nStore café ☕ and e\u0301."


def test_item_identity_is_correlated_and_conflicting_terminal_is_rejected():
    adapter = ResponsesEventAdapter("resp_1")
    adapter.feed({"type": "response.output_item.added", "output_index": 1,
                  "item": {"id": "msg_1", "type": "message"}})
    with pytest.raises(ValueError, match="item identity"):
        adapter.feed(terminal())
    with pytest.raises(ValueError, match="output index changed"):
        adapter.feed(delta())
    assert adapter.response_status == "in_progress"


@pytest.mark.parametrize("shape", ["text", "item", "metadata"])
@pytest.mark.parametrize("conflicting_id,conflicting_index,repaired_index,match", [
    ("msg_1", 1, 0, "output index changed"),
    ("msg_other", 0, 1, "output index claimed"),
])
def test_conflicting_item_indices_leave_budgets_and_correlations_unchanged(
    shape, conflicting_id, conflicting_index, repaired_index, match,
):
    def fixture(index, call_id):
        if shape == "item":
            return {"type": "response.output_item.done", "output_index": index,
                    "item": {"id": conflicting_id, "call_id": call_id, "type": "message"}}
        if shape == "text":
            return {**delta(), "item_id": conflicting_id, "output_index": index,
                    "call_id": call_id}
        return {"type": "response.future", "item_id": conflicting_id,
                "output_index": index, "call_id": call_id}

    first = delta()
    repaired = fixture(repaired_index, "call_valid")
    followup = {"type": "response.future", "item_id": conflicting_id}
    budget = sum(len(json.dumps(event, ensure_ascii=True, separators=(",", ":")))
                 for event in [first, repaired, followup])
    adapter = ResponsesEventAdapter("resp_1", limits=EventOutputLimits(
        max_events=3, max_total_chars=budget,
    ))
    earlier = adapter.feed(first)
    with pytest.raises(ValueError, match=match):
        adapter.feed(fixture(conflicting_index, "call_rejected"))
    assert adapter.response_status == "in_progress"
    assert json.loads(earlier[0].event.raw) == first
    admitted = adapter.feed(repaired) + adapter.feed(followup)
    assert [o.event.reference.source for o in admitted] == ["events/1", "events/2"]
    assert [(o.item_id, o.call_id, o.output_index) for o in admitted] == [
        (conflicting_id, "call_valid", repaired_index),
        (conflicting_id, "call_valid", repaired_index),
    ]


@pytest.mark.parametrize("status", ["completed", "incomplete", "failed", "cancelled"])
@pytest.mark.parametrize("prior_index,item_ids", [
    (None, ["msg_new", "msg_new"]),  # duplicate first seen in this snapshot
    (0, ["msg_1", "msg_1"]),
    (0, ["msg_other"]),  # a new ID claims an established output position
    (1, ["msg_1"]),
    (1, ["msg_new", "msg_other"]),  # reject after staging a new correlation
])
def test_terminal_item_identity_conflicts_reject_the_entire_snapshot(status, prior_index, item_ids):
    first = ({"type": "response.created"} if prior_index is None
             else {**delta(), "output_index": prior_index})
    bad = terminal(status)
    message = bad["response"]["output"][0]
    bad["response"]["output"] = [
        {**deepcopy(message), "id": item_id, "call_id": "call_rejected"}
        for item_id in item_ids
    ]
    followup = {"type": "response.future", "item_id": "msg_new",
                "output_index": 2, "call_id": "call_valid"}
    repaired = terminal(status, text="Validated answer")
    repaired["response"]["output"] = [
        {**deepcopy(repaired["response"]["output"][0]),
         "id": "msg_1" if index == prior_index else f"repair_{index}"}
        for index in range(2)
    ] + [{"id": "msg_new", "type": "reasoning"}]
    budget = sum(len(json.dumps(event, ensure_ascii=True, separators=(",", ":")))
                 for event in [first, followup, repaired])
    adapter = ResponsesEventAdapter("resp_1", limits=EventOutputLimits(
        max_events=3, max_total_chars=budget,
    ))
    earlier = adapter.feed(first)
    with pytest.raises(ValueError, match="terminal item identity"):
        adapter.feed(bad)
    assert adapter.response_status == "in_progress"
    assert not any(o.event.complete for o in earlier)
    assert adapter.feed(followup)[0].event.reference.source == "events/1"
    finished = adapter.feed(repaired)
    assert finished[0].event.reference.source == "events/2"
    assert finished[-1].call_id == "call_valid"
    assert readable(finished).text == (
        "Assistant:\nValidated answer\n\nAssistant:\nValidated answer"
        if status == "completed" else ""
    )


def test_terminal_top_level_identity_must_agree_with_snapshot():
    adapter = ResponsesEventAdapter("resp_1")
    with pytest.raises(ValueError, match="terminal item identity"):
        adapter.feed({**terminal(), "item_id": "msg_other", "output_index": 0})
    assert adapter.response_status == "in_progress"
    assert adapter.feed(terminal())[0].event.reference.source == "events/0"


def test_repeated_matching_item_evidence_retains_one_completed_presentation():
    adapter = ResponsesEventAdapter("resp_1")
    outputs = adapter.feed({"type": "response.future", "item_id": "msg_1"})
    outputs += adapter.feed(delta()) + adapter.feed(delta())
    finished = adapter.feed(terminal())
    duplicate = adapter.feed(terminal())
    late = adapter.feed({"type": "response.future", "item_id": "msg_1"})
    assert (late[0].item_id, late[0].output_index, late[0].disposition) == ("msg_1", 0, "late")
    with pytest.raises(ValueError, match="output index claimed"):
        adapter.feed({**delta(), "item_id": "msg_other"})
    assert duplicate[0].disposition == "duplicate"
    all_outputs = outputs + finished + duplicate + late
    assert sum(o.event.complete for o in all_outputs) == 1
    assert readable(all_outputs).text == "Assistant:\nStore café ☕ and e\u0301."


def test_terminal_snapshot_establishes_item_correlation_for_later_evidence():
    adapter = ResponsesEventAdapter("resp_1")
    adapter.feed(terminal())
    late = adapter.feed({"type": "response.future", "item_id": "msg_1"})
    assert (late[0].output_index, late[0].disposition) == (0, "late")
    with pytest.raises(ValueError, match="output index changed"):
        adapter.feed({**delta(), "output_index": 1})
    with pytest.raises(ValueError, match="output index claimed"):
        adapter.feed({**delta(), "item_id": "msg_other"})
    assert adapter.response_status == "completed"


@pytest.mark.parametrize("item_type", ["function_call", "custom_tool_call"])
@pytest.mark.parametrize("status,normalized", [
    ("completed", "completed"), ("incomplete", "incomplete"),
    ("failed", "error"), ("cancelled", "incomplete"),
])
def test_terminal_snapshot_carries_forward_omitted_call_id(item_type, status, normalized):
    adapter = ResponsesEventAdapter("resp_1")
    added = adapter.feed({
        "type": "response.output_item.added", "output_index": 0,
        "item": {"id": "fc_1", "type": item_type, "call_id": "call_9",
                 "status": "in_progress"},
    })
    fixture = {"type": f"response.{status}", "response": {
        "id": "resp_1", "status": status, "output": [
            {"id": "fc_1", "type": item_type, "status": "completed"},
        ],
    }}
    finished = adapter.feed(fixture)
    assert adapter.response_status == normalized
    assert [o.input_index for o in added + finished] == [0, 1, 1]
    assert (finished[-1].response_id, finished[-1].item_id,
            finished[-1].call_id, finished[-1].output_index) == (
        "resp_1", "fc_1", "call_9", 0,
    )
    assert finished[-1].event.reference == SourceRef(
        "responses", "events/1/response/output/0", "resp_1",
    )
    assert finished[-1].event.kind == "tool_proposal"
    assert all(o.response_status == normalized for o in finished)
    assert all(not o.event.complete for o in added + finished)
    assert readable(added + finished).text == ""
    assert json.loads(finished[0].event.raw) == fixture
    assert "call_id" not in fixture["response"]["output"][0]
    duplicate = adapter.feed(deepcopy(fixture))
    assert len(duplicate) == 1
    assert duplicate[0].disposition == "duplicate"


def test_supplied_conflicting_terminal_call_id_is_rejected_atomically():
    adapter = ResponsesEventAdapter("resp_1")
    adapter.feed({
        "type": "response.output_item.added", "output_index": 0,
        "item": {"id": "fc_1", "type": "function_call", "call_id": "call_9"},
    })
    fixture = {"type": "response.completed", "response": {
        "id": "resp_1", "status": "completed", "output": [
            {"id": "fc_1", "type": "function_call", "call_id": "call_other",
             "status": "completed"},
        ],
    }}
    with pytest.raises(ValueError, match="terminal item identity"):
        adapter.feed(fixture)
    assert adapter.response_status == "in_progress"
    del fixture["response"]["output"][0]["call_id"]
    recovered = adapter.feed(fixture)
    assert recovered[0].event.reference.source == "events/1"
    assert recovered[-1].call_id == "call_9"
    assert adapter.response_status == "completed"


@pytest.mark.parametrize("shape", [
    "metadata", "function_arguments", "custom_input", "function_added",
    "function_done", "custom_added", "custom_done",
])
def test_call_id_cannot_be_claimed_by_another_event_item(shape):
    first = {"type": "response.future", "item_id": "owner", "output_index": 0,
             "call_id": "private-call-marker"}

    def fixture(call_id):
        if shape.endswith(("_added", "_done")):
            family, phase = shape.split("_")
            return {"type": f"response.output_item.{phase}", "output_index": 1,
                    "item": {"id": "other", "call_id": call_id,
                             "type": f"{family}_tool_call" if family == "custom"
                             else "function_call", "arguments": "private-arguments-marker"}}
        event_type = {
            "metadata": "response.future",
            "function_arguments": "response.function_call_arguments.delta",
            "custom_input": "response.custom_tool_call_input.delta",
        }[shape]
        return {"type": event_type, "item_id": "other", "output_index": 1,
                "call_id": call_id, "delta": "private-arguments-marker"}

    repaired = fixture("call_other")
    omitted = {"type": "response.future", "item_id": "other"}
    valid = [first, repaired, repaired, omitted]
    budget = sum(len(json.dumps(e, ensure_ascii=True, separators=(",", ":"))) for e in valid)
    adapter = ResponsesEventAdapter("resp_1", limits=EventOutputLimits(
        max_events=4, max_total_chars=budget,
    ))
    earlier = adapter.feed(first)
    with pytest.raises(ValueError, match="call identity claimed") as failure:
        adapter.feed(fixture("private-call-marker"))
    assert "private-call-marker" not in str(failure.value)
    assert "private-arguments-marker" not in str(failure.value)
    outputs = earlier + adapter.feed(repaired) + adapter.feed(repaired) + adapter.feed(omitted)
    assert [o.event.reference.source for o in outputs] == [
        "events/0", "events/1", "events/2", "events/3",
    ]
    assert [(o.item_id, o.call_id, o.output_index) for o in outputs] == [
        ("owner", "private-call-marker", 0), ("other", "call_other", 1),
        ("other", "call_other", 1), ("other", "call_other", 1),
    ]
    assert [json.loads(o.event.raw) for o in outputs] == valid
    assert adapter.response_status == "in_progress"


@pytest.mark.parametrize("status", ["completed", "incomplete", "failed", "cancelled"])
@pytest.mark.parametrize("conflict_source", ["earlier_event", "snapshot", "top_level"])
def test_terminal_call_ownership_conflict_rolls_back_all_staged_correlations(status, conflict_source):
    first = {"type": "response.future", "item_id": "owner", "output_index": 3,
             "call_id": "call_owner"}
    bad = {"type": f"response.{status}", "response": {
        "id": "resp_1", "status": status, "output": [
            {"id": "new_a", "type": "function_call", "call_id": "call_a"},
            {"id": "new_b", "type": "custom_tool_call", "call_id": "call_b"},
        ],
    }}
    if conflict_source == "top_level":
        bad.update(item_id="intruder", output_index=2, call_id="call_b")
    else:
        bad["response"]["output"].append({
            "id": "intruder", "type": "reasoning",
            "call_id": "call_owner" if conflict_source == "earlier_event" else "call_b",
        })
    # Reuse the rejected batch's IDs at swapped indices and with swapped calls.
    # A partial commit of any correlation would make these valid events fail.
    reuse_a = {"type": "response.future", "item_id": "new_a", "output_index": 1,
               "call_id": "call_b"}
    reuse_b = {"type": "response.future", "item_id": "new_b", "output_index": 0,
               "call_id": "call_a"}
    repaired = terminal(status, "Validated answer")
    repaired["response"]["output"] = [
        {"id": "new_b", "type": "custom_tool_call", "status": "completed"},
        {"id": "new_a", "type": "function_call", "status": "completed"},
        {"id": "intruder", "type": "reasoning", "call_id": "call_fixed"},
        {"id": "owner", "type": "function_call"},
        repaired["response"]["output"][0],
    ]
    valid = [first, reuse_a, reuse_b, repaired]
    budget = sum(len(json.dumps(e, ensure_ascii=True, separators=(",", ":"))) for e in valid)
    adapter = ResponsesEventAdapter("resp_1", limits=EventOutputLimits(
        max_events=4, max_total_chars=budget,
    ))
    earlier = adapter.feed(first)
    with pytest.raises(ValueError, match="call identity claimed"):
        adapter.feed(bad)
    assert adapter.response_status == "in_progress"
    outputs = earlier + adapter.feed(reuse_a) + adapter.feed(reuse_b) + adapter.feed(repaired)
    assert [o.event.reference.source for o in outputs] == [
        "events/0", "events/1", "events/2", "events/3",
        "events/3/response/output/0", "events/3/response/output/1",
        "events/3/response/output/2", "events/3/response/output/3",
        "events/3/response/output/4", "events/3/response/output/4/content/0",
    ]
    assert [(o.item_id, o.call_id, o.output_index) for o in outputs] == [
        ("owner", "call_owner", 3), ("new_a", "call_b", 1), ("new_b", "call_a", 0),
        (None, None, None), ("new_b", "call_a", 0), ("new_a", "call_b", 1),
        ("intruder", "call_fixed", 2), ("owner", "call_owner", 3),
        ("msg_1", None, 4), ("msg_1", None, 4),
    ]
    assert [json.loads(o.event.raw) for o in outputs if o.event.raw is not None] == valid
    assert adapter.response_status == {"failed": "error", "cancelled": "incomplete"}.get(status, status)
    assert sum(o.event.complete for o in outputs) == (1 if status == "completed" else 0)
    assert readable(outputs).text == ("Assistant:\nValidated answer" if status == "completed" else "")


def test_unidentified_call_evidence_does_not_claim_items_and_adapters_are_independent():
    anonymous = {"type": "response.future", "call_id": "call_shared", "output_index": 0}
    adapter = ResponsesEventAdapter("resp_1")
    first = adapter.feed(anonymous)[0]
    assert (first.item_id, first.call_id, first.output_index) == (None, "call_shared", 0)
    claimed = adapter.feed({**anonymous, "item_id": "real_item", "output_index": 1})[0]
    uncorrelated = adapter.feed({"type": "response.future", "call_id": "call_shared"})[0]
    assert (uncorrelated.item_id, uncorrelated.output_index) == (None, None)
    assert json.loads(uncorrelated.event.raw) == {"type": "response.future", "call_id": "call_shared"}
    independent = ResponsesEventAdapter("resp_2").feed({**anonymous, "item_id": "other_item"})[0]
    assert (claimed.item_id, claimed.call_id, claimed.output_index) == ("real_item", "call_shared", 1)
    assert (independent.item_id, independent.call_id, independent.output_index) == (
        "other_item", "call_shared", 0,
    )


@pytest.mark.parametrize("known_items", [False, True])
@pytest.mark.parametrize("shape", [
    "metadata", "function_arguments", "custom_input", "function_added",
    "function_done", "custom_added", "custom_done",
])
def test_call_ownership_first_observed_after_terminal_is_retained(shape, known_items):
    finished = terminal(text="Original answer")
    if known_items:
        finished["response"]["output"].extend([
            # Keep the observed item's kind compatible with the late family;
            # this test isolates call ownership, not a semantic-kind conflict.
            {"id": "function", "type": "custom_tool_call" if shape.startswith("custom") else "function_call"},
            {"id": "custom", "type": "custom_tool_call"},
        ])

    def fixture(item_id, output_index):
        if shape.endswith(("_added", "_done")):
            family, phase = shape.split("_")
            return {"type": f"response.output_item.{phase}", "output_index": output_index,
                    "item": {"id": item_id, "call_id": "private-late-call",
                             "type": "function_call" if family == "function" else "custom_tool_call"}}
        event_type = {
            "metadata": "response.future",
            "function_arguments": "response.function_call_arguments.delta",
            "custom_input": "response.custom_tool_call_input.delta",
        }[shape]
        return {"type": event_type, "item_id": item_id, "output_index": output_index,
                "call_id": "private-late-call", "delta": "private-late-arguments"}

    observed = fixture("function", 1)
    omitted = {"type": "response.future", "item_id": "function"}
    repaired = {"type": "response.future", "item_id": "custom", "output_index": 2,
                "call_id": "call_custom"}
    valid = [finished, observed, observed, omitted, repaired, finished]
    budget = sum(len(json.dumps(e, ensure_ascii=True, separators=(",", ":"))) for e in valid)
    adapter = ResponsesEventAdapter("resp_1", limits=EventOutputLimits(
        max_events=6, max_total_chars=budget,
    ))
    outputs = adapter.feed(finished) + adapter.feed(observed)
    with pytest.raises(ValueError, match="call identity claimed") as failure:
        adapter.feed(fixture("custom", 2))
    assert "private-late-call" not in str(failure.value)
    assert "private-late-arguments" not in str(failure.value)
    later = (adapter.feed(observed) + adapter.feed(omitted)
             + adapter.feed(repaired) + adapter.feed(deepcopy(finished)))
    assert [(o.event.reference.source, o.item_id, o.call_id, o.output_index, o.disposition)
            for o in later] == [
        ("events/2", "function", "private-late-call", 1, "late"),
        ("events/3", "function", "private-late-call", 1, "late"),
        ("events/4", "custom", "call_custom", 2, "late"),
        ("events/5", None, None, None, "duplicate"),
    ]
    assert [json.loads(o.event.raw) for o in outputs + later if o.event.raw is not None] == valid
    assert all(o.response_status == "completed" for o in outputs + later)
    assert adapter.response_status == "completed"
    assert sum(o.event.complete for o in outputs + later) == 1
    assert readable(outputs + later).text == "Assistant:\nOriginal answer"


def test_invalid_late_event_does_not_reserve_new_correlations_or_budget():
    finished = terminal(text="Original answer")
    bad = {"type": "response.function_call_arguments.delta", "item_id": "new_a",
           "output_index": 1, "call_id": "call_a", "delta": None}
    reuse_a = {"type": "response.future", "item_id": "new_a",
               "output_index": 2, "call_id": "call_b"}
    reuse_b = {"type": "response.future", "item_id": "new_b",
               "output_index": 1, "call_id": "call_a"}
    omitted = {"type": "response.future", "item_id": "new_a"}
    valid = [finished, reuse_a, reuse_b, omitted]
    budget = sum(len(json.dumps(e, ensure_ascii=True, separators=(",", ":"))) for e in valid)
    adapter = ResponsesEventAdapter("resp_1", limits=EventOutputLimits(
        max_events=4, max_total_chars=budget,
    ))
    outputs = adapter.feed(finished)
    with pytest.raises(TypeError, match="requires a string payload"):
        adapter.feed(bad)
    later = adapter.feed(reuse_a) + adapter.feed(reuse_b) + adapter.feed(omitted)
    assert [(o.event.reference.source, o.item_id, o.call_id, o.output_index)
            for o in later] == [
        ("events/1", "new_a", "call_b", 2),
        ("events/2", "new_b", "call_a", 1),
        ("events/3", "new_a", "call_b", 2),
    ]
    assert [json.loads(o.event.raw) for o in outputs + later if o.event.raw is not None] == valid
    assert all(o.disposition == "late" and not o.event.complete for o in later)
    assert adapter.response_status == "completed"
    assert readable(outputs + later).text == "Assistant:\nOriginal answer"


def test_snapshot_call_ownership_preserves_first_terminal_and_late_evidence_policies():
    adapter = ResponsesEventAdapter("resp_1")
    finished = terminal()
    finished["response"]["output"].append({
        "id": "tool", "type": "function_call", "call_id": "call_tool", "status": "completed",
    })
    outputs = adapter.feed(finished)
    # Repeated/omitted identities stay correlated even after termination.
    outputs += adapter.feed({"type": "response.future", "item_id": "tool", "call_id": "call_tool"})
    late = adapter.feed({"type": "response.future", "item_id": "tool"})
    assert (late[0].item_id, late[0].call_id, late[0].output_index) == ("tool", "call_tool", 1)
    assert json.loads(late[0].event.raw) == {"type": "response.future", "item_id": "tool"}
    with pytest.raises(ValueError, match="call identity claimed"):
        adapter.feed({"type": "response.future", "item_id": "intruder", "call_id": "call_tool"})
    duplicate = adapter.feed(deepcopy(finished))
    conflicting = deepcopy(finished)
    conflicting["response"]["output"].append({
        "id": "intruder", "type": "custom_tool_call", "call_id": "call_tool",
    })
    late_terminal = adapter.feed(conflicting)
    assert [(o.event.reference.source, o.disposition) for o in duplicate + late_terminal] == [
        ("events/3", "duplicate"), ("events/4", "late"),
    ]
    assert adapter.response_status == "completed"
    assert sum(o.event.complete for o in outputs + late + duplicate + late_terminal) == 1


@pytest.mark.parametrize("conflict_shape", ["arguments", "nested_item", "terminal"])
def test_streaming_turn_closes_on_call_ownership_conflict_without_admitting_it(conflict_shape):
    class FixtureStream:
        def __init__(self, events):
            self.events = iter(events)
            self.read_count = 0
            self.close_count = 0

        def __iter__(self):
            return self

        def __next__(self):
            self.read_count += 1
            return next(self.events)

        def close(self):
            self.close_count += 1

    class FixtureClient:
        def __init__(self, stream):
            self.fixture_stream = stream
            self.payloads = []

        def stream(self, payload):
            self.payloads.append(payload)
            return self.fixture_stream

    earlier = [delta("Admitted preview"), {
        "type": "response.function_call_arguments.delta", "item_id": "owner",
        "output_index": 1, "call_id": "private-call-marker", "delta": "{}",
    }]
    if conflict_shape == "arguments":
        bad = {"type": "response.custom_tool_call_input.delta", "item_id": "intruder",
               "output_index": 2, "call_id": "private-call-marker",
               "delta": "private-arguments-marker"}
    elif conflict_shape == "nested_item":
        bad = {"type": "response.output_item.done", "output_index": 2, "item": {
            "id": "intruder", "type": "custom_tool_call", "call_id": "private-call-marker",
            "input": "private-arguments-marker",
        }}
    else:
        bad = terminal(text="private-provider-content")
        bad["response"]["output"].extend([
            {"id": "owner", "type": "function_call", "call_id": "private-call-marker"},
            {"id": "intruder", "type": "custom_tool_call", "call_id": "private-call-marker",
             "input": "private-arguments-marker"},
        ])
    stream = FixtureStream(earlier + [bad, terminal(text="Never admitted")])
    client = FixtureClient(stream)
    payload = {"model": "fixture-model", "input": "Explain labels"}
    turn = StreamingTurn(client, payload, response_id="resp_1")
    result = turn.run()
    assert result.status == result.telemetry["status"] == "failed"
    assert result.error == "malformed_event"
    assert result.cleanup_error is None
    assert result.terminal_status is None
    assert result.raw_evidence == tuple(earlier)
    assert [o.event.reference.source for o in result.output_events] == ["events/0", "events/1"]
    assert [json.loads(o.event.raw) for o in result.output_events] == earlier
    assert [(o.item_id, o.call_id, o.output_index) for o in result.output_events] == [
        ("msg_1", None, 0), ("owner", "private-call-marker", 1),
    ]
    assert [o.event.text for o in result.output_events] == ["Admitted preview", "{}"]
    assert not any(o.event.complete for o in result.output_events)
    assert result.telemetry["event_count"] == 2
    diagnostics = json.dumps({"error": result.error, "cleanup_error": result.cleanup_error,
                              "telemetry": result.telemetry})
    assert all(marker not in diagnostics for marker in [
        "private-call-marker", "private-arguments-marker", "private-provider-content",
        "Admitted preview",
    ])
    assert turn.run() is turn.close() is result
    assert client.payloads == [payload]
    assert stream.read_count == 3
    assert stream.close_count == 1


@pytest.mark.parametrize("bad_text", ["\ud800", "\udc00", "\ud83d\ude80"])
@pytest.mark.parametrize("shape", ["delta", "unknown", "terminal"])
def test_streaming_turn_closes_once_on_surrogate_evidence_after_admitted_delta(bad_text, shape):
    class DictionaryStream:
        def __init__(self, events):
            self.events = iter(events)
            self.read_count = self.close_count = 0

        def __iter__(self):
            return self

        def __next__(self):
            self.read_count += 1
            return next(self.events)

        def close(self):
            self.close_count += 1

    class DictionaryClient:
        def __init__(self, stream):
            self.stream_object = stream
            self.payloads = []

        def stream(self, payload):
            self.payloads.append(payload)
            return self.stream_object

    first = delta("Earlier \U0001f680 e\u0301 preview")
    if shape == "delta":
        bad = delta("private-invalid-" + bad_text)
    elif shape == "unknown":
        bad = {"type": "response.future", "unknown": [{"private-invalid-" + bad_text: "value"}]}
    else:
        bad = terminal(text="Unpublished answer")
        bad["response"]["output"].append({
            "id": "late_bad_item", "type": "message", "role": "assistant", "status": "completed",
            "content": [{"type": "output_text", "text": "private-invalid-" + bad_text}],
        })
    fixtures = [first, bad, terminal(text="Never read")]
    before = deepcopy(fixtures)
    stream = DictionaryStream(fixtures)
    client = DictionaryClient(stream)
    payload = {"model": "fixture-model", "input": "Explain labels"}
    turn = StreamingTurn(client, payload, response_id="resp_1", origin="dictionary-stream", turn="turn-7")
    result = turn.run()
    assert result.status == result.telemetry["status"] == "failed"
    assert result.error == "malformed_event"
    assert result.cleanup_error is None
    assert result.terminal_status is None
    assert result.raw_evidence == (first,)
    assert len(result.output_events) == 1
    output, = result.output_events
    assert output.event.reference == SourceRef("dictionary-stream", "events/0", "turn-7", 3)
    assert json.loads(output.event.raw) == first
    assert output.event.text == "Earlier \U0001f680 e\u0301 preview"
    assert output.response_status == "in_progress"
    assert not output.event.complete
    assert readable(result.output_events).text == ""
    assert result.telemetry["event_count"] == 1
    diagnostics = json.dumps({"error": result.error, "cleanup_error": result.cleanup_error,
                              "telemetry": result.telemetry})
    assert "private-invalid-" not in diagnostics
    assert fixtures == before
    assert turn.run() is turn.close() is result
    assert client.payloads == [payload]
    assert stream.read_count == 2
    assert stream.close_count == 1


@pytest.mark.parametrize("limits,fixture", [
    (EventOutputLimits(max_event_chars=30), delta()),
    (EventOutputLimits(max_total_chars=30), delta()),
    (EventOutputLimits(max_depth=1), {"type": "new", "data": [[1]]}),
    (EventOutputLimits(max_nodes=3), {"type": "new", "data": [1, 2, 3]}),
])
def test_resource_limits_fail_visibly(limits, fixture):
    with pytest.raises(ValueError, match="budget"):
        ResponsesEventAdapter("resp_1", limits=limits).feed(fixture)


def test_cycles_fail_with_bounded_depth():
    fixture = {"type": "new"}
    fixture["cycle"] = fixture
    with pytest.raises(ValueError, match="structure budget"):
        ResponsesEventAdapter("resp_1").feed(fixture)


def test_stream_limit_consumes_only_one_overflow_event():
    pulled = []

    def source():
        for index in range(100):
            pulled.append(index)
            yield delta(sequence=index)

    with pytest.raises(ValueError, match="event budget"):
        adapt_response_events(source(), response_id="resp_1", limits=EventOutputLimits(max_events=2))
    assert pulled == [0, 1, 2]


def test_batch_budget_rejection_releases_retained_file_reader_before_raising(tmp_path):
    saved = tmp_path / "events.jsonl"
    saved.write_text('{"type":"response.future","text":"café"}\n' * 2, encoding="utf-8")
    readers, pulled, finalized = [], [], []

    def source():
        try:
            with saved.open(encoding="utf-8") as reader:
                readers.append(reader)
                for line in reader:
                    pulled.append(line)
                    yield json.loads(line)
                pytest.fail("batch must not drain beyond the overflow event")
        finally:
            finalized.append("reader released")

    retained = source()
    try:
        with pytest.raises(ValueError, match="^stream exceeds event budget$"):
            adapt_response_events(retained, response_id="resp_1",
                                  limits=EventOutputLimits(max_events=1))
        assert len(pulled) == 2
        assert readers[0].closed
        assert finalized == ["reader released"]
        with saved.open(encoding="utf-8") as reused:
            assert json.loads(reused.readline()) == {"type": "response.future", "text": "café"}
    finally:
        retained.close()


class _BatchReader:
    """Count acquisition, pulls and cleanup independently of adapter output."""

    def __init__(self, events, *, iteration_error=None, cleanup_error=None):
        self.events = iter(events)
        self.iteration_error = iteration_error
        self.cleanup_error = cleanup_error
        self.pulls = self.close_count = 0

    def __iter__(self):
        pytest.fail("the acquired iterator must not be acquired again")

    def __next__(self):
        self.pulls += 1
        try:
            return next(self.events)
        except StopIteration:
            if self.iteration_error is not None:
                raise self.iteration_error
            raise

    def close(self):
        self.close_count += 1
        if self.cleanup_error is not None:
            raise self.cleanup_error


class _BatchEvents:
    def __init__(self, reader, *, acquisition_error=None):
        self.reader = reader
        self.acquisition_error = acquisition_error
        self.acquisitions = self.close_count = 0

    def __iter__(self):
        self.acquisitions += 1
        if self.acquisition_error is not None:
            raise self.acquisition_error
        return self.reader

    def close(self):
        self.close_count += 1
        pytest.fail("the iterable does not own the acquired reader")


@pytest.mark.parametrize("options", [{}, {"cancellation": None}, {"cancellation": CancellationToken()}])
def test_batch_success_closes_only_acquired_reader_and_preserves_formatted_provenance(options):
    fixture = terminal(text="Use Python 3.14")
    reader = _BatchReader([fixture])
    events = _BatchEvents(reader)
    outputs = adapt_response_events(events, response_id="resp_1", origin="saved", turn="turn-2",
                                    **options)
    assert (events.acquisitions, events.close_count, reader.close_count, reader.pulls) == (1, 0, 1, 2)
    assert json.loads(outputs[0].event.raw) == fixture
    assert outputs[-1].event.text == "Use Python 3.14"
    assert outputs[-1].event.complete
    view = format_events([o.event for o in outputs])
    assert view.text == "Assistant:\nUse Python 3.14"
    assert view.mappings[-1].reference == SourceRef(
        "saved", "events/0/response/output/0/content/0", "turn-2", 8,
    )


def test_batch_invalid_or_requested_token_prevents_acquisition():
    class UnsupportedToken:
        def checkpoint(self):
            pytest.fail("unsupported tokens must not be called")

    reader = _BatchReader([terminal()])
    events = _BatchEvents(reader)
    for invalid in (False, "stop", UnsupportedToken()):
        with pytest.raises(TypeError, match="^cancellation must be a CancellationToken or None$"):
            adapt_response_events(events, response_id="resp_1", cancellation=invalid)
    token = CancellationToken(turn_id="saved-preview")
    token.request("Stop saved preview")
    before = token.snapshot()
    with pytest.raises(CancellationRequested) as caught:
        adapt_response_events(events, response_id="resp_1", cancellation=token)
    assert caught.value.reason == str(caught.value) == "Stop saved preview"
    assert caught.value.turn_id == "saved-preview"
    assert token.snapshot() == before
    assert (events.acquisitions, events.close_count, reader.pulls, reader.close_count) == (0, 0, 0, 0)


def test_batch_cancel_first_file_yield_releases_reader_and_preserves_saved_evidence(tmp_path, monkeypatch):
    saved = tmp_path / "events.jsonl"
    fixtures = [delta(text="Preview \U0001f680 e\u0301"), terminal(text="Saved answer \U0001f680 e\u0301")]
    original = ("\n".join(json.dumps(event, ensure_ascii=False) for event in fixtures) + "\n").encode("utf-8")
    saved.write_bytes(original)
    readers, pulls, finalized, feeds = [], [], [], []
    real_feed = ResponsesEventAdapter.feed

    def feed(adapter, event):
        feeds.append(event)
        return real_feed(adapter, event)

    monkeypatch.setattr(ResponsesEventAdapter, "feed", feed)

    def source(token, stop):
        try:
            with saved.open(encoding="utf-8") as reader:
                readers.append(reader)
                for index, line in enumerate(reader):
                    pulls.append(index)
                    event = json.loads(line)
                    if stop:
                        token.request("Stop saved preview")
                    yield event
        finally:
            finalized.append("released")

    token = CancellationToken(turn_id="saved-preview")
    retained = source(token, True)
    not_returned = object()
    output = not_returned
    try:
        with pytest.raises(CancellationRequested) as caught:
            output = adapt_response_events(retained, response_id="resp_1", cancellation=token)
        assert caught.value.reason == "Stop saved preview"
        assert caught.value.turn_id == "saved-preview"
        assert output is not_returned
        assert pulls == [0]  # The saved terminal was never consumed.
        assert feeds == []
        assert readers[0].closed
        assert finalized == ["released"]
        assert inspect.getgeneratorstate(retained) == inspect.GEN_CLOSED
        assert saved.read_bytes() == original
        assert not token.snapshot().stopped
        assert not token.snapshot().closed
        assert not token.snapshot().external_outcome_unknown
    finally:
        retained.close()

    fresh = CancellationToken(turn_id="saved-preview")
    before = fresh.snapshot()
    reopened = source(fresh, False)
    try:
        output = adapt_response_events(reopened, response_id="resp_1", origin="saved-jsonl",
                                       turn="saved-preview", cancellation=fresh)
    finally:
        reopened.close()
    assert pulls == [0, 0, 1]
    assert all(reader.closed for reader in readers)
    assert finalized == ["released", "released"]
    assert feeds == fixtures
    assert fresh.snapshot() == before
    assert [json.loads(item.event.raw) for item in output if item.event.raw is not None] == fixtures
    assert [item.event.reference for item in output] == [
        SourceRef("saved-jsonl", "events/0", "saved-preview", 3),
        SourceRef("saved-jsonl", "events/1", "saved-preview", 8),
        SourceRef("saved-jsonl", "events/1/response/output/0", "saved-preview", 8),
        SourceRef("saved-jsonl", "events/1/response/output/0/content/0", "saved-preview", 8),
    ]
    assert output[-1].event.text == "Saved answer \U0001f680 e\u0301"
    assert output[-1].event.complete
    assert output[-1].response_status == "completed"
    view = readable(output)
    assert view.text == "Assistant:\nSaved answer \U0001f680 e\u0301"
    assert view.mappings[-1].reference == output[-1].event.reference
    assert saved.read_bytes() == original


def test_batch_cancel_during_acquisition_closes_without_pulling():
    token = CancellationToken()

    class Events(_BatchEvents):
        def __iter__(self):
            reader = super().__iter__()
            token.request("stop during acquisition")
            return reader

    reader = _BatchReader([terminal()])
    events = Events(reader)
    with pytest.raises(CancellationRequested, match="^stop during acquisition$"):
        adapt_response_events(events, response_id="resp_1", cancellation=token)
    assert (events.acquisitions, events.close_count, reader.pulls, reader.close_count) == (1, 0, 0, 1)


@pytest.mark.parametrize("boundary", ["feed", "exhaustion", "close"])
def test_batch_cancel_after_successful_work_prevents_completed_return(boundary, monkeypatch):
    token = CancellationToken()
    real_feed = ResponsesEventAdapter.feed

    def feed(adapter, event):
        output = real_feed(adapter, event)
        if boundary == "feed":
            token.request("stop during feed")
        return output

    monkeypatch.setattr(ResponsesEventAdapter, "feed", feed)

    class Reader(_BatchReader):
        def __next__(self):
            try:
                return super().__next__()
            except StopIteration:
                if boundary == "exhaustion":
                    token.request("stop during exhaustion")
                raise

        def close(self):
            super().close()
            if boundary == "close":
                token.request("stop during close")

    reader = Reader([terminal(text="Saved answer")])
    events = _BatchEvents(reader)
    with pytest.raises(CancellationRequested, match="^stop during " + boundary + "$"):
        adapt_response_events(events, response_id="resp_1", cancellation=token)
    assert (events.acquisitions, events.close_count, reader.close_count) == (1, 0, 1)
    assert reader.pulls == (1 if boundary == "feed" else 2)


def test_batch_exhaustion_does_not_attach_reader_return_value_to_cancellation():
    token = CancellationToken(turn_id="saved-preview")

    def saved_events():
        yield terminal(text="Saved answer")
        token.request("Stop saved preview")
        return "private archive metadata"

    with pytest.raises(CancellationRequested) as caught:
        adapt_response_events(saved_events(), response_id="resp_1", cancellation=token)
    assert caught.value.reason == "Stop saved preview"
    assert caught.value.turn_id == "saved-preview"
    assert caught.value.__context__ is None


@pytest.mark.parametrize("failure_at", ["acquisition", "pull", "feed"])
def test_batch_caller_failure_stays_primary_over_unobserved_request_and_cleanup(failure_at, monkeypatch):
    token = CancellationToken()
    primary = KeyboardInterrupt("caller failed")
    cleanup = OSError("cleanup failed")

    def fail():
        token.request("stop saved preview")
        raise primary

    class Reader(_BatchReader):
        def __next__(self):
            if failure_at == "pull":
                self.pulls += 1
                fail()
            return super().__next__()

    class Events(_BatchEvents):
        def __iter__(self):
            if failure_at == "acquisition":
                self.acquisitions += 1
                fail()
            return super().__iter__()

    def feed(*args):
        fail()

    if failure_at == "feed":
        monkeypatch.setattr(ResponsesEventAdapter, "feed", feed)
    reader = Reader([terminal()], cleanup_error=cleanup)
    events = Events(reader)
    with pytest.raises(KeyboardInterrupt) as caught:
        adapt_response_events(events, response_id="resp_1", cancellation=token)
    assert caught.value is primary
    assert caught.value.__cause__ is (None if failure_at == "acquisition" else cleanup)
    assert (events.acquisitions, events.close_count) == (1, 0)
    assert (reader.pulls, reader.close_count) == ((0, 0) if failure_at == "acquisition" else (1, 1))


@pytest.mark.parametrize("deferred_cleanup", [False, True])
def test_batch_observed_cancellation_retains_identity_when_cleanup_fails(deferred_cleanup):
    observed = []

    class Token(CancellationToken):
        def checkpoint(self):
            try:
                super().checkpoint()
            except CancellationRequested as error:
                observed.append(error)
                raise

    token = Token(turn_id="saved-preview")
    cleanup = OSError("cleanup failed")
    entries, returned = [], []

    class Reader(_BatchReader):
        def __next__(self):
            event = super().__next__()
            token.request("Stop saved preview")
            return event

        def close(self):
            self.close_count += 1
            if deferred_cleanup:
                result = _deferred_batch_cleanup("generator", entries)()
                returned.append(result)
                return result
            raise cleanup

    reader = Reader([delta(), terminal()])
    with pytest.raises(CancellationRequested) as caught:
        adapt_response_events(_BatchEvents(reader), response_id="resp_1", cancellation=token)
    assert len(observed) == 1
    assert caught.value is observed[0]
    assert caught.value.reason == "Stop saved preview"
    assert caught.value.turn_id == "saved-preview"
    assert (reader.pulls, reader.close_count) == (1, 1)
    if deferred_cleanup:
        assert type(caught.value.__cause__) is TypeError
        assert str(caught.value.__cause__) == "event iterator cleanup must be synchronous"
        assert inspect.getgeneratorstate(returned[0]) == inspect.GEN_CLOSED
    else:
        assert caught.value.__cause__ is cleanup
    assert entries == []


@pytest.mark.parametrize("fixtures,limits,message", [
    ([{"type": "response.future"}] * 3, EventOutputLimits(max_events=1),
     "stream exceeds event budget"),
    ([{"type": "response.future", "extension": [[1]]}, terminal()], EventOutputLimits(max_depth=1),
     "event exceeds JSON structure budget"),
    ([{"type": "response.future", "extension": "\ud800"}, terminal()], EventOutputLimits(),
     "text must contain only Unicode scalar values"),
    ([None, terminal()], EventOutputLimits(), "event must be a JSON dictionary"),
])
def test_batch_rejection_closes_reader_once_without_draining(fixtures, limits, message):
    reader = _BatchReader(fixtures)
    events = _BatchEvents(reader)
    with pytest.raises((ValueError, TypeError)) as failure:
        adapt_response_events(events, response_id="resp_1", limits=limits)
    assert failure.value.args == (message,)
    assert failure.value.__cause__ is None
    assert (events.acquisitions, events.close_count, reader.close_count) == (1, 0, 1)
    assert reader.pulls == (2 if limits.max_events == 1 else 1)


@pytest.mark.parametrize("configuration", [
    {"response_id": ""}, {"origin": ""}, {"turn": "\ud800"}, {"limits": None},
])
def test_batch_configuration_rejection_does_not_acquire_or_close(configuration):
    reader = _BatchReader([])
    events = _BatchEvents(reader)
    with pytest.raises((ValueError, TypeError)):
        adapt_response_events(events, **({"response_id": "resp_1"} | configuration))
    assert (events.acquisitions, events.close_count, reader.close_count, reader.pulls) == (0, 0, 0, 0)


def test_batch_acquisition_failure_does_not_close_iterable_or_reader():
    sentinel = RuntimeError("reader unavailable")
    reader = _BatchReader([])
    events = _BatchEvents(reader, acquisition_error=sentinel)
    with pytest.raises(RuntimeError) as failure:
        adapt_response_events(events, response_id="resp_1")
    assert failure.value is sentinel
    assert (events.acquisitions, events.close_count, reader.close_count, reader.pulls) == (1, 0, 0, 0)


def test_batch_caller_failure_keeps_exact_base_exception_and_closes_without_retry():
    sentinel = KeyboardInterrupt("caller interrupted")
    reader = _BatchReader([delta()], iteration_error=sentinel)
    events = _BatchEvents(reader)
    with pytest.raises(KeyboardInterrupt) as failure:
        adapt_response_events(events, response_id="resp_1")
    assert failure.value is sentinel
    assert failure.value.__cause__ is None
    assert (events.acquisitions, events.close_count, reader.close_count, reader.pulls) == (1, 0, 1, 2)


def test_batch_empty_and_noncloseable_iterators_remain_supported():
    reader = _BatchReader([])
    assert adapt_response_events(_BatchEvents(reader), response_id="resp_1") == ()
    assert (reader.pulls, reader.close_count) == (1, 1)
    assert adapt_response_events(iter([]), response_id="resp_1") == ()
    outputs = adapt_response_events(iter([terminal(text="Use Python 3.14")]), response_id="resp_1")
    assert readable(outputs).text == "Assistant:\nUse Python 3.14"


def test_incremental_feed_leaves_reader_cleanup_to_caller():
    finalized = []

    def source():
        try:
            yield {"type": "response.future"}
            yield {"type": "response.future"}
        finally:
            finalized.append("closed")

    retained = source()
    adapter = ResponsesEventAdapter("resp_1", limits=EventOutputLimits(max_events=1))
    try:
        adapter.feed(next(retained))
        with pytest.raises(ValueError, match="^stream exceeds event budget$"):
            adapter.feed(next(retained))
        assert finalized == []
    finally:
        retained.close()
    assert finalized == ["closed"]


@pytest.mark.parametrize("processing_fails", [False, True])
def test_batch_cleanup_failure_prevents_return_and_preserves_primary_exception(processing_fails):
    primary = RecursionError("caller iteration failure") if processing_fails else None
    cleanup = OSError("reader cleanup failure")
    reader = _BatchReader([terminal()], iteration_error=primary, cleanup_error=cleanup)
    with pytest.raises((RecursionError, OSError)) as failure:
        adapt_response_events(_BatchEvents(reader), response_id="resp_1")
    assert failure.value is (primary if processing_fails else cleanup)
    assert failure.value.__cause__ is (cleanup if processing_fails else None)
    assert (reader.pulls, reader.close_count) == (2, 1)


def _deferred_batch_cleanup(kind, entries):
    async def coroutine(*args):
        entries.append("fake-private-coroutine")

    def generator(*args):
        entries.append("fake-private-generator")
        yield None

    async def async_generator(*args):
        entries.append("fake-private-async-generator")
        yield None

    return {"coroutine": coroutine, "generator": generator, "async-generator": async_generator}[kind]


@pytest.mark.parametrize("kind", ["coroutine", "generator", "async-generator"])
def test_batch_rejects_direct_deferred_close_without_entering_body(kind):
    entries = []

    class Reader(_BatchReader):
        close = _deferred_batch_cleanup(kind, entries)

    reader = Reader([terminal()])
    with pytest.raises(TypeError) as failure:
        adapt_response_events(_BatchEvents(reader), response_id="resp_1")
    assert failure.value.args == ("event iterator cleanup must be synchronous",)
    assert entries == []
    assert (reader.pulls, reader.close_count) == (2, 0)


@pytest.mark.parametrize("kind", ["coroutine", "generator", "async-generator", "awaitable"])
def test_batch_rejects_wrapped_deferred_cleanup_and_disposes_only_fresh_native_results(kind):
    entries, returned = [], []

    class Awaitable:
        def __await__(self):
            pytest.fail("cleanup must not await, schedule or iterate a deferred result")

        def __bool__(self):
            pytest.fail("cleanup must not truth-test a deferred result")

        def __repr__(self):
            return "fake-private-awaitable"

    class Reader(_BatchReader):
        def close(self):
            super().close()
            value = (Awaitable() if kind == "awaitable"
                     else _deferred_batch_cleanup(kind, entries)())
            returned.append(value)
            return value

    reader = Reader([terminal()])
    with pytest.raises(TypeError) as failure:
        adapt_response_events(_BatchEvents(reader), response_id="resp_1")
    assert failure.value.args == ("event iterator cleanup must be synchronous",)
    assert failure.value.__cause__ is None
    assert entries == []
    assert (reader.pulls, reader.close_count) == (2, 1)
    if kind == "coroutine":
        assert inspect.getcoroutinestate(returned[0]) == inspect.CORO_CLOSED
    elif kind == "generator":
        assert inspect.getgeneratorstate(returned[0]) == inspect.GEN_CLOSED


def test_total_budget_and_rejected_feed_leave_admitted_occurrences_intact():
    fixture = {"type": "new"}
    size = len('{"type":"new"}')
    adapter = ResponsesEventAdapter("resp_1", limits=EventOutputLimits(max_total_chars=size * 2))
    first = adapter.feed(fixture)
    with pytest.raises(ValueError, match="total character budget"):
        adapter.feed(delta())
    second = adapter.feed(fixture)
    assert first[0].event.reference.source == "events/0"
    assert second[0].event.reference.source == "events/1"
    with pytest.raises(ValueError, match="total character budget"):
        adapter.feed(fixture)


def test_iterator_failure_propagates_without_fabricated_completion():
    def source():
        yield delta()
        raise RuntimeError("connection closed")

    with pytest.raises(RuntimeError, match="connection closed"):
        adapt_response_events(source(), response_id="resp_1")


def _run_depth_probe(tmp_path, probe, *args):
    # Isolate runtime nesting from pytest's own stack without changing Python's
    # recursion settings. Import this file only to reuse its ordinary fixtures.
    root = Path(__file__).resolve().parents[1]
    script = """
import runpy, sys
sys.path.insert(0, sys.argv[1])
namespace = runpy.run_path(sys.argv[2])
namespace[sys.argv[3]](*sys.argv[4:])
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", script, str(root / "src"), __file__, probe, *args],
        cwd=tmp_path, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout == result.stderr == ""


def _nested_evidence(kind, depth):
    value = "fake-private-event-marker"
    wire = json.dumps(value)
    for _ in range(depth):
        if kind == "array":
            value, wire = [value], "[" + wire + "]"
        else:
            value = {"fake-private-nested-key": value}
            wire = '{"fake-private-nested-key":' + wire + "}"
    return value, wire


def _runtime_fixture(shape):
    # CPython's C JSON stack can exceed the Python recursion limit (3.13 on
    # Windows accepts 2,000 levels). Require exhaustion rather than assuming
    # that max_depth above getrecursionlimit() alone proves the prerequisite.
    depth = sys.getrecursionlimit() * 8
    event = {"type": "response.future", "item_id": "fake-private-item-marker",
             "call_id": "fake-private-call-marker", "output_index": 1}
    if shape == "terminal":
        event.update(terminal(text="fake-private-event-marker"))
        event["response"]["output"].append({
            "id": event["item_id"], "type": "function_call", "call_id": event["call_id"],
        })
    if shape in ("array", "object", "terminal"):
        nested, wire = _nested_evidence("array" if shape == "array" else "object", depth)
        wire = json.dumps(event, separators=(",", ":"))[:-1] + ',"extension":' + wire + "}"
        event["extension"] = nested
        # Independent encoder AND decoder prerequisites on the same finite
        # fixture. A runtime that accepts it must fail this test, never skip it.
        with pytest.raises(RecursionError):
            json.dumps(event)
        with pytest.raises(RecursionError):
            json.loads(wire)
        size = len(wire)
    else:
        if shape == "dict_cycle":
            nested = {}
            nested["fake-private-nested-key"] = nested
        elif shape == "list_cycle":
            nested = []
            nested.append(nested)
        else:
            assert shape == "mixed_cycle"
            nested = {"fake-private-nested-key": []}
            nested["fake-private-nested-key"].append(nested)
        event["extension"] = nested
        with pytest.raises(ValueError, match="Circular reference detected"):
            json.dumps(event)
        with pytest.raises(RecursionError):
            json.dumps(event, check_circular=False)
        # Repeated visits to a cycle's key must not hit the character allowance
        # before the runtime stack, either.
        size = depth * 40
    return event, depth, size


def _remember_containers(event):
    """Record identities and contents iteratively, including cyclic links."""
    pending, seen, records = [event], set(), []
    while pending:
        value = pending.pop()
        if type(value) not in (dict, list) or id(value) in seen:
            continue
        seen.add(id(value))
        keys = tuple(value) if type(value) is dict else tuple(range(len(value)))
        children = tuple(value[key] for key in keys)
        records.append((value, keys, children))
        pending.extend(children)
    return records


def _assert_containers_unchanged(records):
    for value, keys, children in records:
        assert len(value) == len(keys)
        if type(value) is dict:
            assert tuple(value) == keys
        for key, child in zip(keys, children):
            assert value[key] is child


def _assert_structure_rejection(action):
    stdout, stderr, logs = StringIO(), StringIO(), StringIO()
    handler = logging.StreamHandler(logs)
    logger = logging.getLogger()
    logger.addHandler(handler)
    try:
        with redirect_stdout(stdout), redirect_stderr(stderr):
            with pytest.raises(ValueError) as failure:
                action()
    finally:
        logger.removeHandler(handler)
        handler.close()
    error = failure.value
    assert type(error) is ValueError
    assert error.args == ("event exceeds JSON structure budget",)
    assert error.__cause__ is None
    assert error.__suppress_context__
    diagnostics = str(error) + repr(error) + "".join(traceback.format_exception(error))
    diagnostics += stdout.getvalue() + stderr.getvalue() + logs.getvalue()
    for marker in ("fake-private-event-marker", "fake-private-nested-key",
                   "fake-private-item-marker", "fake-private-call-marker", "RecursionError"):
        assert marker not in diagnostics
    assert stdout.getvalue() == stderr.getvalue() == logs.getvalue() == ""


def _check_runtime_admission(shape, state):
    recursion_limit = sys.getrecursionlimit()
    bad, depth, size = _runtime_fixture(shape)
    originals = _remember_containers(bad)
    prefix = {"fresh": [], "prefix": [delta("Earlier preview")],
              "terminal": [terminal(text="Earlier answer")]}[state]
    # Deliberately contradict every rejected correlation: ID, index and call
    # reservations would each make one of these later events fail.
    reuse_a = {"type": "response.future", "item_id": "fake-private-item-marker",
               "call_id": "replacement_call", "output_index": 2, "padding": "x" * (size + 100)}
    reuse_b = {"type": "response.future", "item_id": "replacement_item",
               "call_id": "fake-private-call-marker", "output_index": 1}
    omitted = {"type": "response.future", "item_id": "fake-private-item-marker"}
    final = terminal(text="Earlier answer" if state == "terminal" else "Later answer")
    if state != "terminal":
        final["response"]["output"].extend([
            {"id": "replacement_item", "type": "function_call"},
            {"id": "fake-private-item-marker", "type": "custom_tool_call"},
        ])
    valid = prefix + [reuse_a, reuse_b, omitted, final]
    before = deepcopy(valid)
    sizes = [len(json.dumps(event, separators=(",", ":"))) for event in valid]
    budget = sum(sizes)
    assert max(sizes) > size and budget - sum(sizes[:len(prefix)]) > size
    # Fill each remaining budget exactly, then independently test its first
    # excess. No private counters or correlation tables are the oracle.
    for boundary in ("events", "characters"):
        limits = EventOutputLimits(
            max_events=len(valid) + (boundary == "characters"),
            max_event_chars=max(sizes), max_total_chars=budget,
            max_depth=depth + 20, max_nodes=depth * 4 + 200,
        )
        adapter = ResponsesEventAdapter("resp_1", limits=limits)
        earlier = tuple(o for event in prefix for o in adapter.feed(event))
        prior_raw = tuple(o.event.raw for o in earlier)
        prior_view = readable(earlier)
        outputs = earlier
        _assert_structure_rejection(lambda: adapter.feed(bad))
        assert outputs == earlier
        assert adapter.response_status == ("completed" if state == "terminal" else "in_progress")
        later = adapter.feed(reuse_a) + adapter.feed(reuse_b) + adapter.feed(omitted)
        offset = len(prefix)
        assert [(o.event.reference.source, o.item_id, o.call_id, o.output_index) for o in later] == [
            (f"events/{offset}", "fake-private-item-marker", "replacement_call", 2),
            (f"events/{offset + 1}", "replacement_item", "fake-private-call-marker", 1),
            (f"events/{offset + 2}", "fake-private-item-marker", "replacement_call", 2),
        ]
        finished = adapter.feed(final)
        source = f"events/{offset + 3}"
        assert [o.event.reference.source for o in finished] == ([source] if state == "terminal" else [
            source, source + "/response/output/0", source + "/response/output/0/content/0",
            source + "/response/output/1", source + "/response/output/2",
        ])
        assert finished[0].disposition == ("duplicate" if state == "terminal" else "accepted")
        if state != "terminal":
            assert [(o.item_id, o.call_id, o.output_index) for o in finished[-2:]] == [
                ("replacement_item", "fake-private-call-marker", 1),
                ("fake-private-item-marker", "replacement_call", 2),
            ]
        outputs += later + finished
        assert [json.loads(o.event.raw) for o in outputs if o.event.raw is not None] == before
        assert valid == before
        assert tuple(o.event.raw for o in earlier) == prior_raw
        assert readable(earlier) == prior_view
        assert sum(o.event.complete for o in outputs) == 1
        assert readable(outputs).text == "Assistant:\n" + (
            "Earlier answer" if state == "terminal" else "Later answer")
        assert adapter.response_status == "completed"
        with pytest.raises(ValueError) as failure:
            adapter.feed({"type": "new"})
        assert str(failure.value) == ("stream exceeds event budget" if boundary == "events"
                                      else "stream exceeds total character budget")
        _assert_containers_unchanged(originals)

    pulled = []

    def guarded_source():
        for index, event in enumerate(prefix + [bad]):
            pulled.append(index)
            yield event
        raise AssertionError("must stop before pulling the later terminal")

    _assert_structure_rejection(lambda: adapt_response_events(
        guarded_source(), response_id="resp_1", limits=limits,
    ))
    assert pulled == list(range(len(prefix) + 1))
    _assert_containers_unchanged(originals)
    assert sys.getrecursionlimit() == recursion_limit


@pytest.mark.parametrize("shape", ["array", "object", "terminal", "dict_cycle", "list_cycle", "mixed_cycle"])
@pytest.mark.parametrize("state", ["fresh", "prefix", "terminal"])
def test_runtime_nesting_rejection_is_atomic_and_private_in_public_apis(tmp_path, shape, state):
    _run_depth_probe(tmp_path, "_check_runtime_admission", shape, state)


def _check_runtime_stream(shape, raise_errors):
    recursion_limit = sys.getrecursionlimit()
    bad, depth, size = _runtime_fixture(shape)
    originals = _remember_containers(bad)
    earlier = [{"type": "response.created", "response": {
        "id": "resp_1", "status": "in_progress",
    }}, delta("Earlier \U0001f680 e\u0301 preview")]
    before = deepcopy(earlier)
    later = terminal(text="Never pulled")

    class DictionaryStream:
        def __init__(self):
            self.events = iter(earlier + [bad, later])
            self.read_count = self.close_count = 0

        def __iter__(self):
            return self

        def __next__(self):
            assert self.read_count < 3, "must not pull the terminal after rejection"
            self.read_count += 1
            return next(self.events)

        def close(self):
            self.close_count += 1

    class DictionaryClient:
        def __init__(self):
            self.stream_object = DictionaryStream()
            self.payloads = []

        def stream(self, payload):
            self.payloads.append(payload)
            return self.stream_object

    client = DictionaryClient()
    payload = {"model": "fixture-model", "input": "Explain labels"}
    turn = StreamingTurn(client, payload, response_id="resp_1", origin="dictionary-stream", turn="turn-7",
                         limits=StreamingTurnLimits(
                             max_depth=depth + 20, max_nodes=depth * 4 + 200,
                             max_event_chars=size + 2000, max_raw_evidence_chars=size + 4000,
                         ))
    if raise_errors == "true":
        _assert_structure_rejection(lambda: turn.run(raise_errors=True))
        result = turn.result
    else:
        result = turn.run()
    assert result.status == result.telemetry["status"] == "failed"
    assert result.error == "malformed_event"
    assert result.terminal_status is result.cleanup_error is None
    assert result.raw_evidence == tuple(before)
    assert len(result.output_events) == 2
    created, preview = result.output_events
    assert [o.event.reference for o in result.output_events] == [
        SourceRef("dictionary-stream", "events/0", "turn-7", None),
        SourceRef("dictionary-stream", "events/1", "turn-7", 3),
    ]
    assert [json.loads(o.event.raw) for o in result.output_events] == before
    assert [o.input_index for o in result.output_events] == [0, 1]
    assert [o.event_type for o in result.output_events] == [e["type"] for e in before]
    assert (created.event.kind, created.event.text, created.item_id) == ("metadata", None, None)
    assert (preview.event.kind, preview.event.text, preview.item_id,
            preview.call_id, preview.output_index, preview.content_index) == (
        "assistant", "Earlier \U0001f680 e\u0301 preview", "msg_1", None, 0, 0,
    )
    assert all(o.response_id == "resp_1" and o.status == o.response_status == "in_progress"
               and o.disposition == "accepted" and not o.event.complete for o in result.output_events)
    assert readable(result.output_events).text == ""
    assert result.telemetry["event_count"] == 2
    diagnostics = json.dumps({"error": result.error, "cleanup_error": result.cleanup_error,
                              "telemetry": result.telemetry})
    assert "fake-private" not in diagnostics
    assert earlier == before
    _assert_containers_unchanged(originals)
    assert turn.run() is turn.close() is result
    assert client.payloads == [payload]
    assert client.stream_object.read_count == 3
    assert client.stream_object.close_count == 1
    assert sys.getrecursionlimit() == recursion_limit


@pytest.mark.parametrize("shape", ["array", "object", "terminal"])
@pytest.mark.parametrize("raise_errors", ["false", "true"])
def test_runtime_nesting_fails_streaming_turn_and_closes_owned_stream(tmp_path, shape, raise_errors):
    _run_depth_probe(tmp_path, "_check_runtime_stream", shape, raise_errors)


def test_batch_preserves_caller_iterator_recursion_error_identity():
    sentinel = RecursionError("caller-owned recursion sentinel")
    pulled = []

    def source():
        pulled.append(0)
        yield delta()
        pulled.append(1)
        raise sentinel

    with pytest.raises(RecursionError) as failure:
        adapt_response_events(source(), response_id="resp_1")
    assert failure.value is sentinel
    assert pulled == [0, 1]


@pytest.mark.parametrize("kind", ["array", "object"])
@pytest.mark.parametrize("depth", [12, 64])
def test_representable_nesting_preserves_complete_source_linked_evidence(kind, depth):
    nested, wire = _nested_evidence(kind, depth)
    fixture = terminal(text="Moderate \U0001f680 e\u0301 answer")
    fixture["extension"] = nested
    originals = _remember_containers(fixture)
    outputs = adapt_response_events([fixture], response_id="resp_1", origin="fixture", turn="turn-2",
                                    limits=EventOutputLimits(max_depth=depth + 10))
    decoded = json.loads(outputs[0].event.raw)
    assert decoded["extension"] == json.loads(wire)
    assert decoded["response"] == terminal(text="Moderate \U0001f680 e\u0301 answer")["response"]
    assert [o.event.reference for o in outputs] == [
        SourceRef("fixture", "events/0", "turn-2", 8),
        SourceRef("fixture", "events/0/response/output/0", "turn-2", 8),
        SourceRef("fixture", "events/0/response/output/0/content/0", "turn-2", 8),
    ]
    assert outputs[-1].event.text == "Moderate \U0001f680 e\u0301 answer"
    assert outputs[-1].event.complete
    assert readable(outputs).text == "Assistant:\nModerate \U0001f680 e\u0301 answer"
    assert all(o.event.raw is None for o in outputs[1:])
    _assert_containers_unchanged(originals)


@pytest.mark.parametrize("completed", [False, True])
def test_shared_small_subtrees_are_legal_and_detached_with_default_and_enlarged_limits(completed):
    shared = {"value": [1, None, True, "\U0001f680"]}
    fixture = terminal(text="Shared evidence") if completed else {"type": "response.future"}
    fixture["extension"] = [shared, shared]
    expected = terminal(text="Shared evidence") if completed else {"type": "response.future"}
    expected["extension"] = [
        {"value": [1, None, True, "\U0001f680"]}, {"value": [1, None, True, "\U0001f680"]},
    ]
    for limits in (EventOutputLimits(), EventOutputLimits(max_depth=sys.getrecursionlimit() * 2)):
        outputs = ResponsesEventAdapter("resp_1", limits=limits).feed(fixture)
        assert json.loads(outputs[0].event.raw) == expected
        assert [o.event.reference.source for o in outputs] == (["events/0"] if not completed else [
            "events/0", "events/0/response/output/0", "events/0/response/output/0/content/0",
        ])
        assert outputs[0].event.kind == "metadata" and not outputs[0].event.complete
        assert sum(o.event.complete for o in outputs) == int(completed)
        assert readable(outputs).text == ("Assistant:\nShared evidence" if completed else "")
    assert fixture["extension"][0] is fixture["extension"][1] is shared
    assert fixture == expected


@pytest.mark.parametrize("field,exact", [("max_depth", 3), ("max_nodes", 7)])
def test_configured_structure_exact_limit_and_first_excess(field, exact):
    fixture = {"type": "new", "data": [[1]]}
    output, = ResponsesEventAdapter("resp_1", limits=EventOutputLimits(**{field: exact})).feed(fixture)
    assert json.loads(output.event.raw) == fixture
    with pytest.raises(ValueError) as failure:
        ResponsesEventAdapter("resp_1", limits=EventOutputLimits(**{field: exact - 1})).feed(fixture)
    assert failure.value.args == ("event exceeds JSON structure budget",)


@pytest.mark.parametrize("field", ["max_depth", "max_nodes", "max_events", "max_event_chars", "max_total_chars"])
@pytest.mark.parametrize("invalid", [0, -1, True, 1.5, None])
def test_limits_keep_positive_integer_admission(field, invalid):
    with pytest.raises(ValueError, match=f"{field} must be a positive integer"):
        EventOutputLimits(**{field: invalid})


def test_installed_adapter_and_formatter_work_outside_checkout(tmp_path):
    root = Path(__file__).resolve().parents[1]
    wheels = tmp_path / "wheels"
    target = tmp_path / "installed"

    def run(*args):
        result = subprocess.run([str(arg) for arg in args], cwd=tmp_path,
                                capture_output=True, text=True, timeout=120)
        assert result.returncode == 0, result.stdout + result.stderr
        return result.stdout

    run(sys.executable, "-m", "pip", "wheel", "--no-index", "--no-deps",
        "--no-build-isolation", "--wheel-dir", wheels, root)
    wheel, = wheels.glob("*.whl")
    run(sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "--target", target, wheel)
    probe = """
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import plaino.event_output as adapter
from plaino.cancellation import CancellationToken
from plaino.formatting import format_events
assert Path(adapter.__file__).resolve().is_relative_to(Path(sys.argv[1]))
fixture = json.loads(sys.argv[2])
output = adapter.adapt_response_events([fixture], response_id='resp_1', cancellation=CancellationToken())
assert format_events([o.event for o in output]).text == 'Assistant:\\nInstalled output'
assert output[-1].event.reference.source == 'events/0/response/output/0/content/0'
print('installed adapter and formatter passed')
"""
    assert run(sys.executable, "-I", "-c", probe, target,
               json.dumps(terminal(text="Installed output"))) == "installed adapter and formatter passed\n"


def _run_installed_world_stream():
    import json
    from pathlib import Path
    import sys

    target, base, case = sys.argv[1:]
    sys.path.insert(0, target)
    import plaino.event_output
    from plaino.file_tools import ScopedFiles
    from plaino.grant_store import GrantStore
    from plaino.responses import ResponsesClient
    from plaino.session import ToolObservations
    from plaino.store import TurnStore
    from plaino.streaming_store import DurableStreamingTurnError, DurableStreamingTurnRunner
    from plaino.tool_permissions import grant_permission
    from plaino.world_tools import GrantSelection, WorldTool, WorldTools

    assert Path(plaino.event_output.__file__).resolve().is_relative_to(Path(target).resolve())
    workspace = Path.cwd() / case
    workspace.mkdir()
    (workspace / "note.txt").write_bytes("prefix caf\u00e9 suffix".encode())
    files = ScopedFiles(workspace)
    revision = files.inspect_file("note.txt")["source"]["revision"]
    selection = dict(path="note.txt", revision=revision, start=7, end=11, max_bytes=5)
    entered = []

    def read(**values):
        entered.append(values)
        return files.read_file(**values)

    properties = {key: {"type": "integer" if isinstance(value, int) else "string"}
                  for key, value in selection.items()}
    schema = {"type": "object", "properties": properties, "required": list(selection),
              "additionalProperties": False}
    tool = WorldTool("read_file", "Read a pinned range", schema, "read", str(workspace),
                     lambda **values: None, read)
    journal = workspace / "turns.sqlite"
    grant_path = workspace / "grants.sqlite"

    def compose(store, grants):
        observations = ToolObservations()
        tools = WorldTools(session_id="chat", store=store, grants=grants, tools=[tool],
                           select_grant=lambda call: GrantSelection("selected", 1),
                           observations=observations, clock=lambda: 110)
        runner = DurableStreamingTurnRunner(ResponsesClient(base, timeout=5), store,
                                           tools=tools, tool_observations=observations)
        return tools, runner

    with TurnStore(journal) as store:
        store.create_session("chat")
        grants = GrantStore(grant_path)
        tools, runner = compose(store, grants)
        permission = grant_permission(tools.proposal("read_file", selection), source="user",
                                      user_event_id="approval", grant_id="selected", now=100,
                                      expires_at=200, one_use=True)
        original = grants.create(permission)
        with tools.bind_stream(runner):
            try:
                runner.run("chat", "Select the pinned word", model="fixture")
            except DurableStreamingTurnError as error:
                assert case != "ok" and error.code == "stream_unknown"
                assert error.stream_result.error == "malformed_event" and not error.evidence_write_failed
            else:
                assert case == "ok", (case, entered)

    with TurnStore(journal) as reopened:
        grants = GrantStore(grant_path)
        tools, runner = compose(reopened, grants)
        turn, = runner.recover("chat")
        events = reopened.events("chat")
        publications = [event for event in events if event["type"] == "published"]
        receipts = grants.list_receipts("chat", max_receipts=2, max_bytes=65536)

        def effects(kind):
            return [effect for effect in turn["effects"] if effect["tool_call"]["type"] == kind]

        if case != "ok":
            assert turn["status"] == "needs_reconciliation" and turn["response"] is None
            assert not publications and reopened.messages("chat") == []
            assert not effects("function_call") and not effects("world_admission")
            assert not receipts and grants.get("selected") == original and not entered
            model, = effects("model_request")
            assert model["status"] == "unknown"
            diagnostic, = effects("stream_evidence")
            observation = diagnostic["tool_call"]["arguments"]["observation"]
            assert observation["status"] == "failed" and observation["error"] == "malformed_event"
            assert observation["terminal_status"] is None
            assert [json.loads(output["event"]["raw"]) for output in observation["output_events"]] == (
                observation["raw_evidence"]
            )
            with tools.bind_stream(runner):
                try:
                    runner.run("chat", "Try again", model="fixture")
                except DurableStreamingTurnError as error:
                    assert error.code == "needs_reconciliation"
                else:
                    raise AssertionError("unreconciled stream was replayed")
            assert reopened.events("chat") == events
        else:
            assert entered == [selection] and turn["status"] == "published" and len(publications) == 1
            record, = reopened.messages("chat")
            assert record["role"] == "assistant"
            assert json.loads(record["content"])["messages"] == [
                {"role": "user", "content": "Select the pinned word"},
                {"role": "assistant", "content": "Selected caf\u00e9."},
            ]
            attempt, = effects("function_call")
            admission, = effects("world_admission")
            assert admission["result"]["evidence"]["arguments"] == selection
            receipt, = receipts
            assert (receipt.attempt_id, receipt.call_id) == (attempt["effect_id"], "call")
            assert (receipt.grant.grant_id, receipt.grant.consumed_at, receipt.revision) == ("selected", 110, 2)
            model, followup = effects("model_request")
            assert followup["status"] == "observed"
            observation = model["result"]
        print(json.dumps({"entered": entered, "publications": len(publications),
                          "evidence": observation["raw_evidence"]}))


def _run_installed_missing_call_stream():
    import json
    from pathlib import Path
    import sys

    target, base, case = sys.argv[1:]
    sys.path.insert(0, target)
    import plaino.event_output
    from plaino.file_tools import ScopedFiles
    from plaino.grant_store import GrantStore
    from plaino.responses import ResponsesClient
    from plaino.session import ToolObservations
    from plaino.store import TurnStore
    from plaino.streaming_store import DurableStreamingTurnError, DurableStreamingTurnRunner
    from plaino.tool_permissions import grant_permission
    from plaino.world_tools import GrantSelection, WorldTool, WorldTools

    assert Path(plaino.event_output.__file__).resolve().is_relative_to(Path(target).resolve())
    root = Path.cwd() / case
    root.mkdir()
    (root / "note.txt").write_bytes("prefix caf\u00e9 suffix".encode())
    files = ScopedFiles(root)
    revision = files.inspect_file("note.txt")["source"]["revision"]
    selections = [dict(path="note.txt", revision=revision, start=7, end=11, max_bytes=5),
                  dict(path="note.txt", revision=revision, start=0, end=6, max_bytes=6)]
    entered = []

    def read(**values):
        entered.append(values)
        return files.read_file(**values)

    properties = {
        key: {"type": "integer" if isinstance(value, int) else "string"}
        for key, value in selections[0].items()}
    schema = {"type": "object", "properties": properties, "required": list(properties),
              "additionalProperties": False}
    tool = WorldTool("read_file", "Read a pinned range", schema, "read", str(root),
                     lambda **values: None, read)
    journal = root / "turns.sqlite"
    grant_path = root / "grants.sqlite"

    def compose(store, grants):
        observations = ToolObservations()
        grants_by_call = {f"call-{index}": GrantSelection(f"g{index}", 1)
                          for index in range(len(selections))}
        tools = WorldTools(session_id="chat", store=store, grants=grants, tools=[tool],
                           select_grant=lambda call: grants_by_call.get(call["call_id"]),
                           observations=observations, clock=lambda: 110)
        return tools, DurableStreamingTurnRunner(
            ResponsesClient(base, timeout=5), store, tools=tools, tool_observations=observations)

    missing = case == "missing-call"
    originals = {}
    with TurnStore(journal) as store:
        store.create_session("chat")
        grants = GrantStore(grant_path)
        tools, runner = compose(store, grants)
        for index, selection in enumerate(selections):
            grant_id = f"g{index}"
            permission = grant_permission(tools.proposal("read_file", selection), source="user",
                                          user_event_id=f"approval-{index}", grant_id=grant_id,
                                          now=100, expires_at=200, one_use=True)
            originals[grant_id] = grants.create(permission)
        with tools.bind_stream(runner):
            try:
                result = runner.run("chat", "Select both ranges", model="fixture")
            except DurableStreamingTurnError as error:
                assert missing and error.code == "stream_unknown"
                assert error.stream_result.error == "malformed_event" and not error.evidence_write_failed
            else:
                assert not missing, entered

    with TurnStore(journal) as reopened:
        grants = GrantStore(grant_path, read_only=True)
        tools, runner = compose(reopened, grants)
        turn, = runner.recover("chat")
        events = reopened.events("chat")
        effects = turn["effects"]
        receipts = grants.list_receipts("chat", max_receipts=2, max_bytes=65536)
        if missing:
            assert turn["status"] == "needs_reconciliation" and turn["response"] is None
            assert not entered and not receipts and reopened.messages("chat") == []
            assert all(grants.get(grant_id) == original for grant_id, original in originals.items())
            model, = [effect for effect in effects if effect["tool_call"]["type"] == "model_request"]
            assert model["status"] == "unknown"
            assert not {"function_call", "world_admission"} & {effect["tool_call"]["type"] for effect in effects}
            evidence, = [effect for effect in effects if effect["tool_call"]["type"] == "stream_evidence"]
            observation = evidence["tool_call"]["arguments"]["observation"]
            assert observation["error"] == "malformed_event" and observation["terminal_status"] is None
            with tools.bind_stream(runner):
                try:
                    runner.run("chat", "Try again", model="fixture")
                except DurableStreamingTurnError as error:
                    assert error.code == "needs_reconciliation"
                else:
                    raise AssertionError("unreconciled stream was replayed")
            assert reopened.events("chat") == events
            report = {"evidence": observation["raw_evidence"]}
        else:
            assert turn["status"] == "published" and entered == selections
            record, = reopened.messages("chat")
            messages = json.loads(record["content"])["messages"]
            assert messages == result.publication["messages"] == [
                {"role": "user", "content": "Select both ranges"},
                {"role": "assistant", "content": "Selected both ranges."},
            ]
            attempts = {effect["tool_call"]["call_id"]: effect["effect_id"] for effect in effects
                        if effect["tool_call"]["type"] == "function_call"}
            assert len(attempts) == len(receipts) == 2
            for receipt in receipts:
                assert receipt.attempt_id == attempts[receipt.call_id]
                assert (receipt.revision, receipt.grant.consumed_at) == (2, 110)
            report = {"answer": messages[-1]["content"]}
    print(json.dumps({**report, "entered": entered}))


def _run_installed_mixed_stream():
    import json
    from pathlib import Path
    import sys

    target, base, case = sys.argv[1:]
    sys.path.insert(0, target)
    import plaino.event_output
    from plaino.file_tools import ScopedFiles
    from plaino.grant_store import GrantStore
    from plaino.responses import ResponsesClient
    from plaino.session import ToolObservations
    from plaino.store import TurnStore
    from plaino.streaming_store import DurableStreamingTurnError, DurableStreamingTurnRunner
    from plaino.tool_permissions import grant_permission
    from plaino.world_tools import GrantSelection, WorldTool, WorldTools

    root = Path.cwd()
    assert Path(plaino.event_output.__file__).resolve().is_relative_to(Path(target).resolve())
    files = ScopedFiles(root)
    revision = files.inspect_file("note.txt")["source"]["revision"]
    selection = dict(path="note.txt", revision=revision, start=7, end=11, max_bytes=5)
    entered = []

    def read(**values):
        entered.append(values)
        return files.read_file(**values)

    schema = {"type": "object", "properties": {
        key: {"type": "integer" if isinstance(value, int) else "string"}
        for key, value in selection.items()}, "required": list(selection), "additionalProperties": False}
    tool = WorldTool("read_file", "Read a pinned range", schema, "read", str(root),
                     lambda **values: None, read)
    journal, grant_path = root / f"{case}.sqlite", root / f"{case}-grants.sqlite"

    def compose(store, grants):
        observations = ToolObservations()
        tools = WorldTools(session_id="chat", store=store, grants=grants, tools=[tool],
                           select_grant=lambda call: GrantSelection("selected", 1),
                           observations=observations, clock=lambda: 110)
        runner = DurableStreamingTurnRunner(ResponsesClient(base, timeout=5), store,
                                           tools=tools, tool_observations=observations)
        return tools, runner

    with TurnStore(journal) as store:
        store.create_session("chat")
        grants = GrantStore(grant_path)
        tools, runner = compose(store, grants)
        permission = grant_permission(tools.proposal("read_file", selection), source="user",
                                      user_event_id="approval", grant_id="selected", now=100,
                                      expires_at=200, one_use=True)
        original = grants.create(permission)
        with tools.bind_stream(runner):
            try:
                runner.run("chat", "Read the pinned word", model="fixture")
            except DurableStreamingTurnError as error:
                assert case != "read"
                assert error.code == ("stream_unknown" if case == "mixed" else "unsupported_tool")
                assert not error.evidence_write_failed
                assert error.stream_result.error == ("malformed_event" if case == "mixed" else None)
            else:
                assert case == "read", entered

    with TurnStore(journal) as reopened:
        grants = GrantStore(grant_path, read_only=True)
        tools, runner = compose(reopened, grants)
        turn, = runner.recover("chat")
        events = reopened.events("chat")
        effects = turn["effects"]
        receipts = grants.list_receipts("chat", max_receipts=2, max_bytes=65536)
        models = [effect for effect in effects if effect["tool_call"]["type"] == "model_request"]
        if case != "read":
            assert turn["status"] == "needs_reconciliation" and turn["response"] is None
            assert entered == [] and receipts == () and reopened.messages("chat") == []
            assert grants.get("selected") == original
            assert not {"function_call", "world_admission"} & {
                effect["tool_call"]["type"] for effect in effects}
            publication, = [effect for effect in effects
                            if effect["tool_call"]["type"] == "stream_publication"]
            assert publication["status"] == "unknown" and publication["result"] is None
            model, = models
            if case == "mixed":
                assert model["status"] == "unknown" and model["result"] is None
                diagnostic, = [effect for effect in effects
                               if effect["tool_call"]["type"] == "stream_evidence"]
                observation = diagnostic["tool_call"]["arguments"]["observation"]
                assert observation["error"] == "malformed_event" and observation["terminal_status"] is None
            else:
                assert model["status"] == "observed"
                observation = model["result"]
                assert observation["status"] == observation["terminal_status"] == "completed"
            with tools.bind_stream(runner):
                try:
                    runner.run("chat", "Try again", model="fixture")
                except DurableStreamingTurnError as error:
                    assert error.code == "needs_reconciliation"
                else:
                    raise AssertionError("unreconciled turn was replayed")
            assert reopened.events("chat") == events
            answer = None
        else:
            assert turn["status"] == "published" and entered == [selection]
            assert len(models) == 2 and all(model["status"] == "observed" for model in models)
            observation = models[0]["result"]
            attempt, = [effect for effect in effects if effect["tool_call"]["type"] == "function_call"]
            receipt, = receipts
            assert (receipt.attempt_id, receipt.call_id) == (attempt["effect_id"], "read-call")
            assert (receipt.grant.grant_id, receipt.grant.consumed_at, receipt.revision) == ("selected", 110, 2)
            record, = reopened.messages("chat")
            messages = json.loads(record["content"])["messages"]
            assert messages == [{"role": "user", "content": "Read the pinned word"},
                                {"role": "assistant", "content": "Read caf\u00e9."}]
            answer = messages[-1]["content"]
        print(json.dumps({"status": turn["status"], "entered": entered, "answer": answer,
                          "evidence": observation["raw_evidence"],
                          "outputs": observation["output_events"]}))


def test_installed_mixed_stream_preserves_custom_membership(tmp_path):
    from test_streaming_store import events, provider, tool_stream, wire

    root = Path(__file__).resolve().parents[1]
    assert not tmp_path.resolve().is_relative_to(root)
    wheels, target = tmp_path / "wheels", tmp_path / "installed"

    def run(*args):
        result = subprocess.run([sys.executable, "-I", "-B", "-W", "error", *args], cwd=tmp_path,
                                capture_output=True, text=True, encoding="utf-8", timeout=120)
        assert result.returncode == 0, result.stdout + result.stderr
        return result.stdout

    run("-m", "pip", "wheel", "--no-cache-dir", "--no-index", "--no-deps", "--no-build-isolation",
        "--wheel-dir", wheels, root)
    wheel, = wheels.glob("*.whl")
    run("-m", "pip", "install", "--no-cache-dir", "--no-index", "--no-deps", "--target", target, wheel)
    probe = inspect.getsource(_run_installed_mixed_stream) + "\n_run_installed_mixed_stream()"
    source = b"prefix caf\xc3\xa9 suffix"
    (tmp_path / "note.txt").write_bytes(source)
    revision = "sha256:" + hashlib.sha256(source).hexdigest()
    selection = dict(path="note.txt", revision=revision, start=7, end=11, max_bytes=5)
    read = {"type": "function_call", "status": "completed", "id": "read-item", "call_id": "read-call",
            "name": "read_file", "arguments": json.dumps(selection, separators=(",", ":"))}
    custom = {"type": "custom_tool_call", "status": "completed", "id": "edit-item", "call_id": "edit-call",
              "name": "edit_file", "input": "replace caf\u00e9 with tea"}
    for case in ("mixed", "complete", "read"):
        calls = [read] if case == "read" else [read, custom]
        prefix = [tool_stream(read, identity="parent")[0]]
        prefix.extend({"type": "response.output_item.done", "output_index": index, "item": call}
                      for index, call in enumerate(calls))
        final = tool_stream(*(calls if case == "complete" else [read]), identity="parent")[1]
        rounds = iter([wire([*prefix, final]), wire(events("answer", "Read caf\u00e9."))])
        paths = []

        def respond(handler, request):
            paths.append(handler.path)
            body = next(rounds)
            handler.send_response(200)
            handler.send_header("Content-Type", "text/event-stream")
            handler.send_header("Content-Length", str(len(body)))
            handler.end_headers()
            handler.wfile.write(body)

        with provider(respond=respond) as (base, requests):
            report = json.loads(run("-c", probe, target, f"{base}/{case}/v1", case))
        assert paths == [f"/{case}/v1/responses"] * (2 if case == "read" else 1)
        assert len(requests) == len(paths) and all(request["stream"] is True for request in requests)
        assert requests[0]["input"] == [{"role": "user", "content": "Read the pinned word"}]
        assert [tool["name"] for tool in requests[0]["tools"]] == ["read_file"]
        assert report["evidence"] == (prefix if case == "mixed" else [*prefix, final])
        if case == "mixed":
            assert [json.loads(output["event"]["raw"]) for output in report["outputs"]] == prefix
            assert [output["event"]["reference"]["source"] for output in report["outputs"]] == [
                "events/0", "events/1", "events/2"]
            assert not any(output["event"]["complete"] for output in report["outputs"])
        with closing(sqlite3.connect(tmp_path / f"{case}.sqlite")) as db:
            unknown, = db.execute("SELECT count(*) FROM effects WHERE result_json IS NULL").fetchone()
            publications, = db.execute("SELECT count(*) FROM events WHERE kind='published'").fetchone()
            attempts = [json.loads(row[0]) for row in db.execute("SELECT tool_call_json FROM effects")]
            messages = [json.loads(row[0]) for row in db.execute("SELECT content FROM messages")]
        with closing(sqlite3.connect(tmp_path / f"{case}-grants.sqlite")) as db:
            receipts = db.execute("SELECT call_id, grant_id, revision FROM plaino_grant_receipts").fetchall()
        assert sum(call["type"] == "function_call" for call in attempts) == (1 if case == "read" else 0)
        assert unknown == {"mixed": 2, "complete": 1, "read": 0}[case]
        assert publications == len(messages) == (1 if case == "read" else 0)
        assert (tmp_path / "note.txt").read_bytes() == source
        if case == "read":
            assert receipts == [("read-call", "selected", 2)] and report["entered"] == [selection]
            assert requests[1]["previous_response_id"] == "parent"
            result, = requests[1]["input"]
            assert result["type"] == "function_call_output" and result["call_id"] == "read-call"
            assert json.loads(result["output"]) == {
                "kind": "evidence", "source": {"path": "note.txt", "revision": revision,
                    "encoding": "utf-8", "bytes": 19, "characters": 18},
                "start": 7, "end": 11, "text": "caf\u00e9", "selected_bytes": 5}
            assert messages[0]["messages"][-1] == {"role": "assistant", "content": "Read caf\u00e9."}
        else:
            assert not receipts and report["entered"] == [] and report["answer"] is None
        print(f"{case}: {report['status']} reads={len(report['entered'])} POSTs={len(paths)} "
              f"unknown={unknown} receipts={len(receipts)} publications={publications}")
        if case == "read":
            print(report["answer"])


def test_installed_world_stream_rejects_changed_operation_before_grant(tmp_path):
    from test_streaming_store import events, provider, tool_stream, wire

    root = Path(__file__).resolve().parents[1]
    assert not tmp_path.resolve().is_relative_to(root)
    wheels, target = tmp_path / "wheels", tmp_path / "installed"

    def run(*args):
        result = subprocess.run([sys.executable, *args], cwd=tmp_path, capture_output=True,
                                text=True, encoding="utf-8", timeout=120)
        assert result.returncode == 0, result.stdout + result.stderr
        return result.stdout

    run("-m", "pip", "wheel", "--no-cache-dir", "--no-index", "--no-deps", "--no-build-isolation",
        "--wheel-dir", wheels, root)
    wheel, = wheels.glob("*.whl")
    run("-m", "pip", "install", "--no-cache-dir", "--no-index", "--no-deps", "--target", target, wheel)
    probe = inspect.getsource(_run_installed_world_stream) + "\n_run_installed_world_stream()"
    revision = "sha256:" + hashlib.sha256(b"prefix caf\xc3\xa9 suffix").hexdigest()
    selection = dict(path="note.txt", revision=revision, start=7, end=11, max_bytes=5)
    item = {"type": "function_call", "id": "item", "call_id": "call", "name": "read_file",
            "status": "completed", "arguments": json.dumps(selection, separators=(",", ":"))}
    created, final = tool_stream(item, identity="first")
    done = {"type": "response.output_item.done", "output_index": 0, "item": item}
    prefixes = {
        "name": [created, {**done, "item": {**item, "name": "inspect_file"}}],
        "args": [created, {**done, "item": {**item, "arguments": json.dumps(
            {**selection, "start": 8}, separators=(",", ":"))}}],
        "ok": [created, {"type": "response.output_item.added", "output_index": 0,
                         "item": {**item, "status": "in_progress", "arguments": ""}},
               {"type": "response.function_call_arguments.delta", "item_id": "item",
                "output_index": 0, "delta": '{"path":"other.txt"}'},
               {"type": "response.function_call_arguments.done", "item_id": "item",
                "output_index": 0, "name": "read_file", "arguments": item["arguments"]}, done],
    }
    reports = {}
    for case, prefix in prefixes.items():
        paths = []
        rounds = iter([wire([*prefix, final]), wire(events("last", "Selected caf\u00e9."))])

        def respond(handler, request):
            paths.append(handler.path)
            body = next(rounds)
            handler.send_response(200)
            handler.send_header("Content-Type", "text/event-stream")
            handler.send_header("Content-Length", str(len(body)))
            handler.end_headers()
            handler.wfile.write(body)

        with provider(respond=respond) as (base, requests):
            report = json.loads(run("-I", "-B", "-W", "error", "-c", probe,
                                    target, f"{base}/{case}/v1", case))
        reports[case] = report
        expected_count = 2 if case == "ok" else 1
        assert paths == [f"/{case}/v1/responses"] * expected_count
        assert len(requests) == expected_count and all(request["stream"] is True for request in requests)
        assert requests[0]["input"] == [{"role": "user", "content": "Select the pinned word"}]
        if case != "ok":
            assert report == {"entered": [], "publications": 0, "evidence": prefix}
            continue
        assert report == {"entered": [selection], "publications": 1, "evidence": [*prefix, final]}
        assert requests[1]["previous_response_id"] == "first"
        result, = requests[1]["input"]
        assert result["type"] == "function_call_output" and result["call_id"] == "call"
        assert json.loads(result["output"]) == {
            "kind": "evidence", "source": {"path": "note.txt", "revision": revision,
                                          "encoding": "utf-8", "bytes": 19, "characters": 18},
            "start": 7, "end": 11, "text": "caf\u00e9", "selected_bytes": 5,
        }
    journal = root / ".state" / "atdd-name-conflict.sqlite"
    journal.parent.mkdir(exist_ok=True)
    shutil.copyfile(tmp_path / "name" / "turns.sqlite", journal)
    conflicting_reads = sum(len(reports[case]["entered"]) for case in ("name", "args"))
    print(f"conflicting_reads={conflicting_reads} matched_reads={len(reports['ok']['entered'])} "
          f"matched_publications={reports['ok']['publications']}")


def test_installed_world_stream_fences_omitted_finalized_call(tmp_path):
    from test_streaming_store import events, provider, tool_stream, wire

    root = Path(__file__).resolve().parents[1]
    assert not tmp_path.resolve().is_relative_to(root)
    wheels, target = tmp_path / "wheels", tmp_path / "installed"

    def run(*args):
        result = subprocess.run([sys.executable, *args], cwd=tmp_path, capture_output=True,
                                text=True, encoding="utf-8", timeout=120)
        assert result.returncode == 0, result.stdout + result.stderr
        return result.stdout

    run("-m", "pip", "wheel", "--no-cache-dir", "--no-index", "--no-deps", "--no-build-isolation",
        "--wheel-dir", wheels, root)
    wheel, = wheels.glob("*.whl")
    run("-m", "pip", "install", "--no-cache-dir", "--no-index", "--no-deps", "--target", target, wheel)
    probe = inspect.getsource(_run_installed_missing_call_stream) + "\n_run_installed_missing_call_stream()"
    revision = "sha256:" + hashlib.sha256(b"prefix caf\xc3\xa9 suffix").hexdigest()
    selections = [dict(path="note.txt", revision=revision, start=7, end=11, max_bytes=5),
                  dict(path="note.txt", revision=revision, start=0, end=6, max_bytes=6)]
    calls = [{"type": "function_call", "id": f"item-{index}", "call_id": f"call-{index}",
              "name": "read_file", "status": "completed",
              "arguments": json.dumps(selection, separators=(",", ":"))}
             for index, selection in enumerate(selections)]
    for case, terminal_calls in (("missing-call", calls[:1]), ("complete-batch", calls)):
        missing = case == "missing-call"
        paths = []
        prefix = [tool_stream(calls[0], identity="first")[0]]
        prefix.extend({"type": "response.output_item.done", "output_index": index, "item": call}
                      for index, call in enumerate(calls))
        final = tool_stream(*terminal_calls, identity="first")[1]
        rounds = iter([wire([*prefix, final]), wire(events("last", "Selected both ranges."))])

        def respond(handler, request):
            paths.append(handler.path)
            body = next(rounds)
            handler.send_response(200)
            handler.send_header("Content-Type", "text/event-stream")
            handler.send_header("Content-Length", str(len(body)))
            handler.end_headers()
            handler.wfile.write(body)

        with provider(respond=respond) as (base, requests):
            report = json.loads(run("-I", "-B", "-W", "error", "-c", probe,
                                    target, f"{base}/{case}/v1", case))
        expected_requests = 1 if missing else 2
        assert paths == [f"/{case}/v1/responses"] * expected_requests
        assert len(requests) == expected_requests and all(request["stream"] is True for request in requests)
        assert requests[0]["input"] == [{"role": "user", "content": "Select both ranges"}]
        with closing(sqlite3.connect(((tmp_path / case / "turns.sqlite").as_uri()) + "?mode=ro",
                                     uri=True)) as db:
            publications, = db.execute("SELECT count(*) FROM events WHERE kind='published'").fetchone()
            messages, = db.execute("SELECT count(*) FROM messages").fetchone()
        with closing(sqlite3.connect(((tmp_path / case / "grants.sqlite").as_uri()) + "?mode=ro",
                                     uri=True)) as db:
            receipts = db.execute("SELECT call_id, grant_id, revision FROM plaino_grant_receipts "
                                  "ORDER BY call_id").fetchall()
        if missing:
            assert report == {"entered": [], "evidence": prefix}
            assert not receipts and publications == messages == 0
        else:
            assert report == {"entered": selections, "answer": "Selected both ranges."}
            assert publications == messages == 1
            assert receipts == [("call-0", "g0", 2), ("call-1", "g1", 2)]
            assert requests[1]["previous_response_id"] == "first"
            outputs = requests[1]["input"]
            assert [(item["type"], item["call_id"]) for item in outputs] == [
                ("function_call_output", "call-0"), ("function_call_output", "call-1")]
            assert [json.loads(item["output"])["text"] for item in outputs] == ["caf\u00e9", "prefix"]
        print(f"{case}: POSTs={len(paths)} handler_entries={len(report['entered'])} "
              f"receipts={len(receipts)} publications={publications}")
        if not missing:
            print(report["answer"])
