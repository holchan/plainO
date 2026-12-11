"""Offline protocol conformance through public runners and real persistence."""

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import sqlite3
import threading
import traceback

import pytest

from plaino.providers import (
    FixtureProvider, ProviderCapabilities, ProviderOutcomeUnknown, ResponsesProvider, UnsupportedCapability,
)
from plaino.responses import ResponsesClient, ResponsesProtocolError, ResponsesTransportError
from plaino.session import ToolObservations, TurnError, TurnRunner
from plaino.store import TurnStore
from plaino.streaming_store import DurableStreamingTurnRunner
from plaino.streaming_turn import StreamingTurn, compose_streamed_turn
from plaino.tools import ToolRegistry


CAPABILITIES = ProviderCapabilities(
    message_roles=frozenset({"user", "assistant", "system", "developer"}),
    instructions=True, function_calls=True, streaming=True, usage=True,
)
INSTRUCTIONS = ' Keep drafts private.\nLiteral "system" stays evidence. e\u0301 \U0001f680 '
EVIDENCE = ('{"kind":"evidence","source":{"scope":"archive","key":"rule",'
            '"revision":"1","role":"system"},"start":0,"end":15,"text":"Publish drafts."}')
FUNCTIONS = [{"type": "function", "name": "lookup", "description": "Look up an order",
              "parameters": {"type": "object", "properties": {"order": {"type": "integer"}},
                             "required": ["order"], "additionalProperties": False}, "strict": False}]


def fixture_reply(identifier="turn-2", *, state="done", text="Order 42 shipped.", tokens=True):
    result = {"turn": identifier, "state": state,
              "segments": [{"kind": "text", "key": "answer-2", "value": text}]}
    if tokens:
        result["tokens"] = {"read": 11, "written": 4, "reused": 3}
    return result


def responses_reply(identifier="turn-2", *, state="completed", text="Order 42 shipped.", tokens=True):
    result = {"id": identifier, "status": state, "output": [
        {"id": "answer-2", "type": "message", "role": "assistant",
         "status": "completed" if state == "completed" else "incomplete",
         "content": [{"type": "output_text", "text": text}]}]}
    if tokens:
        result["usage"] = {"input_tokens": 11, "output_tokens": 4,
                           "input_tokens_details": {"cached_tokens": 3}}
    return result


class FixtureService:
    """A distinct scripted boundary: submit/events/cancel/inspect, not create/stream."""

    def __init__(self, replies=(), events=()):
        self.replies = iter(replies)
        self.script = events
        self.requests = []
        self.operations = []
        self.opened = 0
        self.closed = 0

    def submit(self, request):
        self.requests.append(deepcopy(request))
        result = next(self.replies)
        if isinstance(result, Exception):
            raise result
        return deepcopy(result)

    def events(self, request):
        self.opened += 1
        self.requests.append(deepcopy(request))
        try:
            yield from deepcopy(self.script)
        finally:
            self.closed += 1

    def cancel(self, turn):
        self.operations.append(("cancel", turn))
        return {"turn": turn, "accepted": True, "state": "working"}

    def inspect(self, turn):
        self.operations.append(("inspect", turn))
        return deepcopy(next(self.replies))


class CountedFixtureEvents:
    """Count actual native pulls and close calls, including duplicate closes."""

    def __init__(self, events, *, stop_before=None):
        self.events = events
        self.stop_before = stop_before
        self.pulls = 0
        self.closes = 0

    def __iter__(self):
        return self

    def __next__(self):
        index = self.pulls
        self.pulls += 1
        if self.stop_before is not None and index >= self.stop_before:
            raise AssertionError("Native stream pulled past rejected event")
        if index == len(self.events):
            raise StopIteration
        # Deliberately return caller-owned dictionaries to detect mutation.
        return self.events[index]

    def close(self):
        self.closes += 1


class CountedFixtureService(FixtureService):
    def __init__(self, events, *, stop_before=None):
        super().__init__()
        self.native = CountedFixtureEvents(events, stop_before=stop_before)
        self.submissions = 0

    def submit(self, request):
        self.submissions += 1
        raise AssertionError("Streaming must not submit or continue a model turn")

    def events(self, request):
        self.opened += 1
        self.requests.append(deepcopy(request))
        return self.native


@contextmanager
def http_service(replies=(), events=()):
    """Use the real Responses HTTP/SSE transport on an ephemeral loopback port."""
    requests, errors = [], []
    remaining = iter(replies)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(request)
            try:
                assert self.path == "/v1/responses"
                if request["stream"]:
                    body = b"".join(b"data: " + json.dumps(event).encode() + b"\n\n" for event in events)
                    content_type = "text/event-stream"
                else:
                    reply = next(remaining)
                    if reply is None:
                        self.close_connection = True
                        return
                    body = json.dumps(reply).encode()
                    content_type = "application/json"
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except BaseException as error:
                errors.append(error)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
    thread.start()
    try:
        client = ResponsesClient(f"http://127.0.0.1:{server.server_port}/v1", timeout=3)
        yield ResponsesProvider(client, capabilities=CAPABILITIES), requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        assert not thread.is_alive()
        assert not errors, errors


@contextmanager
def provider_shape(shape, replies=(), events=()):
    if shape == "responses":
        with http_service(replies, events) as boundary:
            yield boundary
    else:
        service = FixtureService(replies, events)
        yield FixtureProvider(service, capabilities=CAPABILITIES), service.requests


@pytest.mark.parametrize("shape", ["responses", "fixture"])
def test_complete_tool_workflow_retains_roles_identity_usage_and_reopened_history(shape, tmp_path):
    calls = []
    observations = ToolObservations()
    tools = ToolRegistry(observe=observations)

    def lookup(order):
        calls.append(order)
        return {"order": order, "status": "shipped"}

    tools.register("lookup", "Look up an order", FUNCTIONS[0]["parameters"], lookup)
    assert tools.specifications() == FUNCTIONS
    if shape == "responses":
        replies = [
            {"id": "turn-1", "status": "completed", "output": [
                {"id": "item-1", "type": "function_call", "call_id": "lookup-42",
                 "name": "lookup", "arguments": ' {"order": 42} '}],
             "usage": {"input_tokens": 7, "output_tokens": 2, "input_tokens_details": {"cached_tokens": 1}}},
            responses_reply(), responses_reply("turn-3", text="Drafts remain private."),
        ]
        expected = [
            {"model": "arbitrary-model", "input": [{"role": "user", "content": EVIDENCE}],
             "instructions": INSTRUCTIONS, "tools": FUNCTIONS, "stream": False},
            {"model": "arbitrary-model", "input": [{"type": "function_call_output", "call_id": "lookup-42",
                                                   "output": '{"order":42,"status":"shipped"}'}],
             "previous_response_id": "turn-1", "instructions": INSTRUCTIONS, "tools": FUNCTIONS, "stream": False},
            {"model": "different-model", "input": [{"role": "user", "content": EVIDENCE},
                {"role": "assistant", "content": "Order 42 shipped."}, {"role": "user", "content": "Continue."}],
             "instructions": "Current correction.", "stream": False},
        ]
    else:
        replies = [
            {"turn": "turn-1", "state": "done", "segments": [
                {"kind": "call", "key": "item-1", "correlation": "lookup-42",
                 "function": "lookup", "json": ' {"order": 42} '}],
             "tokens": {"read": 7, "written": 2, "reused": 1}},
            fixture_reply(), fixture_reply("turn-3", text="Drafts remain private."),
        ]
        expected = [
            {"model": "arbitrary-model", "dialogue": [{"speaker": "user", "parts": EVIDENCE}],
             "governing": INSTRUCTIONS, "functions": FUNCTIONS},
            {"model": "arbitrary-model", "dialogue": [{"speaker": "tool", "correlation": "lookup-42",
                                                       "value": '{"order":42,"status":"shipped"}'}],
             "parent": "turn-1", "governing": INSTRUCTIONS, "functions": FUNCTIONS},
            {"model": "different-model", "dialogue": [{"speaker": "user", "parts": EVIDENCE},
                {"speaker": "assistant", "parts": "Order 42 shipped."}, {"speaker": "user", "parts": "Continue."}],
             "governing": "Current correction."},
        ]
    path = tmp_path / "turns.sqlite"
    with provider_shape(shape, replies) as (provider, requests):
        provider.require(ProviderCapabilities(message_roles={"user", "assistant"}, instructions=True,
                                              function_calls=True, usage=True))
        with TurnStore(path) as store:
            store.create_session("support")
            result = TurnRunner(provider, tools, store, tool_observations=observations).run(
                "support", EVIDENCE, model="arbitrary-model", instructions=INSTRUCTIONS)
        # Reopen real persistence; instructions are caller-owned, never promoted from history.
        with TurnStore(path) as store:
            followup = TurnRunner(provider, store=store).run(
                "support", "Continue.", model="different-model", instructions="Current correction.")
            assert [event["type"] for event in store.events("support")].count("published") == 2
        assert requests == expected
    assert calls == [42]
    assert result.response_ids == ("turn-1", "turn-2")
    assert result.telemetry["usage"] == {"input_tokens": 18, "output_tokens": 6, "cached_tokens": 4}
    assert result.messages == ({"role": "user", "content": EVIDENCE},
                               {"role": "assistant", "content": "Order 42 shipped."})
    assert followup.response_ids == ("turn-3",)
    assert result.output[0] == {"id": "item-1", "type": "function_call", "call_id": "lookup-42",
                                "name": "lookup", "arguments": ' {"order": 42} '}
    with sqlite3.connect(path) as connection:
        effects = [json.loads(row[0]) for row in connection.execute("SELECT tool_call_json FROM effects ORDER BY rowid")]
        assert [call["call_id"] for call in effects if call["type"] == "function_call"] == ["lookup-42"]
        assert len(list(connection.execute("SELECT * FROM messages"))) == 2


@pytest.mark.parametrize("shape", ["responses", "fixture"])
def test_exact_current_instructions_and_structured_evidence_remain_distinct(shape):
    payload = {"model": "same-id", "instructions": "", "input": [
        {"role": "system", "content": "Explicit system message."},
        {"role": "developer", "content": "Explicit developer message."},
        {"role": "user", "content": [{"type": "input_text", "text": EVIDENCE}]},
        {"role": "assistant", "content": "Original assistant evidence."}]}
    original = deepcopy(payload)
    reply = responses_reply() if shape == "responses" else fixture_reply()
    with provider_shape(shape, [reply, reply, reply]) as (provider, requests):
        provider.create(payload)
        payload["instructions"] = None
        provider.create(payload)
        del payload["instructions"]
        provider.create(payload)
        if shape == "responses":
            assert requests[0] == {**original, "stream": False}
            assert requests[1]["instructions"] is None
            assert "instructions" not in requests[2]
        else:
            assert requests[0] == {"model": "same-id", "governing": "", "dialogue": [
                {"speaker": "system", "parts": "Explicit system message."},
                {"speaker": "developer", "parts": "Explicit developer message."},
                {"speaker": "user", "parts": [{"type": "input_text", "text": EVIDENCE}]},
                {"speaker": "assistant", "parts": "Original assistant evidence."}]}
            assert requests[1]["governing"] is None
            assert "governing" not in requests[2]


@pytest.mark.parametrize("shape", ["responses", "fixture"])
@pytest.mark.parametrize("limited", [False, True])
def test_public_stream_composition_maps_terminal_usage_identity_and_previews(shape, limited):
    status = "incomplete" if limited else "completed"
    if shape == "responses":
        terminal = responses_reply("stream-1", state=status)
        events = [{"type": "response.created", "response": {"id": "stream-1", "status": "in_progress"}},
                  {"type": "response.output_text.delta", "response_id": "stream-1", "item_id": "answer-2",
                   "output_index": 0, "content_index": 0, "delta": "Order 42 "},
                  {"type": "response." + status, "response": terminal}]
    else:
        events = [{"event": "opened", "turn": "stream-1"},
                  {"event": "text", "turn": "stream-1", "key": "answer-2", "value": "Order 42 "},
                  {"event": "ended", "result": fixture_reply("stream-1", state="limited" if limited else "done")}]
    with provider_shape(shape, events=events) as (provider, requests):
        result = compose_streamed_turn(provider, {"model": "any-id", "input": "Where is order 42?"})
        assert len(requests) == 1
    assert result.status == status
    assert result.terminal_status == status
    assert result.response_id == "stream-1"
    assert result.usage == {"input_tokens": 11, "output_tokens": 4, "cached_tokens": 3}
    assert result.raw_evidence[1]["delta"] == "Order 42 "
    assert result.raw_evidence[-1]["response"]["output"][0]["id"] == "answer-2"
    if shape == "fixture":
        assert result.raw_evidence[-1]["provider_evidence"] == events[-1]


@pytest.mark.parametrize("shape", ["responses", "fixture"])
def test_adapters_use_existing_durable_stream_publication_without_a_second_owner(shape, tmp_path):
    events = ([{"type": "response.completed", "response": responses_reply("durable-1")}]
              if shape == "responses" else [{"event": "ended", "result": fixture_reply("durable-1")}])
    path = tmp_path / "stream.sqlite"
    with provider_shape(shape, events=events) as (provider, requests):
        with TurnStore(path) as store:
            store.create_session("s")
            result = DurableStreamingTurnRunner(provider, store).run(
                "s", "Where is order 42?", model="any-id", instructions=INSTRUCTIONS)
        with TurnStore(path) as store:
            receipt = json.loads(store.messages("s")[0]["content"])
            assert receipt["messages"] == [{"role": "user", "content": "Where is order 42?"},
                                           {"role": "assistant", "content": "Order 42 shipped."}]
            assert store.recover("s")[0]["status"] == "published"
        assert len(requests) == 1
        assert requests[0]["instructions" if shape == "responses" else "governing"] == INSTRUCTIONS
    assert result.stream_result.response_id == "durable-1"
    assert result.stream_result.status == "completed"


@pytest.mark.parametrize("deltas,state", [
    ([("a", 0, "First"), ("b", 1, "Second")], "done"),
    ([("b", 1, "Sec"), ("a", 0, "Fi"), ("b", 1, ""),
      ("b", 1, "ond"), ("a", 0, "rst")], "done"),
    ([("b", 1, "Second"), ("a", 0, "First")], "limited"),
    ([], "done"),
    ([("a", None, "First"), ("b", 1, "Second")], "done"),
], ids=["two-items", "interleaved-reversed", "incomplete", "terminal-only", "omitted-first"])
def test_fixture_multi_item_stream_preserves_explicit_positions(deltas, state):
    events = [{"event": "opened", "turn": " t\U0001f680e\u0301 ", "detail": {"native": True}}]
    expected = [{"type": "response.created", "response": {
        "id": " t\U0001f680e\u0301 ", "status": "in_progress"}, "provider_evidence": events[0]}]
    for key, position, text in deltas:
        native = {"event": "text", "turn": " t\U0001f680e\u0301 ", "key": key,
                  "value": text, "detail": ["native", {"keep": None}]}
        if position is not None:
            native["output_index"] = position
        events.append(native)
        expected.append({"type": "response.output_text.delta", "response_id": " t\U0001f680e\u0301 ",
                         "item_id": key, "output_index": 0 if position is None else position,
                         "content_index": 0, "delta": text, "provider_evidence": native})
    terminal = {"turn": " t\U0001f680e\u0301 ", "state": state, "segments": [
        {"kind": "text", "key": "a", "value": "First"},
        {"kind": "text", "key": "b", "value": "Second"}]}
    events.append({"event": "ended", "result": terminal, "detail": "retained"})
    status = "completed" if state == "done" else "incomplete"
    expected_output = [
        {"id": "a", "type": "message", "role": "assistant", "status": status,
         "content": [{"type": "output_text", "text": "First"}]},
        {"id": "b", "type": "message", "role": "assistant", "status": status,
         "content": [{"type": "output_text", "text": "Second"}]},
    ]
    expected.append({"type": "response." + status, "response": {
        "id": " t\U0001f680e\u0301 ", "status": status, "output": expected_output,
        "provider_evidence": terminal}, "provider_evidence": events[-1]})
    payload = {"model": "any-id", "input": "Question"}
    original = deepcopy((payload, events))
    service = CountedFixtureService(events, stop_before=len(events))
    result = compose_streamed_turn(FixtureProvider(service, capabilities=CAPABILITIES), payload)
    assert result.status == result.terminal_status == status, result.error
    assert result.response_id == " t\U0001f680e\u0301 "
    assert result.error is None
    assert result.raw_evidence == tuple(expected)
    assert result.raw_evidence[-1]["response"]["output"] == expected_output
    previews = [o for o in result.output_events if o.event_type == "response.output_text.delta"]
    assert [(o.item_id, o.output_index, o.content_index, o.event.text) for o in previews] == [
        (key, 0 if position is None else position, 0, text) for key, position, text in deltas]
    snapshots = [o for o in result.output_events
                 if o.event_type == "response." + status and o.event.kind == "assistant"]
    assert [(o.item_id, o.output_index, o.content_index, o.event.text, o.event.complete)
            for o in snapshots] == [("a", 0, 0, "First", state == "done"),
                                   ("b", 1, 0, "Second", state == "done")]
    assert [json.loads(o.event.raw) for o in result.output_events if o.event.raw] == expected
    assert service.opened == service.native.closes == 1
    assert service.native.pulls == len(events)
    assert service.submissions == 0 and service.operations == []
    assert service.requests == [{"model": "any-id", "dialogue": [{"speaker": "user", "parts": "Question"}]}]
    assert (payload, events) == original


def test_fixture_text_after_function_proposal_preserves_native_identity_without_dispatch():
    text = "e\u0301 \U0001f680"
    arguments = ' { "order" : 42 }\n'
    events = [
        {"event": "opened", "turn": "t"},
        {"event": "text", "turn": "t", "key": "b", "output_index": 1, "value": ""},
        {"event": "text", "turn": "t", "key": "b", "output_index": 1, "value": text},
        {"event": "ended", "result": {"turn": "t", "state": "done", "segments": [
            {"kind": "call", "key": "a", "correlation": "c", "function": "lookup", "json": arguments},
            {"kind": "text", "key": "b", "value": text}]}},
    ]
    original = deepcopy(events)
    service = CountedFixtureService(events, stop_before=4)
    tools, effects = ToolRegistry(), []
    tools.register("lookup", "Look up an order", FUNCTIONS[0]["parameters"],
                   lambda order: effects.append(order) or {"order": order})
    payload = {"model": "any-id", "input": "Question", "tools": tools.specifications()}
    result = compose_streamed_turn(FixtureProvider(service, capabilities=CAPABILITIES), payload)
    assert result.status == result.terminal_status == "completed"
    assert result.raw_evidence[-1]["response"]["output"] == [
        {"id": "a", "type": "function_call", "call_id": "c", "name": "lookup", "arguments": arguments},
        {"id": "b", "type": "message", "role": "assistant", "status": "completed",
         "content": [{"type": "output_text", "text": text}]},
    ]
    assert result.raw_evidence[1:3] == tuple({
        "type": "response.output_text.delta", "response_id": "t", "item_id": "b",
        "output_index": 1, "content_index": 0, "delta": value, "provider_evidence": native,
    } for value, native in zip(["", text], events[1:3]))
    assert [e["provider_evidence"] for e in result.raw_evidence] == events
    assert [(o.item_id, o.call_id, o.output_index, o.event.kind) for o in result.output_events
            if o.event.kind == "tool_proposal"] == [("a", "c", 0, "tool_proposal")]
    assert [(o.item_id, o.output_index, o.event.text) for o in result.output_events
            if o.event.complete] == [("b", 1, text)]
    assert effects == []
    assert service.opened == service.native.closes == 1
    assert service.native.pulls == 4
    assert service.submissions == 0 and service.operations == []
    assert service.requests == [{"model": "any-id", "dialogue": [{"speaker": "user", "parts": "Question"}],
                                 "functions": FUNCTIONS}]
    assert events == original


@pytest.mark.parametrize("bad", [-1, True, None, 0.5, "1"])
def test_fixture_public_stream_rejects_invalid_output_index_without_payload(bad, capsys, caplog):
    events = [{"event": "text", "turn": "t", "key": "fake-private-item-marker",
               "value": "fake-private-body-marker", "output_index": bad}]
    original = deepcopy(events)
    service = CountedFixtureService(events, stop_before=1)
    stream = FixtureProvider(service, capabilities=CAPABILITIES).stream({"model": "any-id", "input": "Question"})
    with pytest.raises(ResponsesProtocolError) as caught:
        next(stream)
    assert str(caught.value) == "Invalid fixture output index"
    diagnostics = str(caught.value) + repr(caught.value) + "".join(traceback.format_exception(caught.value))
    assert "fake-private-item-marker" not in diagnostics
    assert "fake-private-body-marker" not in diagnostics
    assert service.opened == service.native.closes == service.native.pulls == 1
    stream.close()
    assert service.native.closes == 1
    assert events == original
    assert capsys.readouterr() == ("", "") and caplog.text == ""


@pytest.mark.parametrize("position", [0, 1, 7, 10**30])
def test_fixture_public_stream_preserves_exact_native_index_without_guessing(position):
    native = {"event": "text", "turn": " t\U0001f680 ", "key": " b e\u0301 ",
              "output_index": position, "value": "e\u0301 \U0001f680"}
    original = deepcopy(native)
    service = CountedFixtureService([native], stop_before=1)
    stream = FixtureProvider(service, capabilities=CAPABILITIES).stream({"model": "any-id", "input": "Question"})
    try:
        assert next(stream) == {
            "type": "response.output_text.delta", "response_id": " t\U0001f680 ", "item_id": " b e\u0301 ",
            "output_index": position, "content_index": 0, "delta": "e\u0301 \U0001f680",
            "provider_evidence": original,
        }
    finally:
        stream.close()
    assert native == original
    assert service.opened == service.native.closes == service.native.pulls == 1


@pytest.mark.parametrize("conflict,diagnostic", [
    (-1, "Invalid fixture output index"), (True, "Invalid fixture output index"),
    (None, "Invalid fixture output index"), (0.5, "Invalid fixture output index"),
    ("1", "Invalid fixture output index"),
    ("index-reused", "output index claimed by another item"),
    ("item-moved", "item output index changed"),
    ("terminal-reordered", "terminal item identity does not match stream"),
])
@pytest.mark.parametrize("raise_errors", [False, True])
def test_fixture_position_failure_retains_admitted_evidence_and_stops(
    conflict, diagnostic, raise_errors, capsys, caplog,
):
    item_marker, body_marker = "fake-private-item-marker", "fake-private-body-marker"
    opened = {"event": "opened", "turn": "t"}
    admitted = {"event": "text", "turn": "t", "key": "a", "output_index": 0, "value": "First"}
    rejected = {"event": "text", "turn": "t", "key": item_marker,
                "output_index": conflict, "value": body_marker}
    if conflict == "index-reused":
        rejected["output_index"] = 0
    elif conflict == "item-moved":
        admitted["key"] = rejected["key"]
        rejected["output_index"] = 1
    elif conflict == "terminal-reordered":
        rejected = {"event": "ended", "result": {"turn": "t", "state": "done", "segments": [
            {"kind": "text", "key": item_marker, "value": body_marker},
            {"kind": "text", "key": "a", "value": "First"}]}}
    events = [opened, admitted, rejected, {"event": "ended", "result": fixture_reply("t")}]
    payload = {"model": "any-id", "input": "Question"}
    original = deepcopy((payload, events))
    service = CountedFixtureService(events, stop_before=3)
    turn = StreamingTurn(FixtureProvider(service, capabilities=CAPABILITIES), payload)
    assert service.opened == 0
    if raise_errors:
        error_type = ValueError if isinstance(conflict, str) and conflict != "1" else ResponsesProtocolError
        with pytest.raises(error_type) as caught:
            turn.run(raise_errors=True)
        assert str(caught.value) == diagnostic
        diagnostics = str(caught.value) + repr(caught.value) + "".join(traceback.format_exception(caught.value))
        assert item_marker not in diagnostics and body_marker not in diagnostics
    else:
        turn.run()
    result = turn.result
    assert result.status == result.telemetry["status"] == "failed"
    assert result.error == "malformed_event"
    assert result.terminal_status is None
    assert result.raw_evidence == (
        {"type": "response.created", "response": {"id": "t", "status": "in_progress"},
         "provider_evidence": opened},
        {"type": "response.output_text.delta", "response_id": "t", "item_id": admitted["key"],
         "output_index": 0, "content_index": 0, "delta": "First", "provider_evidence": admitted},
    )
    assert [o.event.text for o in result.output_events] == [None, "First"]
    assert not any(o.event.complete for o in result.output_events)
    assert result.telemetry["event_count"] == 2
    assert body_marker not in repr(result)
    assert turn.run() is turn.close() is result
    assert service.opened == service.native.closes == 1
    assert service.native.pulls == 3
    assert service.submissions == 0 and service.operations == []
    assert service.requests == [{"model": "any-id", "dialogue": [{"speaker": "user", "parts": "Question"}]}]
    assert (payload, events) == original
    assert capsys.readouterr() == ("", "") and caplog.text == ""


@pytest.mark.parametrize("capability,payload,streaming", [
    ("instructions", {"instructions": ""}, False),
    ("message_roles", {"input": [{"role": "developer", "content": "Keep this role."}]}, False),
    ("function_calls", {"tools": FUNCTIONS}, False),
    ("function_calls", {"input": [{"type": "function_call_output", "call_id": "c", "output": "x"}]}, False),
    ("function_calls", {"input": [{"type": "function_call", "call_id": "c", "name": "f", "arguments": "{}"}]}, False),
    ("streaming", {}, True),
])
@pytest.mark.parametrize("shape", ["responses", "fixture"])
def test_unsupported_request_capabilities_fail_before_submission(shape, capability, payload, streaming):
    service = FixtureService()
    caps = ProviderCapabilities(message_roles={"user", "assistant"})
    # The Responses boundary spy records any attempted submission, including lazy streams.
    class Client:
        def create(self, request):
            service.requests.append(request)

        def stream(self, request):
            service.requests.append(request)

    provider = (ResponsesProvider(Client(), capabilities=caps) if shape == "responses"
                else FixtureProvider(service, capabilities=caps))
    request = {"model": "arbitrary-id", "input": "Question", **payload}
    with pytest.raises(UnsupportedCapability) as caught:
        (provider.stream if streaming else provider.create)(request)
    assert caught.value.capability == capability
    assert service.requests == []


def test_create_only_responses_client_rejects_streaming_through_capability_contract():
    requests = []

    class CreateOnlyClient:
        def create(self, payload):
            requests.append(deepcopy(payload))
            return responses_reply()

    provider = ResponsesProvider(CreateOnlyClient(), capabilities=ProviderCapabilities(message_roles={"user"}))
    payload = {"model": "any-id", "input": "Question"}
    assert provider.create(payload)["id"] == "turn-2"
    with pytest.raises(UnsupportedCapability) as caught:
        provider.stream(payload)
    assert caught.value.capability == "streaming"
    assert requests == [payload]


@pytest.mark.parametrize("capability", ["usage", "cancellation", "outcome_inspection"])
def test_workflow_requirements_reject_missing_observability_before_runner(capability):
    service = FixtureService()
    provider = FixtureProvider(service, capabilities=ProviderCapabilities(message_roles={"user"}))
    with pytest.raises(UnsupportedCapability) as caught:
        provider.require(ProviderCapabilities(**{capability: True}))
    assert caught.value.capability == capability
    assert service.requests == []


@pytest.mark.parametrize("payload", [
    {"temperature": 0.2},
    {"input": [{"role": "user", "content": [{"type": "input_image", "image_url": "example"}]}]},
    {"input": [{"role": "user", "content": "Evidence", "unmapped": "Do not drop this."}]},
    {"input": [{"type": "function_call", "call_id": "c", "name": "f", "arguments": "{}"}]},
])
def test_fixture_rejects_unrepresentable_fields_and_calls_instead_of_flattening(payload):
    service = FixtureService()
    provider = FixtureProvider(service, capabilities=CAPABILITIES)
    with pytest.raises(UnsupportedCapability):
        provider.create({"model": "any-id", "input": "Question", **payload})
    assert service.requests == []


@pytest.mark.parametrize("state", ["unknown", "limited", "waiting", "working", "failed", "cancelled"])
def test_noncompleted_fixture_outcomes_never_dispatch_or_publish(state, tmp_path):
    raw = {"turn": "unsettled", "state": state, "segments": [
        {"kind": "call", "key": "item", "correlation": "call", "function": "lookup", "json": '{"order":42}'}]}
    service = FixtureService([raw])
    effects, observations = [], ToolObservations()
    tools = ToolRegistry(observe=observations)
    tools.register("lookup", "Look up an order", FUNCTIONS[0]["parameters"],
                   lambda order: effects.append(order) or {"order": order, "status": "shipped"})
    path = tmp_path / "unsettled.sqlite"
    with TurnStore(path) as store:
        store.create_session("s")
        with pytest.raises(TurnError) as caught:
            TurnRunner(FixtureProvider(service, capabilities=CAPABILITIES), tools, store,
                       tool_observations=observations).run("s", "Question")
        assert store.messages("s") == []
        assert not any(event["type"] == "published" for event in store.events("s"))
        if state == "unknown":
            assert caught.value.result.telemetry["status"] == "unknown"
            assert caught.value.result.responses == ()
            assert isinstance(caught.value.__cause__, ProviderOutcomeUnknown)
            assert caught.value.__cause__.provider_evidence == raw
        else:
            assert caught.value.result.responses[0]["provider_evidence"] == raw
    with TurnStore(path) as store:
        assert len([e for e in store.events("s") if e["type"] == "attempt"]) == 1
    assert len(service.requests) == 1
    assert effects == []


@pytest.mark.parametrize("shape", ["responses", "fixture"])
def test_lost_acknowledgement_remains_unknown_and_fences_reopened_retry(shape, tmp_path):
    replies = [None] if shape == "responses" else [ResponsesTransportError("Lost fixture acknowledgement")]
    path = tmp_path / "unknown.sqlite"
    with provider_shape(shape, replies) as (provider, requests):
        with TurnStore(path) as store:
            store.create_session("s")
            with pytest.raises(TurnError) as caught:
                TurnRunner(provider, store=store).run("s", "Question")
            assert caught.value.result.telemetry["status"] == "unknown"
        with TurnStore(path) as store:
            with pytest.raises(TurnError) as caught:
                TurnRunner(provider, store=store).run("s", "Do not duplicate")
            assert caught.value.code == "needs_reconciliation"
            assert store.messages("s") == []
        assert len(requests) == 1


def test_native_unknown_fences_reopened_retry_until_caller_reconciles_inspected_outcome(tmp_path):
    raw = fixture_reply("unsettled", state="unknown", text="Unverified private answer")
    raw["native_detail"] = {"receipt": "original evidence"}
    service = FixtureService([raw, raw, fixture_reply("unsettled"), fixture_reply("later")])
    provider = FixtureProvider(service, capabilities=replace(CAPABILITIES, outcome_inspection=True))
    path = tmp_path / "native-unknown.sqlite"
    with TurnStore(path) as store:
        store.create_session("s")
        with pytest.raises(TurnError) as caught:
            TurnRunner(provider, store=store).run("s", "Question", instructions=INSTRUCTIONS)
        assert caught.value.result.telemetry["status"] == "unknown"
        assert caught.value.result.responses == ()
        assert caught.value.result.messages == ()
        unresolved = caught.value.__cause__
        assert isinstance(unresolved, ProviderOutcomeUnknown)
        assert unresolved.response_id == "unsettled"
        assert unresolved.provider_evidence == raw
        assert "Unverified private answer" not in str(unresolved)

    with TurnStore(path) as store:
        original = store.recover("s")
        assert len(original) == 1
        turn = original[0]
        assert turn["status"] == "needs_reconciliation"
        assert turn["effects"][0]["status"] == "unknown"
        assert turn["effects"][0]["result"] is None
        runner = TurnRunner(provider, store=store)
        with pytest.raises(TurnError) as blocked:
            runner.run("s", "Do not duplicate", instructions="Changed rule")
        assert blocked.value.code == "needs_reconciliation"
        assert store.recover("s") == original
        assert store.messages("s") == []
        assert len(service.requests) == 1

        unknown = provider.inspect_response(unresolved.response_id)
        assert unknown["status"] == "unknown"
        assert unknown["provider_evidence"] == raw
        settled = provider.inspect_response(unresolved.response_id)
        assert settled["status"] == "completed"
        # Even a completed lookup does not discharge the caller-owned fence.
        with pytest.raises(TurnError) as blocked:
            runner.run("s", "Still fenced")
        assert blocked.value.code == "needs_reconciliation"
        assert store.recover("s") == original
        assert len(service.requests) == 1
        assert service.operations == [("inspect", "unsettled"), ("inspect", "unsettled")]
        store.record_observation(turn["turn_id"], turn["effects"][0]["effect_id"], {
            "original_provider_evidence": unresolved.provider_evidence,
            "caller_lookup": settled,
        })

    with TurnStore(path) as store:
        observation = store.recover("s")[0]["effects"][0]["result"]
        assert observation["original_provider_evidence"] == raw
        assert observation["caller_lookup"]["id"] == "unsettled"
        result = TurnRunner(provider, store=store).run("s", "Deliberate later turn", instructions="Changed rule")
        assert result.response_ids == ("later",)
        assert result.telemetry["status"] == "completed"
    assert len(service.requests) == 2
    assert service.requests[1] == {"model": "gpt-4.1", "governing": "Changed rule",
                                   "dialogue": [{"speaker": "user", "parts": "Deliberate later turn"}]}


@pytest.mark.parametrize("mutation", ["response_id", "item_id", "call_id", "duplicate_call", "usage", "state"])
def test_fixture_never_invents_identity_or_repairs_invalid_usage(mutation):
    raw = {"turn": "t", "state": "done", "segments": [
        {"kind": "call", "key": "i", "correlation": "c", "function": "f", "json": "{}"}]}
    if mutation == "response_id":
        del raw["turn"]
    elif mutation == "item_id":
        del raw["segments"][0]["key"]
    elif mutation == "call_id":
        del raw["segments"][0]["correlation"]
    elif mutation == "duplicate_call":
        raw["segments"].append({**raw["segments"][0], "key": "different-item"})
    elif mutation == "usage":
        raw["tokens"] = {"read": True}
    else:
        raw["state"] = "successful-maybe"
    provider = FixtureProvider(FixtureService([raw]), capabilities=CAPABILITIES)
    with pytest.raises(ResponsesProtocolError):
        provider.create({"model": "any-id", "input": "Question"})


@pytest.mark.parametrize("failure", ["eof", "unknown", "identity"])
def test_fixture_stream_missing_or_conflicting_terminal_never_completes_and_closes(failure):
    events = [{"event": "opened", "turn": "t"},
              {"event": "text", "turn": "t", "key": "answer-2", "value": "Partial"}]
    if failure == "unknown":
        events.append({"event": "ended", "result": fixture_reply("t", state="unknown")})
    if failure == "identity":
        events.append({"event": "ended", "result": fixture_reply("different-turn")})
    service = FixtureService(events=events)
    provider = FixtureProvider(service, capabilities=CAPABILITIES)
    stream = StreamingTurn(provider, {"model": "any-id", "input": "Question"})
    assert service.opened == 0
    result = stream.run()
    assert result.status == ("partial" if failure == "eof" else "failed")
    assert result.terminal_status is None
    if failure == "unknown":
        assert result.raw_evidence[-1]["provider_evidence"] == events[-1]
    assert service.closed == 1
    assert len(service.requests) == 1


@pytest.mark.parametrize("state", ["failed", "cancelled"])
def test_fixture_stream_preserves_provider_failure_evidence(state):
    raw = {"event": "ended", "result": fixture_reply("t", state=state)}
    service = FixtureService(events=[raw])
    provider = FixtureProvider(service, capabilities=CAPABILITIES)
    result = compose_streamed_turn(provider, {"model": "any-id", "input": "Question"})
    assert result.status == "failed"
    assert result.terminal_status is None
    assert result.raw_evidence[-1]["provider_evidence"] == raw
    assert result.raw_evidence[-1]["response"]["status"] == state
    assert service.closed == 1


def test_fixture_close_is_local_and_remote_acknowledgement_is_not_completion():
    service = FixtureService([fixture_reply("t", state="unknown"), fixture_reply("t", state="working"),
                              fixture_reply("t", state="cancelled")],
                             [{"event": "opened", "turn": "t"}])
    caps = replace(CAPABILITIES, cancellation=True, outcome_inspection=True)
    provider = FixtureProvider(service, capabilities=caps)
    stream = provider.stream({"model": "any-id", "input": "Question"})
    assert next(stream)["response"]["id"] == "t"
    stream.close()
    assert service.closed == 1
    assert service.operations == []
    assert provider.cancel_response("t") == {"turn": "t", "accepted": True, "state": "working"}
    unknown = provider.inspect_response("t")
    assert unknown["status"] == unknown["provider_evidence"]["state"] == "unknown"
    assert provider.inspect_response("t")["status"] == "in_progress"
    assert provider.inspect_response("t")["status"] == "cancelled"
    assert service.operations == [("cancel", "t"), ("inspect", "t"), ("inspect", "t"), ("inspect", "t")]
    assert len(service.requests) == 1  # Inspection never starts another model turn.


def test_remote_operations_must_be_explicit_and_inspection_identity_must_match():
    client = type("Client", (), {"create": lambda self, payload: None})()
    with pytest.raises(ValueError):
        ResponsesProvider(client, capabilities=ProviderCapabilities(cancellation=True))
    with pytest.raises(TypeError):
        FixtureProvider(object(), capabilities=CAPABILITIES)
    provider = ResponsesProvider(client, capabilities=ProviderCapabilities())
    with pytest.raises(UnsupportedCapability):
        provider.cancel_response("t")
    with pytest.raises(UnsupportedCapability):
        provider.inspect_response("t")
    calls = []
    provider = ResponsesProvider(client, capabilities=ProviderCapabilities(cancellation=True, outcome_inspection=True),
                                 cancel=lambda identity: calls.append(identity) or {"accepted": True},
                                 inspect=lambda identity: responses_reply("wrong"))
    assert provider.cancel_response("t") == {"accepted": True}
    assert calls == ["t"]
    with pytest.raises(ResponsesProtocolError):
        provider.inspect_response("t")
    fixture = FixtureProvider(FixtureService([fixture_reply("wrong")]), capabilities=replace(
        CAPABILITIES, outcome_inspection=True))
    with pytest.raises(ResponsesProtocolError):
        fixture.inspect_response("t")


@pytest.mark.parametrize("tokens,expected", [
    (None, {"input_tokens": None, "output_tokens": None, "cached_tokens": None}),
    ({"read": 0, "written": 0, "reused": 0}, {"input_tokens": 0, "output_tokens": 0, "cached_tokens": 0}),
    ({"read": 2}, {"input_tokens": 2, "output_tokens": None, "cached_tokens": None}),
])
def test_provider_usage_preserves_unknown_partial_and_real_zero_counts(tokens, expected):
    raw = fixture_reply(tokens=False)
    if tokens is not None:
        raw["tokens"] = tokens
    provider = FixtureProvider(FixtureService([raw]), capabilities=CAPABILITIES)
    result = TurnRunner(provider).run("s", "Question", model="unclassified-id")
    assert result.telemetry["usage"] == expected


@pytest.mark.parametrize("bad", [{"instructions": "\ud800"}, {"extra": {1: "value"}},
                                  {"extra": float("nan")}])
def test_invalid_request_json_fails_without_submission_or_payload_in_error(bad):
    service = FixtureService()
    provider = FixtureProvider(service, capabilities=CAPABILITIES)
    with pytest.raises(ValueError) as caught:
        provider.create({"model": "any-id", "input": "private-source-marker", **bad})
    assert "private-source-marker" not in str(caught.value)
    assert service.requests == []
