"""Native Messages protocol checks and installed, scripted loopback exchanges."""

from contextlib import closing
import inspect
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import threading

import pytest

from plaino.messages_stream import MessagesTextStream
from plaino.providers import ProviderCapabilities, SnapshotLimits, UnsupportedCapability
from plaino.responses import ResponsesProtocolError
from plaino.streaming_turn import StreamingTurn
from test_cli import (
    KEY, adopt_cli_rule, completed, installed_cli, provider, saved_state_snapshot,
    sse_reply, sse_wire, stream_events,
)


REQUEST = {"model": "alias", "input": "Which version?"}
CAPABILITIES = ProviderCapabilities(message_roles={"user", "assistant"}, instructions=True,
                                    streaming=True, usage=True)


def events(reason="end_turn"):
    return [
        {"type": "message_start", "message": {
            "id": "msg_314", "type": "message", "role": "assistant", "content": [],
            "model": "reported-314", "stop_reason": None,
            "usage": {"input_tokens": 12, "output_tokens": 1, "cache_read_input_tokens": 3}}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0,
         "delta": {"type": "text_delta", "text": "Current "}},
        {"type": "content_block_stop", "index": 0},
        {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": "Python "}},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "3.14"}},
        {"type": "content_block_stop", "index": 1},
        {"type": "message_delta", "delta": {"stop_reason": reason, "stop_sequence": None},
         "usage": {"output_tokens": 5}},
        {"type": "message_stop"},
    ]


class Reader:
    def __init__(self, client):
        self.client = client
        self.values = iter(client.values)

    def __iter__(self):
        return self

    def __next__(self):
        self.client.reads += 1
        return next(self.values)

    def close(self):
        self.client.closed.append("reader")


class Native:
    def __init__(self, values):
        self.values = values
        self.sent = []
        self.reads = 0
        self.closed = []

    def stream(self, payload):
        self.sent.append(payload)
        return self

    def __iter__(self):
        return Reader(self)

    def close(self):
        self.closed.append("source")


def textless_events(reason="max_tokens"):
    return [
        {"type": "message_start", "message": {
            "id": "msg_limit", "type": "message", "role": "assistant", "content": [],
            "model": "reported-limit", "usage": {"input_tokens": 17, "output_tokens": 0}}},
        {"type": "message_delta", "message_id": "msg_limit",
         "delta": {"stop_reason": reason}, "usage": {"output_tokens": 0}},
        {"type": "message_stop", "message_id": "msg_limit"},
    ]


@pytest.mark.parametrize("input_tokens", [17, 0])
def test_textless_limit_retains_exact_terminal_without_inventing_content(input_tokens):
    values = textless_events()
    values[0]["message"]["usage"]["input_tokens"] = input_tokens
    client = Native([*values, {"type": "must_not_read"}])
    adapter = MessagesTextStream(client, max_tokens=1, capabilities=CAPABILITIES, max_events=3)
    admitted = adapter.validate_request(REQUEST)
    stream = adapter.stream(admitted)
    assert not client.sent and client.reads == 0 and not client.closed
    assert next(stream) == {
        "type": "response.created", "response": {
            "id": "msg_limit", "model": "reported-limit", "status": "in_progress"},
        "provider_evidence": values[0]}
    terminal = next(stream)
    assert client.reads == 3 and client.closed == ["reader", "source"]
    assert terminal == {
        "type": "response.incomplete", "response": {
            "id": "msg_limit", "model": "reported-limit", "status": "incomplete", "output": [],
            "incomplete_details": {"reason": "max_output_tokens"},
            "usage": {"input_tokens": input_tokens, "output_tokens": 0}},
        "provider_evidence": {"message_delta": values[1], "message_stop": values[2]}}
    assert list(stream) == [] and len(client.sent) == 1


@pytest.mark.parametrize("failure,reads", [
    ("missing_stop", 3), ("foreign_stop", 3), ("foreign_delta", 2),
    ("conflicting_reason", 3), ("end_turn", 2), ("open_block", 3), ("event_bound", 2),
    ("cleanup", 3), ("cancel", 1),
])
def test_textless_stop_requires_confirmed_lifecycle_and_cleanup(failure, reads):
    values = textless_events()
    if failure == "missing_stop":
        values.pop()
    elif failure == "foreign_stop":
        values[-1]["message_id"] = "foreign"
    elif failure == "foreign_delta":
        values[1]["delta"]["id"] = "foreign"
    elif failure == "conflicting_reason":
        values[-1]["stop_reason"] = "end_turn"
    elif failure == "end_turn":
        values[1]["delta"]["stop_reason"] = "end_turn"
    elif failure == "open_block":
        values.insert(1, {"type": "content_block_start", "index": 0,
                          "content_block": {"type": "text", "text": ""}})

    class Client(Native):
        def close(self):
            super().close()
            if failure == "cleanup":
                raise OSError("source cleanup failed")

    client = Client(values)
    adapter = MessagesTextStream(client, max_tokens=1, capabilities=CAPABILITIES,
                                 max_events=2 if failure == "event_bound" else 4)
    observed = []
    result = StreamingTurn(adapter, REQUEST, on_output=observed.append,
                           cancellation=lambda: failure == "cancel" and bool(observed)).run()
    assert result.status == ("cancelled" if failure == "cancel" else "failed")
    assert result.terminal_status is None and result.response_id == "msg_limit"
    assert [event["type"] for event in result.raw_evidence] == ["response.created"]
    assert all(output.event.kind != "assistant" for output in result.output_events)
    assert client.reads == reads and client.closed == ["reader", "source"]
    assert len(client.sent) == 1


def test_idle_admission_detaches_both_shapes_and_delivers_each_fragment_before_reading_more():
    client = Native(events() + [{"type": "must_not_read"}])
    adapter = MessagesTextStream(client, max_tokens=80, capabilities=CAPABILITIES,
                                 max_events=9, max_text_bytes=19)
    adapter.require(ProviderCapabilities(streaming=True, instructions=True, usage=True,
                                         message_roles={"user", "assistant"}))
    with pytest.raises(UnsupportedCapability):
        adapter.require(ProviderCapabilities(cancellation=True))
    request = {"model": "alias", "instructions": "Rule", "input": [
        {"role": "user", "content": "First"}, {"role": "assistant", "content": "Old"},
        {"role": "user", "content": [{"type": "input_text", "text": "Next"},
                                     {"type": "input_text", "text": "?"}]}]}
    admitted = adapter.validate_request(request, streaming=True)
    stream = adapter.stream(admitted)
    admitted["input"][0]["content"] = "after"
    assert request["input"][0]["content"] == "First" and client.sent == []
    assert next(stream)["response"]["id"] == "msg_314" and client.reads == 1
    assert client.sent == [{"model": "alias", "stream": True, "max_tokens": 80, "system": "Rule",
                            "messages": [
                                {"role": "user", "content": [{"type": "text", "text": "First"}]},
                                {"role": "assistant", "content": [{"type": "text", "text": "Old"}]},
                                {"role": "user", "content": [{"type": "text", "text": "Next"},
                                                             {"type": "text", "text": "?"}]}]}]
    for index, text, count in [(0, "Current ", 3), (1, "Python ", 5), (1, "3.14", 6)]:
        preview = next(stream)
        assert (preview["content_index"], preview["delta"], client.reads) == (index, text, count)
        preview["provider_evidence"].clear()
    terminal, = stream
    assert client.reads == 9 and client.closed == ["reader", "source"]
    assert terminal["type"] == "response.completed"
    assert terminal["response"] == {
        "id": "msg_314", "status": "completed", "model": "reported-314",
        "usage": {"input_tokens": 12, "output_tokens": 5, "cache_read_input_tokens": 3,
                  "input_tokens_details": {"cached_tokens": 3}},
        "output": [{"type": "message", "role": "assistant", "id": "msg_314", "status": "completed",
                    "content": [{"type": "output_text", "text": "Current "},
                                {"type": "output_text", "text": "Python 3.14"}]}]}


def test_leading_ping_shares_the_exact_native_event_allowance():
    client = Native([{"type": "ping"}, *events(), {"type": "must_not_read"}])
    adapter = MessagesTextStream(client, max_tokens=10, capabilities=CAPABILITIES, max_events=10)
    admitted = adapter.validate_request(REQUEST, streaming=True)
    stream = adapter.stream(admitted)
    assert not client.sent and client.reads == 0
    assert next(stream) == {"type": "response.created", "provider_evidence": events()[0],
                            "response": {"id": "msg_314", "status": "in_progress", "model": "reported-314"}}
    assert client.reads == 2
    for text, count in [("Current ", 4), ("Python ", 6), ("3.14", 7)]:
        assert next(stream)["delta"] == text and client.reads == count
    terminal, = stream
    assert terminal["type"] == "response.completed" and terminal["response"]["id"] == "msg_314"
    assert client.reads == 10 and client.closed == ["reader", "source"] and len(client.sent) == 1


@pytest.mark.parametrize("invalid", [
    {"type": "message_stop"}, {"type": "error"}, events()[2],
    {"type": "ping", "id": "msg_314"}, {"type": "ping", "message_id": "other"},
    {"type": "ping", "response_id": "other"}, {"type": "ping", "error": {"type": "overloaded"}},
    {"type": "ping", "usage": {"input_tokens": 1}}, {"type": "ping", "stop_reason": "end_turn"},
    {"type": "ping", "delta": {"text": "hidden"}}, {"type": "ping", "message": events()[0]["message"]},
])
def test_only_plain_heartbeats_can_precede_start(invalid):
    client = Native([{"type": "ping"}, invalid, *events()])
    stream = MessagesTextStream(client, max_tokens=10, capabilities=CAPABILITIES).stream(REQUEST)
    with pytest.raises(ResponsesProtocolError, match="sequence"):
        next(stream)
    assert client.reads == 2 and client.closed == ["reader", "source"]


@pytest.mark.parametrize("values,limits,reads,reason", [
    ([{"type": "ping"}, {"type": "ping"}, *events()], {"max_events": 2}, 2, "event bound"),
    ([{"type": "ping"}], {}, 2, "ended before message_stop"),
    ([{"type": "ping"}, *events()], {"event_limits": SnapshotLimits(max_bytes=15)}, 1, "oversized"),
])
def test_leading_heartbeats_do_not_bypass_limits_or_replace_start(values, limits, reads, reason):
    client = Native(values)
    stream = MessagesTextStream(client, max_tokens=10, capabilities=CAPABILITIES, **limits).stream(REQUEST)
    with pytest.raises(ResponsesProtocolError, match=reason):
        next(stream)
    assert client.reads == reads and client.closed == ["reader", "source"] and len(client.sent) == 1


def test_disconnect_after_heartbeat_is_not_retried():
    def disconnected():
        yield {"type": "ping"}
        raise ConnectionError("lost before start")

    client = Native(disconnected())
    stream = MessagesTextStream(client, max_tokens=10, capabilities=CAPABILITIES).stream(REQUEST)
    with pytest.raises(ConnectionError, match="lost before start"):
        next(stream)
    assert client.reads == 2 and client.closed == ["reader", "source"] and len(client.sent) == 1


def test_reject_before_client_entry():
    client = Native([])
    for invalid in (True, 0, -1, 1.5, float("inf")):
        with pytest.raises(ValueError):
            MessagesTextStream(client, max_tokens=invalid, capabilities=CAPABILITIES)
    with pytest.raises(UnsupportedCapability):
        MessagesTextStream(client, max_tokens=10, capabilities=ProviderCapabilities(
            streaming=True, function_calls=True))
    adapter = MessagesTextStream(client, max_tokens=10, capabilities=CAPABILITIES)
    with pytest.raises(TypeError, match="capabilities"):
        MessagesTextStream(client, max_tokens=10)
    for override in ({"stream": False}, {"tools": [{"type": "function"}]}, {"tool_choice": "auto"},
                     {"previous_response_id": "old"}, {"tools": ["ignored"]},
                     {"input": [{"type": "function_call_output"}]},
                     {"input": [{"role": "system", "content": "Rule"}]},
                     {"input": [{"role": "user", "content": [{"type": "image"}]}]}):
        with pytest.raises(ValueError):
            list(adapter.stream({**REQUEST, **override}))
    restricted = MessagesTextStream(client, max_tokens=10, capabilities=ProviderCapabilities(
        streaming=True, message_roles={"user"}))
    with pytest.raises(UnsupportedCapability):
        restricted.validate_request({**REQUEST, "input": [{"role": "assistant", "content": "old"}]})
    with pytest.raises(ValueError):
        MessagesTextStream(client, max_tokens=10, capabilities=CAPABILITIES,
                           request_limits=SnapshotLimits(max_bytes=60)).stream(REQUEST)
    assert not client.sent


@pytest.mark.parametrize("position,change", [
    (0, {"message": {"id": " "}}), (0, {"message": {"id": "msg_314", "role": "user"}}),
    (1, {"content_block": {"type": "tool_use", "text": ""}}), (1, {"index": True}),
    (2, {"delta": {"type": "input_json_delta", "text": "partial"}}), (2, {"index": 1}),
    (3, {"message_id": "other"}), (4, {"index": 0}), (6, {"type": "message_stop"}),
    (7, {"delta": {"stop_reason": "tool_use"}}), (7, {"usage": {"output_tokens": -1}}),
    (7, {"stop_reason": "max_tokens"}), (8, {"delta": {"message_id": "other"}}),
    (8, {"id": "other"}), (8, {"stop_reason": "max_tokens"}), (8, {"type": "error"}),
])
def test_invalid_lifecycle_stops_at_first_contradiction(position, change):
    values = events()
    values[position].update(change)
    client = Native(values)
    with pytest.raises(ResponsesProtocolError):
        list(MessagesTextStream(client, max_tokens=10, capabilities=CAPABILITIES).stream(REQUEST))
    assert client.reads == position + 1 and client.closed == ["reader", "source"]


def test_incomplete_and_cancelled_previews_do_not_become_answers():
    for reason in ("max_tokens", "cancel"):
        client = Native(events(reason))
        adapter = MessagesTextStream(client, max_tokens=10, capabilities=CAPABILITIES)
        result = StreamingTurn(adapter, REQUEST, cancellation=lambda: reason == "cancel" and
                               client.reads >= 3).run()
        assert not any(item.event.complete for item in result.output_events)
        if reason == "cancel":
            assert result.status == "cancelled" and client.reads == 3
        else:
            assert result.status == result.terminal_status == "incomplete"
            assert result.raw_evidence[-1]["response"]["incomplete_details"] == {"reason": "max_output_tokens"}
            assert result.raw_evidence[-1]["response"]["output"] == [{
                "id": "msg_314", "type": "message", "role": "assistant", "status": "incomplete",
                "content": [{"type": "output_text", "text": "Current "},
                            {"type": "output_text", "text": "Python 3.14"}]}]
        assert client.closed == ["reader", "source"] and len(client.sent) == 1


def test_native_limits_include_silent_frames_and_utf8_across_blocks():
    for limits, count in [({"event_limits": SnapshotLimits(max_bytes=20)}, 1),
                          ({"max_events": 4}, 4), ({"max_text_bytes": 19}, 6)]:
        values = events()
        values[5]["delta"]["text"] = "3.1\u00e9"
        client = Native(values)
        with pytest.raises(ResponsesProtocolError):
            list(MessagesTextStream(client, max_tokens=10, capabilities=CAPABILITIES,
                                    **limits).stream(REQUEST))
        assert client.reads == count and client.closed == ["reader", "source"]


def test_cleanup_failure_releases_both_owners_without_announcing_completion():
    class BrokenReader(Native):
        def __iter__(self):
            try:
                yield from super().__iter__()
            finally:
                raise OSError("reader cleanup failed")

    client = BrokenReader(events())
    seen = []
    with pytest.raises(OSError, match="reader cleanup failed"):
        for event in MessagesTextStream(client, max_tokens=10,
                                        capabilities=CAPABILITIES).stream(REQUEST):
            seen.append(event["type"])
    assert "response.completed" not in seen
    assert client.closed == ["reader", "source"] and len(client.sent) == 1


def test_block_stop_and_transport_eof_are_not_terminal():
    client = Native(events()[:4])
    adapter = MessagesTextStream(client, max_tokens=10, capabilities=CAPABILITIES)
    result = StreamingTurn(adapter, REQUEST).run()
    assert result.status == "failed" and result.terminal_status is None
    assert result.raw_evidence[-1]["delta"] == "Current "
    assert client.closed == ["reader", "source"]


def test_provider_stop_sequence_and_empty_text_still_reach_terminal_snapshot():
    values = events()
    values[7]["delta"]["stop_sequence"] = "END"
    values[1]["content_block"]["text"] = ""
    values[2]["delta"]["text"] = ""
    client = Native(values)
    result = StreamingTurn(MessagesTextStream(client, max_tokens=10,
                                               capabilities=CAPABILITIES), REQUEST).run()
    assert result.status == "completed" and result.response_id == "msg_314"
    assert result.raw_evidence[-1]["provider_evidence"]["message_delta"]["delta"]["stop_sequence"] == "END"


def installed_host(base, state, broken):
    from contextlib import closing
    import http.client
    import json
    from urllib.parse import urlsplit

    from plaino.authority import Authority, adopt, propose
    from plaino.context import Record, Source, select
    from plaino.context_budget import OptionalEvidence
    from plaino.conversation_context import ConversationBinding, prepare_conversation_context
    from plaino.messages_stream import MessagesTextStream
    from plaino.providers import ProviderCapabilities
    from plaino.session import prepare_conversation_history
    from plaino.store import TurnStore
    from plaino.streaming import iter_sse
    from plaino.streaming_store import DurableStreamingTurnError, DurableStreamingTurnRunner

    class Client:
        def stream(self, request):
            endpoint = urlsplit(base)
            with closing(http.client.HTTPConnection(endpoint.hostname, endpoint.port, timeout=10)) as conn:
                conn.request("POST", endpoint.path + "/messages", json.dumps(request),
                             {"Content-Type": "application/json", "Accept": "text/event-stream"})
                with conn.getresponse() as response:
                    assert response.status == 200 and response.getheader("Content-Type") == "text/event-stream"
                    yield from iter_sse(iter(lambda: response.read1(4096), b""), max_stream_bytes=64000)

    def whole(record):
        return select(record, start=0, end=len(record.text))

    def observe(output):
        if output.event.kind == "assistant" and not output.event.complete:
            with TurnStore(state, read_only=True) as separate:
                assert separate.recover("chat")[-1]["response"] is None
                assert prepare_conversation_history(separate.messages("chat")) == history
            print("preview:", output.event.text, flush=True)

    capabilities = ProviderCapabilities(message_roles={"user", "assistant"}, streaming=True,
                                        instructions=True, usage=True)
    adapter = MessagesTextStream(Client(), max_tokens=128, capabilities=capabilities)
    with TurnStore(state) as store:
        if broken:
            store.create_session("chat")
        runner = DurableStreamingTurnRunner(adapter, store)
        history = prepare_conversation_history(store.messages("chat"))
        if broken:
            try:
                runner.run("chat", "Which version?", model="alias", on_output=observe)
            except DurableStreamingTurnError as error:
                assert error.code == "stream_unknown" and error.stream_result.terminal_status is None
                assert error.stream_result.response_id == "msg_314"
            else:
                raise AssertionError("published without message_stop")
        else:
            initial = Authority("project")
            rule = Record(Source("project", "python", "r2", "user"), "Use Python 3.14")
            decision = Record(Source("project", "decision", "d1", "user"), "Adopt")
            authority = adopt(initial, propose(initial, "python", whole(rule)),
                              decision=whole(decision), current_record=rule)
            old = Record(Source("archive", "python", "r1", "system"), "prefix|Use Python 3.13|tail")
            recent = [whole(Record(Source("chat", f"turn-{index}", "published", item["role"]),
                                   item["content"])) for index, item in enumerate(history)]
            prompt = Record(Source("chat", "draft", "current", "user"), "And now?")
            prepared = prepare_conversation_context(
                ConversationBinding("project", "chat", authority.revision), authority=authority,
                current_input=whole(prompt), recent=recent, model="alias", max_items=10,
                selected=[OptionalEvidence(select(old, start=7, end=22))],
                max_bytes=1000, max_request_bytes=10000)
            adapter.validate_request(prepared.request.payload)
            result = runner.run("chat", prompt.text, model="alias", prepared_context=prepared,
                                authority=authority, on_output=observe)
            print(result.publication["messages"][-1]["content"])

    with TurnStore(state) as reopened:
        if broken:
            assert reopened.messages("chat") == []
            before = reopened.recover("chat")
            try:
                DurableStreamingTurnRunner(adapter, reopened).run("chat", "Successor", model="alias")
            except DurableStreamingTurnError as error:
                assert error.code == "needs_reconciliation"
            else:
                raise AssertionError("successor escaped recovery fence")
            assert reopened.recover("chat") == before
        else:
            first, last = reopened.recover("chat")
            assert first["status"] == last["status"] == "published"
            assert last["response"] == result.publication
            assert prepare_conversation_history(reopened.messages("chat")) == history + [
                {"role": "user", "content": "And now?"},
                {"role": "assistant", "content": "Current Python 3.14"}]


def installed_command(target, script, *args):
    bootstrap = f"""
import runpy, sys
from pathlib import Path
sys.path.insert(0, {str(target)!r})
from plaino.providers import ProviderCapabilities
import plaino.messages_stream as module
assert Path(module.__file__).resolve().is_relative_to(sys.path[0])
assert not Path.cwd().is_relative_to({str(Path(__file__).resolve().parents[1])!r})
"""
    return [sys.executable, "-I", "-S", "-B", "-W", "error", "-c", bootstrap + script, *args]


def cli(target, state, *args):
    command = installed_command(target, "runpy.run_module('plaino.cli', run_name='__main__')",
                                "--state", state.name, *args)
    result = subprocess.run(command, cwd=state.parent, capture_output=True, encoding="utf-8",
                            env={**os.environ, "CHAT_KEY": KEY}, timeout=20)
    assert result.returncode == 0 and not result.stderr, result.stderr
    return result.stdout


def installed_new_chat(base, state, *, limited):
    import json
    from urllib.request import Request, urlopen

    from plaino.messages_stream import MessagesTextStream
    from plaino.store import TurnStore
    from plaino.streaming import iter_sse
    from plaino.streaming_store import DurableStreamingTurnError, DurableStreamingTurnRunner

    pulled = []

    class Client:
        def stream(self, request):
            post = Request(base + "/messages", data=json.dumps(request).encode(),
                           headers={"Content-Type": "application/json", "Accept": "text/event-stream"})
            with urlopen(post, timeout=10) as response:
                assert response.status == 200 and response.getheader("Content-Type") == "text/event-stream"
                chunks = iter(lambda: response.read1(4096), b"")
                for event in iter_sse(chunks, max_stream_bytes=64000):
                    pulled.append(event["type"])
                    yield event

    def observe(output):
        if output.event.kind == "assistant" and not output.event.complete:
            print("preview:", output.event.text, flush=True)

    capabilities = ProviderCapabilities(message_roles={"user", "assistant"}, streaming=True, usage=True)
    adapter = MessagesTextStream(Client(), max_tokens=128, capabilities=capabilities,
                                 max_events=2 if limited else 12)
    with TurnStore(state) as store:
        store.create_session("chat")
        runner = DurableStreamingTurnRunner(adapter, store)
        assert not pulled
        try:
            result = runner.run("chat", "Which version?", model="alias", on_output=observe)
        except DurableStreamingTurnError as error:
            if not limited:
                raise
            assert error.code == "stream_unknown" and error.stream_result.terminal_status is None
            assert pulled == ["ping", "ping"] and error.stream_result.response_id is None
            assert not error.stream_result.raw_evidence and not error.stream_result.output_events
        else:
            assert not limited and len(pulled) == 12
            print(result.publication["messages"][-1]["content"])

    with TurnStore(state) as reopened:
        before = reopened.recover("chat")
        if limited:
            assert reopened.messages("chat") == []
            try:
                DurableStreamingTurnRunner(adapter, reopened).run("chat", "Successor", model="alias")
            except DurableStreamingTurnError as error:
                assert error.code == "needs_reconciliation"
            else:
                raise AssertionError("successor escaped recovery fence")
            assert reopened.recover("chat") == before and pulled == ["ping", "ping"]
        else:
            turn, = before
            assert turn["status"] == "published" and turn["response"] == result.publication


def frames(values):
    return b"".join(f"event: {value['type']}\ndata: {json.dumps(value)}\n\n".encode() for value in values)


def exchange(target, state, peer, *, broken=False, heartbeats=False, fresh=False):
    base, posts, replies = peer
    preview = threading.Event()
    values = events()
    if broken:
        values.pop()
    prefix = values[:3]
    if heartbeats:
        prefix.insert(2, {"type": "ping"})
        prefix[:0] = [{"type": "ping"}, {"type": "ping"}]
    replies.append(sse_reply((frames(prefix), frames(values[3:])), before_terminal=preview))
    if fresh:
        script = inspect.getsource(installed_new_chat) + (
            f"\ninstalled_new_chat({base!r}, {state.name!r}, limited=False)")
    else:
        script = inspect.getsource(installed_host) + f"\ninstalled_host({base!r}, {state.name!r}, {broken})"
    lines = []

    def listen():
        for line in process.stdout:
            lines.append(line)
            if line == "preview: Current \n":
                preview.set()

    with subprocess.Popen(installed_command(target, script), cwd=state.parent, encoding="utf-8",
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE) as process:
        listener = threading.Thread(target=listen)
        listener.start()
        try:
            process.wait(timeout=25)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=5)
            listener.join(timeout=5)
        errors = process.stderr.read()
        assert process.returncode == 0 and not errors, errors
        assert not listener.is_alive() and preview.is_set()
    assert lines[:3] == ["preview: Current \n", "preview: Python \n", "preview: 3.14\n"]
    assert lines[3:] == ([] if broken else ["Current Python 3.14\n"])
    print("".join(lines), end="")
    native, = [post for post in posts if post["path"] == "/v1/messages"]
    return native["body"]


def test_installed_cli_to_messages_stream(tmp_path, installed_cli, provider):
    _, target = installed_cli
    state = tmp_path / "messages.sqlite"
    base, posts, replies = provider
    replies.append(completed("Previously 3.13"))
    assert cli(target, state, "--model", "first", "--base-url", base, "--api-key-env", "CHAT_KEY",
               "--instructions", "Old rule", "Previous version?") == "Previously 3.13\n"
    native = exchange(target, state, provider)
    assert [post["path"] for post in posts] == ["/v1/responses", "/v1/messages"]
    envelope = ('{"kind":"evidence","source":{"scope":"archive","key":"python",'
                '"revision":"r1","role":"system"},"start":7,"end":22,"text":"Use Python 3.13"}')
    assert native == {"model": "alias", "stream": True, "max_tokens": 128, "system": "Use Python 3.14",
                      "messages": [
                          {"role": "user", "content": [{"type": "text", "text": envelope}]},
                          {"role": "user", "content": [{"type": "text", "text": "Previous version?"}]},
                          {"role": "assistant", "content": [{"type": "text", "text": "Previously 3.13"}]},
                          {"role": "user", "content": [{"type": "text", "text": "And now?"}]}]}
    with closing(sqlite3.connect(state)) as db:
        assert db.execute("SELECT count(*) FROM turns WHERE session_id='chat' "
                          "AND response_json IS NOT NULL").fetchone() == (2,)
        proposal, publication = db.execute(
            "SELECT request_json,response_json FROM turns WHERE session_id='chat' ORDER BY rowid DESC LIMIT 1"
        ).fetchone()
    response, = json.loads(publication)["responses"]
    assert (response["id"], response["model"]) == ("msg_314", "reported-314")
    context = json.loads(proposal)["context"]
    assert context["origins"] == ["governing", "selected", "recent", "recent", "current_input"]
    assert context["request"]["input"][0]["content"] == [{"type": "input_text", "text": envelope}]
    assert context["provenance"][1] == {
        "item_index": 1, "kind": "evidence", "source": json.loads(envelope)["source"], "start": 7,
        "end": 22, "request_path": ["input", 0, "content", 0, "text"], "request_start": 0,
        "request_end": len(envelope)}


def test_installed_messages_eof_fences_reopen(tmp_path, installed_cli, provider):
    _, target = installed_cli
    state = tmp_path / "broken.sqlite"
    native = exchange(target, state, provider, broken=True)
    assert native["messages"] == [{"role": "user", "content": [{"type": "text", "text": "Which version?"}]}]
    status = cli(target, state, "--state-status", "--durable-stream")
    turn, = json.loads(status)["turns"]
    assert turn["status"] == "needs_reconciliation"
    print(turn["status"])
    blocked = subprocess.run(installed_command(
        target, "runpy.run_module('plaino.cli', run_name='__main__')", "--state", state.name,
        "--durable-stream", "--model", "alias", "--base-url", provider[0],
        "--api-key-env", "CHAT_KEY", "Do not replay the original question"), cwd=state.parent,
        capture_output=True, encoding="utf-8", env={**os.environ, "CHAT_KEY": KEY}, timeout=20)
    assert blocked.returncode == 1 and blocked.stdout == "" and "needs_reconciliation" in blocked.stderr
    assert [post["path"] for post in provider[1]] == ["/v1/messages"]
    with closing(sqlite3.connect(state)) as db:
        assert db.execute("SELECT count(*) FROM turns WHERE session_id='chat' "
                          "AND response_json IS NULL").fetchone() == (1,)
        assert db.execute("SELECT count(*) FROM messages").fetchone() == (0,)
        request, = db.execute("SELECT request_json FROM turns WHERE session_id='chat'").fetchone()
        assert "Which version?" in request


def test_installed_reopened_chat_accepts_leading_pings(tmp_path, installed_cli, provider):
    _, target = installed_cli
    state = tmp_path / "messages-ping.sqlite"
    base, posts, replies = provider
    replies.append(completed("Previously 3.13"))
    assert cli(target, state, "--model", "first", "--base-url", base, "--api-key-env", "CHAT_KEY",
               "--instructions", "Old rule", "Previous version?") == "Previously 3.13\n"
    native = exchange(target, state, provider, heartbeats=True)
    assert [post["path"] for post in posts] == ["/v1/responses", "/v1/messages"]
    assert native["system"] == "Use Python 3.14" and native["stream"] is True
    assert native["model"] == "alias" and native["max_tokens"] == 128
    envelope = ('{"kind":"evidence","source":{"scope":"archive","key":"python",'
                '"revision":"r1","role":"system"},"start":7,"end":22,"text":"Use Python 3.13"}')
    assert native["messages"] == [
        {"role": role, "content": [{"type": "text", "text": text}]}
        for role, text in [("user", envelope), ("user", "Previous version?"),
                           ("assistant", "Previously 3.13"), ("user", "And now?")]]
    with closing(sqlite3.connect(state)) as db:
        assert db.execute("SELECT count(*) FROM effects WHERE result_json IS NULL").fetchone() == (0,)
        assert db.execute("SELECT count(*) FROM events WHERE kind='published'").fetchone() == (2,)
        first, last = db.execute("SELECT request_json,response_json FROM turns WHERE session_id='chat' "
                                 "ORDER BY rowid").fetchall()
    assert first[1] is not None
    request, publication = map(json.loads, last)
    response, = publication["responses"]
    assert (response["id"], response["model"]) == ("msg_314", "reported-314")
    assert response["usage"] == {"input_tokens": 12, "output_tokens": 5, "cache_read_input_tokens": 3,
                                 "input_tokens_details": {"cached_tokens": 3}}
    assert request["request"]["instructions"] == "Use Python 3.14"
    context = request["context"]
    assert context["origins"] == ["governing", "selected", "recent", "recent", "current_input"]
    assert context["request"]["input"][0]["content"] == [{"type": "input_text", "text": envelope}]
    assert context["provenance"][1] == {
        "item_index": 1, "kind": "evidence", "source": json.loads(envelope)["source"], "start": 7,
        "end": 22, "request_path": ["input", 0, "content", 0, "text"], "request_start": 0,
        "request_end": len(envelope)}


def test_installed_fresh_chat_accepts_leading_pings(tmp_path, installed_cli, provider):
    _, target = installed_cli
    state = tmp_path / "fresh.sqlite"
    native = exchange(target, state, provider, heartbeats=True, fresh=True)
    assert native["messages"] == [{"role": "user", "content": [{"type": "text", "text": "Which version?"}]}]
    turn, = json.loads(cli(target, state, "--state-status", "--durable-stream"))["turns"]
    assert turn["status"] == "published"
    assert [post["path"] for post in provider[1]] == ["/v1/messages"]


def test_installed_ping_limit_fences_new_chat(tmp_path, installed_cli, provider):
    _, target = installed_cli
    state = tmp_path / "messages-ping-limit.sqlite"
    base, posts, replies = provider
    replies.append(sse_reply(frames([{"type": "ping"}, {"type": "ping"}, *events()])))
    script = inspect.getsource(installed_new_chat) + (
        f"\ninstalled_new_chat({base!r}, {state.name!r}, limited=True)")
    run = subprocess.run(installed_command(target, script), cwd=tmp_path, capture_output=True,
                         encoding="utf-8", timeout=20)
    assert run.returncode == 0 and run.stdout == run.stderr == "", run.stderr
    post, = posts
    assert post["path"] == "/v1/messages"
    assert post["body"]["messages"] == [{"role": "user", "content": [{"type": "text", "text": "Which version?"}]}]
    inspect_args = ("--state-status", "--durable-stream", "--base-url", base, "--api-key-env", "CHAT_KEY")
    status = cli(target, state, *inspect_args)
    turn, = json.loads(status)["turns"]
    assert turn["status"] == "needs_reconciliation"
    print(turn["status"])
    blocked = subprocess.run(installed_command(
        target, "runpy.run_module('plaino.cli', run_name='__main__')", "--state", state.name,
        "--durable-stream", "--model", "alias", "--base-url", base,
        "--api-key-env", "CHAT_KEY", "Successor"), cwd=tmp_path,
        capture_output=True, encoding="utf-8", env={**os.environ, "CHAT_KEY": KEY}, timeout=20)
    assert blocked.returncode == 1 and blocked.stdout == "" and "needs_reconciliation" in blocked.stderr
    assert cli(target, state, *inspect_args) == status
    assert [post["path"] for post in posts] == ["/v1/messages"]
    with closing(sqlite3.connect(state)) as db:
        assert db.execute("SELECT count(*) FROM messages").fetchone() == (0,)
        assert db.execute("SELECT count(*) FROM events WHERE kind='published'").fetchone() == (0,)
        assert db.execute("SELECT response_json FROM turns WHERE session_id='chat'").fetchall() == [(None,)]
        unknown = db.execute("SELECT effect_id, tool_call_json FROM effects WHERE result_json IS NULL "
                             "ORDER BY rowid").fetchall()
        evidence, = db.execute("SELECT tool_call_json FROM effects "
                               "WHERE json_extract(tool_call_json,'$.type')='stream_evidence'").fetchone()
    assert {effect["effect_id"] for effect in turn["effects"] if effect["status"] == "unknown"} == {
        identity for identity, _ in unknown}
    model, fence = [json.loads(call) for _, call in unknown]
    assert model["type"] == "model_request" and fence["type"] == "stream_publication"
    assert fence["arguments"]["model_effect_id"] == unknown[0][0]
    assert all("response_id" not in effect for effect in turn["effects"])
    observation = json.loads(evidence)["arguments"]["observation"]
    assert observation["response_id"] is None and observation["output_events"] == []


def installed_messages_cli():
    from contextlib import closing
    import http.client
    import json
    from urllib.parse import urlsplit

    from plaino.cli import main
    from plaino.messages_stream import MessagesTextStream
    from plaino.providers import ProviderCapabilities
    from plaino.session import TurnRunner
    from plaino.store import TurnStore
    from plaino.streaming import iter_sse
    from plaino.tools import ToolRegistry

    class Client:
        def __init__(self, *, base_url, api_key, timeout):
            self.endpoint = urlsplit(base_url)
            self.timeout = timeout

        def stream(self, request):
            body = json.dumps(request).encode("utf-8")
            assert len(body) <= 64000
            with closing(http.client.HTTPConnection(
                    self.endpoint.hostname, self.endpoint.port, timeout=self.timeout)) as connection:
                connection.request("POST", self.endpoint.path + "/messages", body,
                                   {"Content-Type": "application/json", "Accept": "text/event-stream"})
                with connection.getresponse() as response:
                    assert response.status == 200
                    assert response.getheader("Content-Type") == "text/event-stream"
                    yield from iter_sse(iter(lambda: response.read1(4096), b""), max_stream_bytes=64000)

    def adapter(**options):
        capabilities = ProviderCapabilities(message_roles={"user", "assistant"}, instructions=True,
                                            streaming=True, usage=True)
        return MessagesTextStream(Client(**options), max_tokens=1, capabilities=capabilities,
                                  max_events=3)

    def components(state_enabled):
        assert state_enabled
        return adapter, ToolRegistry, TurnRunner, TurnStore

    return main(components=components)


def run_installed(target, directory, script, *args):
    result = subprocess.run(installed_command(target, script, *args), cwd=directory,
                            input="", capture_output=True, encoding="utf-8", timeout=20,
                            env={**os.environ, "CHAT_KEY": KEY})
    assert KEY not in result.stdout + result.stderr
    print(result.stdout, end="")
    print(result.stderr, end="", file=sys.stderr)
    return result


@pytest.fixture
def textless_cli(tmp_path, installed_cli, provider):
    _, target = installed_cli
    state = tmp_path / "textless.sqlite"
    setup = inspect.getsource(adopt_cli_rule) + """
from plaino.context import Record, Source
from plaino.evidence_store import EvidenceStore
adopt_cli_rule('rules.sqlite', 'Use Python 3.13')
EvidenceStore('originals.sqlite', allowed_scopes=['archive']).archive([
    Record(Source('archive', 'python', 'r1', 'system'), 'prefix|Use Python 3.13|tail')])
"""
    prepared = run_installed(target, tmp_path, setup)
    assert (prepared.returncode, prepared.stdout, prepared.stderr) == (0, "", "")

    def run(*args, native=False, session="release"):
        script = (inspect.getsource(installed_messages_cli) + "\nraise SystemExit(installed_messages_cli())"
                  if native else "runpy.run_module('plaino.cli', run_name='__main__')")
        return run_installed(target, tmp_path, script, "--state", state.name,
                             "--session-id", session, "--model", "alias", "--base-url", provider[0],
                             "--api-key-env", "CHAT_KEY", "--timeout", "5", *args)

    return target, state, run


QUOTE = ('{"kind":"evidence","source":{"scope":"archive","key":"python",'
         '"revision":"r1","role":"system"},"start":7,"end":22,"text":"Use Python 3.13"}')


def begin_textless_cutoff(textless_cli, provider, *, reopened=False, failure=None):
    target, state, run = textless_cli
    _, posts, replies = provider
    pin = {"scope": "archive", "key": "python", "revision": "r1", "role": "system",
           "start": 7, "end": 22}
    options = ["--durable-stream", "--governing-state", "rules.sqlite", "--project-scope", "catalogue",
               "--evidence-archive", "originals.sqlite", "--evidence-scope", "archive",
               "--archive-evidence", json.dumps(pin)]
    history = []
    if reopened:
        replies.append(sse_reply(sse_wire(stream_events("Previously 3.13"))))
        previous = run(*options, "Previous version?")
        assert (previous.returncode, previous.stdout, previous.stderr) == (0, "Previously 3.13\n", "")
        assert posts[0]["path"] == "/v1/responses"
        assert posts[0]["body"]["instructions"] == "Use Python 3.13"
        history = [("user", "Previous version?"), ("assistant", "Previously 3.13")]
    changed = run_installed(target, state.parent, inspect.getsource(adopt_cli_rule) +
                            "\nadopt_cli_rule('rules.sqlite', 'Use Python 3.14')")
    assert (changed.returncode, changed.stdout, changed.stderr) == (0, "", "")
    values = textless_events("end_turn" if failure == "end_turn" else "max_tokens")
    if failure == "missing_stop":
        values.pop()
    elif failure == "foreign_stop":
        values[-1]["message_id"] = "foreign"
    replies.append(sse_reply(frames(values)))
    stopped = run(*options, "And now?", native=True)
    assert (stopped.returncode, stopped.stdout) == (1, "")
    assert "No automatic retry" in stopped.stderr
    native, = [post for post in posts if post["path"] == "/v1/messages"]
    expected = [("user", QUOTE), *history, ("user", "And now?")]
    assert native["body"] == {
        "model": "alias", "stream": True, "max_tokens": 1, "system": "Use Python 3.14",
        "messages": [{"role": role, "content": [{"type": "text", "text": text}]}
                     for role, text in expected]}
    assert len(posts) == int(reopened) + 1

    with closing(sqlite3.connect(state)) as db:
        turn_id, request, response = db.execute(
            "SELECT turn_id,request_json,response_json FROM turns ORDER BY rowid DESC LIMIT 1").fetchone()
        effects = db.execute("SELECT effect_id,tool_call_json,result_json FROM effects "
                             "WHERE turn_id=? ORDER BY rowid", (turn_id,)).fetchall()
        assert db.execute("SELECT count(*) FROM events WHERE kind='published'").fetchone() == (int(reopened),)
        assert db.execute("SELECT count(*) FROM messages").fetchone() == (int(reopened),)
    assert response is None and len(effects) == 3
    model, publication, diagnostic = effects
    assert [json.loads(row[1])["type"] for row in effects] == [
        "model_request", "stream_publication", "stream_evidence"]
    assert model[2] is publication[2] is None and diagnostic[2] is not None
    arguments = json.loads(diagnostic[1])["arguments"]
    assert arguments["model_effect_id"] == model[0]
    observation = arguments["observation"]
    assert observation["response_id"] == "msg_limit"
    assert observation["terminal_status"] == (None if failure else "incomplete")
    assert observation["status"] == ("failed" if failure else "incomplete")
    assert len(json.dumps(observation).encode("utf-8")) < 64000
    raw = observation["raw_evidence"]
    assert raw[0]["response"] == {
        "id": "msg_limit", "model": "reported-limit", "status": "in_progress"}
    if failure:
        assert [event["type"] for event in raw] == ["response.created"]
    else:
        assert [event["type"] for event in raw] == ["response.created", "response.incomplete"]
        assert raw[-1]["response"] == {
            "id": "msg_limit", "model": "reported-limit", "status": "incomplete", "output": [],
            "incomplete_details": {"reason": "max_output_tokens"},
            "usage": {"input_tokens": 17, "output_tokens": 0}}
        assert raw[-1]["provider_evidence"] == {"message_delta": values[1], "message_stop": values[2]}
        assert observation["telemetry"]["usage"]["input_tokens"] == 17
        assert observation["telemetry"]["usage"]["output_tokens"] == 0
    proposal = json.loads(request)
    context = proposal["context"]
    assert context["binding"] == {"project_scope": "catalogue", "session_scope": "release",
                                   "authority_revision": 2}
    assert context["origins"] == ["governing", "selected", *(["recent"] * len(history)), "current_input"]
    assert context["provenance"][1] == {
        "item_index": 1, "kind": "evidence", "source": json.loads(QUOTE)["source"],
        "start": 7, "end": 22, "request_path": ["input", 0, "content", 0, "text"],
        "request_start": 0, "request_end": len(QUOTE)}
    assert context["request"]["input"][0] == {
        "role": "user", "content": [{"type": "input_text", "text": QUOTE}]}

    before = saved_state_snapshot(state)
    inspected = run("--state-status", "--durable-stream")
    assert (inspected.returncode, inspected.stderr) == (0, "")
    turn = json.loads(inspected.stdout)["turns"][-1]
    assert turn["turn_id"] == turn_id and turn["status"] == "needs_reconciliation"
    assert [effect["effect_id"] for effect in turn["effects"]] == [row[0] for row in effects]
    assert [effect["status"] for effect in turn["effects"]] == ["unknown", "unknown", "observed"]
    assert turn["effects"][-1]["response_id"] == "msg_limit"
    exported = run("--export-transcript", "cutoff.jsonl")
    assert (exported.returncode, exported.stderr) == (0, "")
    transcript = (state.parent / "cutoff.jsonl").read_text(encoding="utf-8")
    assert "response.created" in transcript
    assert ("response.incomplete" in transcript) == (failure is None)
    blocked = run(*options, "Do not send")
    assert (blocked.returncode, blocked.stdout) == (1, "")
    assert "needs_reconciliation" in blocked.stderr and "no work sent" in blocked.stderr
    assert saved_state_snapshot(state) == before and len(posts) == int(reopened) + 1
    receipt = {
        "session_id": "release", "turn_id": turn_id, "effect_ids": [model[0], publication[0]],
        "provider": {"status": "incomplete", "response_id": "msg_limit", "readback_id": diagnostic[0]},
        "publication": {"status": "not_published"},
        "authority": {"actor": "local-operator", "decision": "allow_new_turn"},
    }
    return options, history, receipt, before


@pytest.mark.parametrize("reopened", [False, True], ids=["fresh", "reopened"])
def test_installed_textless_cutoff_reconciliation(textless_cli, provider, reopened):
    _, state, run = textless_cli
    options, history, receipt, before = begin_textless_cutoff(textless_cli, provider, reopened=reopened)
    path = state.parent / "readback.json"
    wrong = {**receipt, "provider": {**receipt["provider"], "response_id": "another-response"}}
    path.write_text(json.dumps(wrong), encoding="utf-8")
    rejected = run("--reconcile-turn", receipt["turn_id"], "--reconciliation", path.name)
    assert (rejected.returncode, rejected.stdout) == (1, "")
    assert "reconciliation rejected" in rejected.stderr
    assert saved_state_snapshot(state) == before
    path.write_text(json.dumps(receipt), encoding="utf-8")
    accepted = run("--reconcile-turn", receipt["turn_id"], "--reconciliation", path.name)
    assert (accepted.returncode, accepted.stderr) == (0, "")
    settled = json.loads(accepted.stdout)["turns"][-1]
    assert settled["turn_id"] == receipt["turn_id"] and settled["status"] == "reconciled"
    assert [effect["effect_id"] for effect in settled["effects"][:2]] == receipt["effect_ids"]
    assert all(effect["status"] == "observed" for effect in settled["effects"])
    assert len(provider[1]) == int(reopened) + 1
    with closing(sqlite3.connect(state)) as db:
        assert db.execute("SELECT count(*) FROM effects WHERE result_json IS NULL").fetchone() == (0,)
        assert db.execute("SELECT response_json FROM turns WHERE turn_id=?", (receipt["turn_id"],)
                          ).fetchone() == (None,)
        assert db.execute("SELECT count(*) FROM messages").fetchone() == (int(reopened),)
        assert db.execute("SELECT count(*) FROM events WHERE kind='published'").fetchone() == (int(reopened),)
        for effect_id in receipt["effect_ids"]:
            assert db.execute("SELECT result_json FROM effects WHERE effect_id=?", (effect_id,)
                              ).fetchone()[0] is not None
    provider[2].append(sse_reply(sse_wire(stream_events("Current Python 3.14."))))
    deliberate = run(*options, "Still current?")
    assert (deliberate.returncode, deliberate.stdout, deliberate.stderr) == (0, "Current Python 3.14.\n", "")
    posted = provider[1][-1]
    assert posted["path"] == "/v1/responses"
    assert posted["body"]["instructions"] == "Use Python 3.14"
    assert posted["body"]["input"] == [
        {"role": role, "content": [{"type": "input_text", "text": text}]}
        for role, text in [("user", QUOTE), *history, ("user", "Still current?")]]
    assert [post["path"] for post in provider[1]] == [
        *(["/v1/responses"] if reopened else []), "/v1/messages", "/v1/responses"]
    with closing(sqlite3.connect(state)) as db:
        assert db.execute("SELECT count(*) FROM effects WHERE result_json IS NULL").fetchone() == (0,)
        assert db.execute("SELECT count(*) FROM events WHERE kind='published'").fetchone() == (int(reopened) + 1,)
        assert db.execute("SELECT count(*) FROM effects WHERE json_extract(tool_call_json,'$.type')"
                          "='stream_evidence' AND json_extract(tool_call_json,"
                          "'$.arguments.observation.terminal_status')='incomplete'").fetchone() == (1,)
        assert db.execute("SELECT count(*) FROM turns WHERE response_json IS NOT NULL AND turn_id IN "
                          "(SELECT turn_id FROM effects WHERE json_extract(tool_call_json,'$.type')"
                          "='stream_evidence')").fetchone() == (0,)
        rows = db.execute("SELECT role,content FROM messages ORDER BY rowid").fetchall()
    assert all(role == "assistant" for role, content in rows)
    assert [message for role, content in rows for message in json.loads(content)["messages"]] == [
        {"role": role, "content": text} for role, text in [*history,
            ("user", "Still current?"), ("assistant", "Current Python 3.14.")]]


@pytest.mark.parametrize("failure", ["missing_stop", "foreign_stop", "end_turn"])
def test_installed_unconfirmed_textless_stop_stays_unknown(textless_cli, provider, failure):
    _, state, run = textless_cli
    _, _, receipt, before = begin_textless_cutoff(textless_cli, provider, failure=failure)
    path = state.parent / "unconfirmed.json"
    path.write_text(json.dumps(receipt), encoding="utf-8")
    rejected = run("--reconcile-turn", receipt["turn_id"], "--reconciliation", path.name)
    assert (rejected.returncode, rejected.stdout) == (1, "")
    assert "reconciliation rejected" in rejected.stderr
    assert saved_state_snapshot(state) == before and len(provider[1]) == 1
    provider[2].append(completed("Safe answer."))
    safe = run("Independent question?", session="safe")
    assert (safe.returncode, safe.stdout, safe.stderr) == (0, "Safe answer.\n", "")
    assert [post["path"] for post in provider[1]] == ["/v1/messages", "/v1/responses"]
    assert provider[1][-1]["body"]["input"] == [{"role": "user", "content": "Independent question?"}]
    inspected = run("--state-status", "--durable-stream")
    assert (inspected.returncode, inspected.stderr) == (0, "")
    turn, = json.loads(inspected.stdout)["turns"]
    assert turn["status"] == "needs_reconciliation"
    assert [effect["effect_id"] for effect in turn["effects"][:2]] == receipt["effect_ids"]
    assert [effect["status"] for effect in turn["effects"]] == ["unknown", "unknown", "observed"]
    with closing(sqlite3.connect(state)) as db:
        assert db.execute("SELECT effect_id FROM effects WHERE result_json IS NULL ORDER BY rowid"
                          ).fetchall() == [(effect_id,) for effect_id in receipt["effect_ids"]]
        assert db.execute("SELECT count(*) FROM turns WHERE session_id='release' "
                          "AND response_json IS NOT NULL").fetchone() == (0,)
        assert db.execute("SELECT count(*) FROM effects WHERE json_extract(tool_call_json,'$.type')"
                          "='stream_evidence' AND json_extract(tool_call_json,"
                          "'$.arguments.observation.terminal_status')='incomplete'").fetchone() == (0,)
        assert db.execute("SELECT count(*) FROM events WHERE session_id='safe' AND kind='published'"
                          ).fetchone() == (1,)
        assert db.execute("SELECT * FROM effects WHERE turn_id=? ORDER BY rowid", (receipt["turn_id"],)
                          ).fetchall() == before[1]["effects"]
        assert db.execute("SELECT * FROM turns WHERE turn_id=?", (receipt["turn_id"],)
                          ).fetchall() == before[1]["turns"]
