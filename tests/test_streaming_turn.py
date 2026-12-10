"""Behavioral checks for the closeable streamed-turn composition."""

import copy
import json
from contextlib import contextmanager
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import count
from pathlib import Path
import subprocess
import sys
import threading
import traceback

import pytest

from plaino.streaming_turn import (
    StreamingTurn, StreamingTurnLimits, compose_streamed_turn,
)


def created():
    return {"type": "response.created", "response": {
        "id": "resp-1", "status": "in_progress",
    }}


def delta(text="Hello"):
    return {"type": "response.output_text.delta", "item_id": "msg-1",
            "output_index": 0, "content_index": 0, "delta": text}


def completed(text="Hello"):
    return {"type": "response.completed", "response": {
        "id": "resp-1", "status": "completed", "output": [{
            "id": "msg-1", "type": "message", "role": "assistant",
            "status": "completed", "content": [{"type": "output_text", "text": text}],
        }], "usage": {"input_tokens": 7, "output_tokens": 2,
                         "input_tokens_details": {"cached_tokens": 3}},
    }}


class ProviderStream:
    def __init__(self, events, *, error=None):
        self.events = list(events)
        self.error = error
        self.index = 0
        self.closed = False
        self.close_count = 0
        self.pull_count = 0

    def __iter__(self):
        return self

    def __next__(self):
        self.pull_count += 1
        if self.index == len(self.events):
            if self.error is not None:
                error, self.error = self.error, None
                raise error
            raise StopIteration
        event = self.events[self.index]
        self.index += 1
        return event

    def close(self):
        self.closed = True
        self.close_count += 1


class Client:
    """Record stream construction eagerly, separately from iterator pulls."""

    def __init__(self, stream):
        self.stream_object = stream
        self.payloads = []
        self.stream_constructions = 0

    def stream(self, payload):
        self.stream_constructions += 1
        self.payloads.append(payload)
        return self.stream_object


def collector():
    return iter([10.0, 10.25, 10.5, 10.75, 11.0, 11.25]).__next__


@pytest.mark.parametrize("field", ["response_id", "origin", "turn"])
@pytest.mark.parametrize("surrogate", ["\ud800", "\udfff", "\ud83d\ude80"],
                         ids=["lone-high", "lone-low", "adjacent-pair"])
@pytest.mark.parametrize("active_exception", [False, True], ids=["fresh", "handling-error"])
def test_constructor_labels_reject_before_clock_stream_or_close_result(
    field, surrogate, active_exception, capsys, caplog,
):
    private_label = "fake-private-label-marker"
    private_payload = "fake-private-payload-marker"
    labels = {field: private_label + surrogate}
    payload = {"model": "m", "input": [{"role": "user", "content": private_payload}]}
    original = copy.deepcopy(payload)
    original_input = payload["input"]
    stream = ProviderStream([completed()])
    client = Client(stream)
    clock_samples, constructed, results = [], [], []

    def clock():
        clock_samples.append(0.0)
        return 0.0

    def construct_and_close():
        constructed.append(StreamingTurn(client, payload, clock=clock, **labels))
        # No event adaptation: even immediate close must not publish this ID.
        results.append(constructed[-1].close())

    with pytest.raises(ValueError) as caught:
        if active_exception:
            try:
                raise RuntimeError(private_payload)
            except RuntimeError:
                construct_and_close()
        else:
            construct_and_close()
    assert str(caught.value) == f"{field} must contain only Unicode scalar values"
    assert caught.value.__cause__ is None
    if not active_exception:
        assert caught.value.__context__ is None
    assert client.stream_constructions == 0
    assert stream.pull_count == 0
    assert stream.close_count == 0
    assert clock_samples == []
    assert client.payloads == []
    assert constructed == []
    assert results == []
    assert payload == original
    assert payload["input"] is original_input
    diagnostic = "".join(traceback.format_exception(caught.value))
    captured = capsys.readouterr()
    for private in (private_label, private_payload):
        assert private not in diagnostic
        assert private not in captured.out + captured.err + caplog.text
    assert captured == ("", "")
    assert caplog.text == ""


@pytest.mark.parametrize("field", ["response_id", "origin", "turn"])
@pytest.mark.parametrize("value", ["", "x" * 513, 7, False, b"label"],
                         ids=["empty", "too-long", "integer", "bool", "bytes"])
def test_constructor_label_type_and_length_rules_remain(field, value):
    stream = ProviderStream([])
    client = Client(stream)
    with pytest.raises(ValueError) as caught:
        try:
            raise RuntimeError("fake-private-payload-marker")
        except RuntimeError:
            StreamingTurn(client, {"model": "m", "input": "x"}, **{field: value})
    assert str(caught.value) == f"{field} must be a nonempty string of at most 512 characters"
    assert client.stream_constructions == stream.pull_count == stream.close_count == 0
    assert "fake-private-payload-marker" not in "".join(traceback.format_exception(caught.value))


def test_constructor_origin_cannot_be_none():
    client = Client(ProviderStream([]))
    with pytest.raises(ValueError, match="^origin must be a nonempty string of at most 512 characters$"):
        StreamingTurn(client, {"model": "m", "input": "x"}, origin=None)
    assert client.stream_constructions == 0


@pytest.mark.parametrize("label", [None, "\U0001f680", "e\u0301", r"\ud800\udfff", "x" * 512],
                         ids=["optional-none", "supplementary", "combining", "literal-escape", "max-length"])
def test_admitted_labels_close_without_adaptation_and_encode_result(label):
    stream = ProviderStream([created(), completed()])
    client = Client(stream)
    turn = StreamingTurn(client, {"model": "m", "input": "x"},
                         response_id=label, origin=label or "responses", turn=label,
                         clock=iter([0.0, 1.0]).__next__)
    assert turn.result is None
    result = turn.close()
    assert result.status == result.telemetry["status"] == "cancelled"
    assert result.terminal_status is None
    assert result.response_id == label
    assert result.raw_evidence == ()
    assert result.output_events == ()
    assert result.error == "cancelled"
    assert result.cleanup_error is None
    assert turn.close() is turn.run() is turn.result is result
    assert client.stream_constructions == 1
    assert stream.close_count == 1
    assert stream.pull_count == 0
    encoded = json.dumps(asdict(result), ensure_ascii=False, allow_nan=False).encode("utf-8", "strict")
    assert json.loads(encoded)["response_id"] == label


@pytest.mark.parametrize("response_id,origin,turn_label", [
    ("\U0001f680", "source-\U0001f30d", "turn-\U0001f680"),
    ("e\u0301", "source-e\u0301", "turn-a\u0308"),
    (r"\ud800\udfff", r"source-\ud800", r"turn-\udfff"),
    ("r" * 512, "o" * 512, "t" * 512),
], ids=["supplementary", "combining", "literal-escape", "max-length"])
def test_admitted_labels_preserve_completed_identity_provenance_and_raw_events(
    response_id, origin, turn_label,
):
    events = [created(), delta("Preview"), completed("Answer")]
    events[0]["response"]["id"] = response_id
    events[2]["response"]["id"] = response_id
    original = copy.deepcopy(events)
    stream = ProviderStream(events)
    client = Client(stream)
    turn = StreamingTurn(client, {"model": "m", "input": "x"},
                         response_id=response_id, origin=origin, turn=turn_label, clock=collector())
    result = turn.run()
    assert result.status == result.terminal_status == "completed"
    assert result.response_id == response_id
    assert [item.response_id for item in result.output_events] == [response_id] * 5
    assert [item.event.reference.origin for item in result.output_events] == [origin] * 5
    assert [item.event.reference.turn for item in result.output_events] == [turn_label] * 5
    assert [item.input_index for item in result.output_events] == [0, 1, 2, 2, 2]
    assert [item.event.reference.source for item in result.output_events] == [
        "events/0", "events/1", "events/2", "events/2/response/output/0",
        "events/2/response/output/0/content/0",
    ]
    assert result.raw_evidence == tuple(original)
    assert events == original
    assert turn.close() is turn.run() is result
    assert client.stream_constructions == stream.close_count == 1
    assert stream.pull_count == 3
    json.dumps(asdict(result), ensure_ascii=False, allow_nan=False).encode("utf-8", "strict")


def test_arrival_order_provenance_tool_unknown_usage_and_terminal_are_retained():
    tool = {"type": "response.function_call_arguments.delta", "item_id": "call-1",
            "call_id": "tool-1", "output_index": 1, "delta": '{"path":"a.txt"}'}
    unknown = {"type": "provider.future_usage", "usage": {"output_tokens": 99}}
    stream = ProviderStream([created(), delta("Hi"), tool, unknown, completed("Hi")])
    client = Client(stream)
    result = compose_streamed_turn(client, {"model": "m", "input": "question"},
                                   clock=collector())

    assert result.status == result.terminal_status == "completed"
    assert [event["type"] for event in result.raw_evidence] == [
        item["type"] for item in [created(), delta("Hi"), tool, unknown, completed("Hi")]
    ]
    assert [event.input_index for event in result.output_events] == sorted(
        event.input_index for event in result.output_events
    )
    assert any(event.event.kind == "tool_proposal" for event in result.output_events)
    assert any(event.event.kind == "metadata" and event.event_type == "provider.future_usage"
               for event in result.output_events)
    assert result.output_events[-1].event.complete is True
    assert result.telemetry["usage"] == {
        "input_tokens": 7, "output_tokens": 2, "cached_tokens": 3,
    }
    assert result.telemetry["time_to_first_event_seconds"] == 0.25
    assert result.telemetry["time_to_first_text_seconds"] == 0.5
    assert result.telemetry["total_latency_seconds"] == 1.25
    assert stream.closed is True
    assert json.loads(json.dumps(result.telemetry, allow_nan=False)) == result.telemetry


def test_raw_and_payload_values_are_detached():
    event = created()
    payload = {"model": "m", "input": [{"role": "user", "content": "x"}]}
    stream = ProviderStream([event, completed()])
    client = Client(stream)
    result = StreamingTurn(client, payload, clock=iter([0, 1, 2]).__next__).run()
    event["response"]["id"] = "mutated"
    payload["input"][0]["content"] = "mutated"
    assert result.raw_evidence[0]["response"]["id"] == "resp-1"
    assert client.payloads[0]["input"][0]["content"] == "x"


@pytest.mark.parametrize("key,collision", [
    (7349281, False), (True, False), (7349281.625, False), (None, False), (1, True),
], ids=["integer", "bool", "finite-float", "null", "collision"])
@pytest.mark.parametrize("location", ["root", "extension", "schema", "array", "tuple"])
def test_request_keys_reject_before_stream_construction(key, collision, location, capsys, caplog):
    rejected = {key: {"private-nested-marker": "private-object-content"}}
    if collision:
        rejected["1"] = "distinct-string-member"
    extension = {"array": [], "tuple": ()}
    properties = {}
    payload = {"model": "m", "input": "private-input-content",
               "tools": [{"parameters": {"properties": properties}}],
               "future_extension": extension}
    if location == "root":
        payload.update(rejected)
    elif location == "extension":
        extension["nested"] = rejected
    elif location == "schema":
        properties.update(rejected)
    elif location == "array":
        extension["array"].append({"nested": rejected})
    else:
        extension["tuple"] = ("sequence", {"nested": rejected})
    original = copy.deepcopy(payload)
    original_rejected = copy.deepcopy(rejected)
    array, sequence = extension["array"], extension["tuple"]
    stream = ProviderStream([completed()])
    client = Client(stream)
    constructed = []
    with pytest.raises(ValueError) as caught:
        constructed.append(StreamingTurn(client, payload))
    assert str(caught.value) == (
        "payload must contain finite, UTF-8 JSON values with string object keys"
    )
    assert client.stream_constructions == stream.pull_count == stream.close_count == 0
    assert client.payloads == constructed == []
    assert payload == original and rejected == original_rejected
    assert payload["future_extension"] is extension
    assert extension["array"] is array and extension["tuple"] is sequence
    assert payload["tools"][0]["parameters"]["properties"] is properties
    diagnostic = "".join(traceback.format_exception(caught.value))
    for private in ("private-nested-marker", "private-object-content", "private-input-content"):
        assert private not in diagnostic
    assert capsys.readouterr() == ("", "")
    assert caplog.text == ""


@pytest.mark.parametrize("invalid", [
    "high-surrogate-value", "low-surrogate-value", "high-surrogate-key", "low-surrogate-key",
    "dict-cycle", "list-cycle", "tuple-cycle", "nan", "infinity", "negative-infinity", "unsupported",
])
def test_request_values_reject_without_construction_or_disclosure(invalid, capsys, caplog):
    values = ["private-value-marker"]
    payload = {"model": "m", "input": "private-input-content", "extension": values}
    if invalid == "dict-cycle":
        value = payload
    elif invalid == "list-cycle":
        value = values
    elif invalid == "tuple-cycle":
        value = (values,)
    else:
        value = {
            "high-surrogate-value": "private-string-\ud800",
            "low-surrogate-value": "private-string-\udfff",
            "high-surrogate-key": {"private-key-\ud800": "private-key-value"},
            "low-surrogate-key": {"private-key-\udfff": "private-key-value"},
            "nan": float("nan"), "infinity": float("inf"),
            "negative-infinity": -float("inf"), "unsupported": {"private-unsupported-marker"},
        }[invalid]
    values.append(value)
    original = payload.copy()
    original_members = value.copy() if isinstance(value, dict) else None
    stream = ProviderStream([completed()])
    client = Client(stream)
    constructed = []
    with pytest.raises(ValueError) as caught:
        constructed.append(StreamingTurn(client, payload))
    assert str(caught.value) == (
        "payload must contain finite, UTF-8 JSON values with string object keys"
    )
    assert client.stream_constructions == stream.pull_count == stream.close_count == 0
    assert client.payloads == constructed == []
    assert list(payload) == list(original)
    assert all(payload[key] is member for key, member in original.items())
    assert len(values) == 2 and values[0] == "private-value-marker" and values[1] is value
    if original_members is not None:
        assert list(value) == list(original_members)
        assert all(value[key] is member for key, member in original_members.items())
    diagnostic = "".join(traceback.format_exception(caught.value))
    for private in ("private-value-marker", "private-input-content", "private-string-",
                    "private-key-", "private-key-value", "private-unsupported-marker", "RecursionError"):
        assert private not in diagnostic
    assert capsys.readouterr() == ("", "")
    assert caplog.text == ""


def test_request_snapshot_preserves_string_names_unicode_and_shared_containers():
    shared = {"1": "numeric name", "true": False, "null": None, "": "empty name",
              "caf\u00e9": "\u96ea", "\U0001f30d": "\U0001f680", "literal\\u96ea": r"\ud800"}
    sequence = (shared, {"1": 17, "nested": ("\U0001f30d", r"\u96ea")})
    payload = {"model": "m", "input": "labels", "future_extension": {
        "members": shared, "array": [shared], "tuple": sequence,
    }, "tools": [{"parameters": {"properties": {"1": {"type": "string"}}}}]}
    expected = {
        "model": "m", "input": "labels", "future_extension": {
            "members": {"1": "numeric name", "true": False, "null": None, "": "empty name",
                        "caf\u00e9": "\u96ea", "\U0001f30d": "\U0001f680", "literal\\u96ea": r"\ud800"},
            "array": [{"1": "numeric name", "true": False, "null": None, "": "empty name",
                       "caf\u00e9": "\u96ea", "\U0001f30d": "\U0001f680", "literal\\u96ea": r"\ud800"}],
            "tuple": [{"1": "numeric name", "true": False, "null": None, "": "empty name",
                       "caf\u00e9": "\u96ea", "\U0001f30d": "\U0001f680", "literal\\u96ea": r"\ud800"},
                      {"1": 17, "nested": ["\U0001f30d", r"\u96ea"]}],
        }, "tools": [{"parameters": {"properties": {"1": {"type": "string"}}}}],
    }
    original = copy.deepcopy(payload)
    stream = ProviderStream([completed()])
    client = Client(stream)
    turn = StreamingTurn(client, payload)
    assert client.stream_constructions == 1 and stream.pull_count == 0
    assert client.payloads == [expected] and turn.payload == expected
    assert payload == original
    assert payload["future_extension"]["members"] is shared
    assert payload["future_extension"]["array"][0] is shared
    assert payload["future_extension"]["tuple"] is sequence and sequence[0] is shared
    shared["1"] = "changed"
    sequence[1]["nested"] = ()
    payload["tools"][0]["parameters"]["properties"].clear()
    payload["input"] = "changed"
    assert client.payloads == [expected] and turn.payload == expected
    turn.payload["future_extension"]["members"].clear()
    assert client.payloads == [expected]
    result = turn.run()
    assert result.status == result.terminal_status == "completed"
    assert turn.run() is turn.close() is result
    assert client.stream_constructions == stream.close_count == stream.pull_count == 1


@pytest.mark.parametrize("events,expected", [
    ([created()], "partial"),
    ([created(), delta()], "partial"),
])
def test_eof_without_validated_terminal_is_partial(events, expected):
    stream = ProviderStream(events)
    result = StreamingTurn(Client(stream), {"model": "m", "input": "x"},
                           clock=iter([0, 1, 2, 3]).__next__).run()
    assert result.status == expected
    assert result.terminal_status is None
    assert result.telemetry["status"] == "incomplete"
    assert stream.closed is True


def test_incomplete_terminal_is_the_only_non_success_terminal():
    event = {"type": "response.incomplete", "response": {
        "id": "resp-1", "status": "incomplete", "output": [],
    }}
    result = StreamingTurn(Client(ProviderStream([event])), {"model": "m", "input": "x"},
                           clock=iter([0, 1]).__next__).run()
    assert result.status == result.terminal_status == "incomplete"
    assert result.telemetry["status"] == "incomplete"


def test_transport_failure_is_failed_and_preserves_partial_evidence():
    stream = ProviderStream([created(), delta()], error=ConnectionError("provider unavailable"))
    result = StreamingTurn(Client(stream), {"model": "m", "input": "x"},
                           clock=iter([0, 1, 2, 3]).__next__).run()
    assert result.status == "failed"
    assert result.error == "transport_failure"
    assert len(result.raw_evidence) == 2
    assert stream.closed is True


def test_provider_error_event_is_retained_and_does_not_complete():
    error = {"type": "error", "code": "server_error", "message": "provider detail"}
    result = StreamingTurn(Client(ProviderStream([created(), error])),
                           {"model": "m", "input": "x"},
                           clock=iter([0, 1, 2]).__next__).run()
    assert result.status == "failed"
    assert result.terminal_status is None
    assert result.raw_evidence[-1] == error
    assert result.telemetry["status"] == "failed"


def test_malformed_event_is_failed_and_closes_stream():
    stream = ProviderStream([created(), {"type": "response.output_text.delta", "delta": 4}])
    result = StreamingTurn(Client(stream), {"model": "m", "input": "x"},
                           clock=iter([0, 1, 2]).__next__).run()
    assert result.status == "failed"
    assert result.error == "malformed_event"
    assert stream.closed is True


@pytest.mark.parametrize("limits,needle", [
    (StreamingTurnLimits(max_events=1), "event budget"),
    (StreamingTurnLimits(max_raw_evidence_chars=20), "raw evidence budget"),
    (StreamingTurnLimits(max_output_events=1), "output event budget"),
    (StreamingTurnLimits(max_output_chars=2), "output character budget"),
])
def test_each_budget_fails_without_unbounded_accumulation(limits, needle):
    stream = ProviderStream([created(), delta("long text"), completed("long text")])
    result = StreamingTurn(Client(stream), {"model": "m", "input": "x"},
                           limits=limits, clock=iter([0, 1, 2, 3]).__next__).run()
    assert result.status == "failed"
    assert needle in (result.error or "")
    assert len(result.raw_evidence) <= limits.max_events
    assert stream.closed is True


def test_close_before_iteration_and_repeated_close_release_provider_once():
    stream = ProviderStream([created(), completed()])
    turn = StreamingTurn(Client(stream), {"model": "m", "input": "x"},
                         clock=iter([0, 1]).__next__)
    first = turn.close()
    second = turn.close()
    assert first is second
    assert first.status == "cancelled"
    assert first.raw_evidence == ()
    assert stream.index == 0
    assert stream.closed is True


def test_cancellation_during_iteration_closes_without_retry_or_effect():
    class Cancel:
        def __init__(self):
            self.calls = 0
        def checkpoint(self):
            self.calls += 1
            if self.calls > 1:
                from plaino.cancellation import CancellationRequested
                raise CancellationRequested("stop")

    stream = ProviderStream([created(), delta(), completed()])
    result = StreamingTurn(Client(stream), {"model": "m", "input": "x"},
                           cancellation=Cancel(), clock=iter([0, 1, 2]).__next__).run()
    assert result.status == "cancelled"
    assert len(result.raw_evidence) == 0
    assert stream.index == 1
    assert stream.closed is True


def test_normal_completion_closes_and_does_not_retry():
    stream = ProviderStream([created(), completed()])
    client = Client(stream)
    result = StreamingTurn(client, {"model": "m", "input": "x"},
                           clock=iter([0, 1, 2]).__next__).run()
    assert result.status == "completed"
    assert len(client.payloads) == 1
    assert stream.closed is True


def test_terminal_stops_before_late_failure_or_conflicting_evidence():
    stream = ProviderStream([created(), completed(), {"type": "error"}],
                            error=ConnectionError("late failure"))
    result = StreamingTurn(Client(stream), {"model": "m", "input": "x"}).run()
    assert result.status == result.terminal_status == "completed"
    assert stream.index == 2
    assert stream.close_count == 1


@pytest.mark.parametrize("token", [lambda: True, threading.Event()])
def test_boolean_cancellation_is_local_and_never_pulls_an_event(token):
    if isinstance(token, threading.Event):
        token.set()
    stream = ProviderStream([created(), completed()])
    client = Client(stream)
    turn = StreamingTurn(client, {"model": "m", "input": "x"}, cancellation=token)
    result = turn.run()
    assert result.status == result.error == "cancelled"
    assert result.terminal_status is None
    assert result.telemetry["status"] == "cancelled"
    assert stream.index == 0
    assert stream.close_count == len(client.payloads) == 1


@pytest.mark.parametrize("before_run", [False, True])
def test_cleanup_failure_is_visible_and_does_not_retry(before_run):
    class BrokenClose(ProviderStream):
        def close(self):
            super().close()
            raise OSError("private provider detail")

    stream = BrokenClose([completed()])
    turn = StreamingTurn(Client(stream), {"model": "m", "input": "x"})
    result = turn.close() if before_run else turn.run()
    assert result.status == "failed"
    assert result.error == result.cleanup_error == "stream_close_failure"
    assert result.terminal_status == (None if before_run else "completed")
    assert turn.run() is turn.close() is result
    assert stream.close_count == 1
    assert "private provider detail" not in json.dumps(result.telemetry)


def test_primary_failure_and_cleanup_failure_remain_visible_with_original_exception():
    primary = ConnectionError("private transport detail")

    class BrokenClose(ProviderStream):
        def close(self):
            super().close()
            raise OSError("private cleanup detail")

    stream = BrokenClose([created()], error=primary)
    turn = StreamingTurn(Client(stream), {"model": "m", "input": "x"})
    with pytest.raises(ConnectionError) as caught:
        turn.run(raise_errors=True)
    assert caught.value is primary
    assert turn.result.status == "failed"
    assert turn.result.error == "transport_failure"
    assert turn.result.cleanup_error == "stream_close_failure"
    assert len(turn.result.raw_evidence) == 1
    assert stream.close_count == 1


def test_keyboard_interrupt_retains_partial_result_and_propagates_after_cleanup():
    stream = ProviderStream([created()], error=KeyboardInterrupt())
    turn = StreamingTurn(Client(stream), {"model": "m", "input": "x"})
    with pytest.raises(KeyboardInterrupt):
        turn.run()
    assert turn.result.status == "cancelled"
    assert turn.result.terminal_status is None
    assert len(turn.result.raw_evidence) == 1
    assert stream.close_count == 1


def test_explicit_response_identity_is_never_treated_as_an_unbound_sentinel():
    stream = ProviderStream([delta(), completed()])
    result = StreamingTurn(Client(stream), {"model": "m", "input": "x"},
                           response_id="response").run()
    assert result.status == "failed"
    assert result.terminal_status is None
    assert result.response_id == "response"
    assert len(result.raw_evidence) == 1


def test_early_identity_free_evidence_binds_once_without_losing_provenance():
    stream = ProviderStream([delta(), created(), completed()])
    result = StreamingTurn(Client(stream), {"model": "m", "input": "x"}).run()
    assert result.status == "completed"
    assert {item.response_id for item in result.output_events} == {"resp-1"}
    assert [item.event.reference.source for item in result.output_events] == [
        "events/0", "events/1", "events/2", "events/2/response/output/0",
        "events/2/response/output/0/content/0",
    ]
    assert result.telemetry["event_count"] == 3


def test_rejected_event_cannot_bind_identity_or_rewrite_prior_output():
    malformed = {"type": "response.output_text.delta", "response_id": "bad-id", "delta": 7}
    result = StreamingTurn(Client(ProviderStream([delta(), malformed])),
                           {"model": "m", "input": "x"}).run()
    assert result.status == "failed"
    assert result.response_id is None
    assert result.raw_evidence == (delta(),)
    assert len(result.output_events) == 1
    assert result.output_events[0].event.reference.source == "events/0"
    assert result.output_events[0].response_id == "response"


@pytest.mark.parametrize("event", [
    {"type": "response.completed", "response": {"status": "completed", "output": []}},
    {"type": "response.incomplete", "response": {"id": "resp-1", "status": "incomplete"}},
    {"type": "response.completed", "response": {
        "id": "resp-1", "status": "completed", "output": [], "error": {"code": "bad"}}},
    {"type": "response.completed", "response": {
        "id": "resp-1", "status": "incomplete", "output": []}},
    {"type": "response.completed", "response": {
        "id": "resp-1", "status": "completed", "output": [],
        "usage": {"output_tokens": -1}}},
    {"type": "unknown", 5: "non-JSON key"},
    {"type": "unknown", "value": (1, 2)},
])
def test_invalid_events_cannot_acquire_terminal_or_telemetry_authority(event):
    stream = ProviderStream([created(), event])
    result = StreamingTurn(Client(stream), {"model": "m", "input": "x"}).run()
    assert result.status == "failed"
    assert result.terminal_status is None
    assert result.telemetry["status"] == "failed"
    assert result.telemetry["event_count"] == 1
    assert result.raw_evidence == (created(),)
    assert stream.close_count == 1


def test_telemetry_accessors_return_independent_nested_values():
    turn = StreamingTurn(Client(ProviderStream([completed()])), {"model": "m", "input": "x"})
    result = turn.run()
    result.metrics["usage"]["output_tokens"] = 100
    result.usage["input_tokens"] = 100
    assert result.telemetry["usage"] == {
        "input_tokens": 7, "output_tokens": 2, "cached_tokens": 3,
    }
    result.telemetry["event_counts"]["response.completed"] = 100
    assert turn.telemetry.snapshot()["event_counts"] == {"response.completed": 1}


def test_output_budget_rejects_whole_terminal_without_claiming_completion():
    stream = ProviderStream([created(), completed()])
    result = StreamingTurn(Client(stream), {"model": "m", "input": "x"},
                           limits=StreamingTurnLimits(max_output_events=3)).run()
    assert result.status == "failed"
    assert result.terminal_status is None
    assert result.telemetry["event_count"] == 1
    assert result.raw_evidence == (created(),)
    assert len(result.output_events) == 1
    assert not any(item.event.complete for item in result.output_events)


def sse_frame(event):
    return b"data: " + json.dumps(event, ensure_ascii=False).encode("utf-8") + b"\r\n\r\n"


@contextmanager
def client_over_chunks(chunks):
    """Fake only HTTP reads; keep the real client validation and SSE parser."""
    from plaino.responses import ResponsesClient

    class Response:
        closed = False
        close_count = 0

        def __init__(self):
            self.chunks = iter(chunks)

        def read1(self, size):
            return next(self.chunks, b"")

    response = Response()
    requests = []

    class ClientOverChunks(ResponsesClient):
        @contextmanager
        def _post(self, body, stream):
            requests.append(json.loads(body))
            try:
                yield response
            finally:
                response.closed = True
                response.close_count += 1

    yield ClientOverChunks("http://fixture.invalid"), requests, response


@pytest.mark.parametrize("chunk_size", [1, 2, 7, 4096])
def test_real_client_parser_adapter_and_telemetry_compose_across_byte_boundaries(chunk_size):
    tool = {"type": "response.function_call_arguments.delta", "item_id": "tool-item",
            "call_id": "call-7", "output_index": 1, "delta": '{"name":"café"}'}
    events = [created(), delta("Olá 🌍"), tool,
              {"type": "future.private-name", "usage": {"output_tokens": 900}},
              completed("Olá 🌍")]
    # Sequence numbers are evidence, not an instruction to sort arrivals.
    for event, sequence in zip(events, [12, 4, 9, 2, 3]):
        event["sequence_number"] = sequence
    wire = b"".join(sse_frame(event) for event in events)
    chunks = [wire[i:i + chunk_size] for i in range(0, len(wire), chunk_size)]
    with client_over_chunks(chunks) as (client, requests, response):
        result = StreamingTurn(client, {"model": "m", "input": "labels"},
                               clock=count(10, 0.25).__next__, turn="turn-7").run()
    assert result.status == result.terminal_status == "completed"
    assert result.raw_evidence == tuple(events)
    assert requests == [{"model": "m", "input": "labels", "stream": True}]
    assert response.closed
    assert [item.input_index for item in result.output_events] == [0, 1, 2, 3, 4, 4, 4]
    assert [item.event.reference.sequence for item in result.output_events] == [12, 4, 9, 2, 3, 3, 3]
    for item in result.output_events:
        assert item.event.reference.turn == "turn-7"
        assert item.event.reference.origin == "responses"
        assert item.event.reference.source.startswith(f"events/{item.input_index}")
    assert json.loads(result.output_events[2].event.raw) == tool
    assert result.output_events[2].event.kind == "tool_proposal"
    assert result.output_events[2].call_id == "call-7"
    assert result.output_events[1].event.text == "Olá 🌍"
    assert result.output_events[-1].event.text == "Olá 🌍"
    assert result.output_events[-1].event.complete
    assert result.telemetry == {
        "status": "completed", "time_to_first_event_seconds": 0.25,
        "time_to_first_text_seconds": 0.5, "total_latency_seconds": 1.25,
        "usage": {"input_tokens": 7, "output_tokens": 2, "cached_tokens": 3},
        "event_count": 5, "event_counts": {
            "response.created": 1, "response.output_text.delta": 1,
            "response.function_call_arguments.delta": 1, "other": 1, "response.completed": 1,
        },
    }
    assert "private-name" not in json.dumps(result.telemetry)


@pytest.mark.parametrize("tail,category,retained", [
    (b"data: broken\n\n", "malformed_event", 1),
    (b"data: {}", "malformed_event", 1),
    (b"data: [DONE]\n\n", "malformed_event", 1),
    (b"", "malformed_event", 1),
    (sse_frame({"type": "error", "message": "private-provider-message"}), "provider_error", 2),
])
def test_real_client_failure_releases_stream_and_retains_only_bounded_evidence(tail, category, retained):
    with client_over_chunks([sse_frame(created()) + tail]) as (client, requests, response):
        result = StreamingTurn(client, {"model": "m", "input": "x"}).run()
    assert result.status == "failed"
    assert result.error == category
    assert result.terminal_status is None
    assert len(result.raw_evidence) == retained
    assert result.telemetry["event_count"] == retained
    assert "private-provider-message" not in json.dumps(result.telemetry)
    assert len(requests) == 1
    assert response.closed


@pytest.mark.parametrize("conflict", [
    "item_moved", "index_reused", "terminal_index_reused", "terminal_duplicate_id",
])
def test_identity_conflicting_sse_fails_without_admitting_or_retrying(conflict):
    if conflict == "item_moved":
        rejected = {**delta("rejected"), "output_index": 1}
    elif conflict == "index_reused":
        rejected = {**delta("rejected"), "item_id": "msg-other"}
    else:
        rejected = completed("rejected")
        message = rejected["response"]["output"][0]
        if conflict == "terminal_index_reused":
            message["id"] = "msg-other"
        else:
            rejected["response"]["output"].extend([
                {**message, "id": "msg-new"}, {**message, "id": "msg-new"},
            ])
    earlier = [created(), delta("Admitted preview")]
    # A valid terminal after the conflict must never rescue or complete the turn.
    chunks = [sse_frame(event) for event in earlier + [rejected, completed("later")]]
    with client_over_chunks(chunks) as (client, requests, response):
        turn = StreamingTurn(client, {"model": "m", "input": "labels"})
        result = turn.run()
        assert result.status == result.telemetry["status"] == "failed"
        assert result.error == "malformed_event"
        assert result.terminal_status is None
        assert result.raw_evidence == tuple(earlier)
        assert [o.event.reference.source for o in result.output_events] == ["events/0", "events/1"]
        assert [json.loads(o.event.raw) for o in result.output_events] == earlier
        assert [o.event.text for o in result.output_events] == [None, "Admitted preview"]
        assert not any(o.event.complete for o in result.output_events)
        assert result.telemetry["event_count"] == 2
        assert result.usage == {
            "input_tokens": None, "output_tokens": None, "cached_tokens": None,
        }
        assert turn.run() is turn.close() is result
        assert requests == [{"model": "m", "input": "labels", "stream": True}]
        assert response.closed and response.close_count == 1


@contextmanager
def loopback_provider(wire):
    """Observe one real HTTP request and the peer closing its connection."""
    requests, errors = [], []
    peer_closed = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_POST(self):
            try:
                requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(wire)))
                self.end_headers()
                self.wfile.write(wire)
                self.wfile.flush()
                self.connection.settimeout(3)
                assert self.rfile.read(1) == b""
                peer_closed.set()
            except (ConnectionResetError, BrokenPipeError):
                peer_closed.set()
            except BaseException as error:
                errors.append(error)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", requests, peer_closed
        finally:
            server.shutdown()
            thread.join(timeout=3)
            assert not thread.is_alive()
    assert not errors, errors


@pytest.mark.parametrize("key", [7349281, True, 7349281.625, None, 1],
                         ids=["integer", "bool", "finite-float", "null", "collision"])
def test_real_client_composition_rejects_keys_before_stream_or_post(key, capsys, caplog):
    from plaino.responses import ResponsesClient

    constructions, constructed = [], []

    class RecordingResponsesClient(ResponsesClient):
        def stream(self, payload):
            constructions.append(payload)
            return super().stream(payload)

    rejected = {key: "private-request-marker", "1": "distinct-string-member"}
    payload = {"model": "m", "input": "labels", "extension": ({"nested": [rejected]},)}
    original = copy.deepcopy(payload)
    with loopback_provider(sse_frame(completed())) as (base, requests, peer_closed):
        client = RecordingResponsesClient(base, api_key="fake-private-credential", timeout=3)
        with pytest.raises(ValueError) as caught:
            constructed.append(StreamingTurn(client, payload))
            constructed[-1].run(raise_errors=True)
    assert str(caught.value) == (
        "payload must contain finite, UTF-8 JSON values with string object keys"
    )
    assert requests == constructions == constructed == []
    assert not peer_closed.is_set()
    assert payload == original and payload["extension"][0]["nested"][0] is rejected
    diagnostic = "".join(traceback.format_exception(caught.value))
    assert "private-request-marker" not in diagnostic
    assert "fake-private-credential" not in diagnostic
    assert capsys.readouterr() == ("", "")
    assert caplog.text == ""


@pytest.mark.parametrize("mode,expected", [
    ("terminal", "completed"), ("parser_failure", "failed"),
    ("cancellation", "cancelled"), ("budget", "failed"),
    ("provider_error", "failed"), ("close_before_iteration", "cancelled"),
])
def test_composition_releases_real_http_connection_without_resubmission(mode, expected):
    from plaino.responses import ResponsesClient

    tail = sse_frame(completed())
    if mode == "parser_failure":
        tail = b"data: invalid-json\n\n"
    elif mode == "provider_error":
        tail = sse_frame({"type": "error", "code": "fixture_failure"})
    with loopback_provider(sse_frame(created()) + tail) as (base, requests, peer_closed):
        polls = count()
        turn = StreamingTurn(
            ResponsesClient(base, timeout=3), {"model": "m", "input": "labels"},
            limits=StreamingTurnLimits(max_events=1 if mode == "budget" else 10),
            cancellation=(lambda: next(polls) >= 2) if mode == "cancellation" else None,
        )
        result = turn.close() if mode == "close_before_iteration" else turn.run()
        assert result.status == expected
        if mode == "close_before_iteration":
            assert requests == []
        else:
            assert peer_closed.wait(timeout=3), "provider did not observe connection release"
            assert requests == [{"model": "m", "input": "labels", "stream": True}]
        assert turn.close() is turn.run() is result


@pytest.mark.parametrize("limits,event", [
    (StreamingTurnLimits(max_depth=2), {"type": "unknown", "nested": [[1]]}),
    (StreamingTurnLimits(max_nodes=5), {"type": "unknown", "many": [1, 2, 3]}),
    (StreamingTurnLimits(max_event_chars=30), {"type": "unknown", "text": "x" * 31}),
])
def test_structure_and_event_size_limits_reject_without_admitting_evidence(limits, event):
    stream = ProviderStream([event])
    result = StreamingTurn(Client(stream), {"model": "m", "input": "x"}, limits=limits).run()
    assert result.status == "failed"
    assert result.raw_evidence == result.output_events == ()
    assert result.telemetry["event_count"] == 0
    assert stream.close_count == 1


def test_raw_budget_counts_canonical_json_including_escaped_unicode():
    event = {"type": "unknown", "text": "🌍"}
    size = len(json.dumps(event, ensure_ascii=True, separators=(",", ":")))
    stream = ProviderStream([event, event, event])
    result = StreamingTurn(Client(stream), {"model": "m", "input": "x"},
                           limits=StreamingTurnLimits(max_raw_evidence_chars=size * 2)).run()
    assert result.status == "failed"
    assert result.error == "stream exceeds raw evidence budget"
    assert result.raw_evidence == (event, event)
    assert result.telemetry["event_count"] == 2
    assert stream.index == 3


@pytest.mark.parametrize("times", [[0, 1, 0.5, 2], [0, 1, float("nan"), 2]])
def test_invalid_clock_does_not_publish_terminal_usage_or_completion(times):
    stream = ProviderStream([created(), completed()])
    result = StreamingTurn(Client(stream), {"model": "m", "input": "x"},
                           clock=iter(times).__next__).run()
    assert result.status == "failed"
    assert result.error == "telemetry_failure"
    assert result.terminal_status is None
    assert result.telemetry["status"] == "failed"
    assert result.telemetry["usage"] == {
        "input_tokens": None, "output_tokens": None, "cached_tokens": None,
    }
    assert result.raw_evidence == (created(),)
    assert stream.close_count == 1


def test_clock_failure_at_local_finish_is_visible_without_inventing_latency():
    result = StreamingTurn(Client(ProviderStream([])), {"model": "m", "input": "x"},
                           clock=iter([0, float("nan")]).__next__).run()
    assert result.status == "failed"
    assert result.error == "telemetry_failure"
    assert result.telemetry["total_latency_seconds"] is None
    assert json.loads(json.dumps(result.telemetry, allow_nan=False)) == result.telemetry


@pytest.mark.parametrize("error", [ValueError("private clock detail"), KeyboardInterrupt()])
def test_finalization_clock_exception_propagates_only_after_recording_and_cleanup(error):
    calls = count()

    def clock():
        if next(calls):
            raise error
        return 0

    stream = ProviderStream([])
    turn = StreamingTurn(Client(stream), {"model": "m", "input": "x"}, clock=clock)
    with pytest.raises(type(error)) as caught:
        turn.run(raise_errors=True)
    assert caught.value is error
    assert turn.result.status == "failed"
    assert turn.result.error == "telemetry_failure"
    assert turn.result.telemetry["total_latency_seconds"] is None
    assert stream.close_count == 1


def test_error_categories_never_copy_arbitrary_exception_messages():
    result = StreamingTurn(Client(ProviderStream([], error=ValueError("stream exceeds private-data"))),
                           {"model": "m", "input": "x"}).run()
    assert result.status == "failed"
    assert result.error == "malformed_event"
    assert "private-data" not in repr(result)


def test_installed_composition_runs_real_http_stream_outside_checkout(tmp_path):
    root = Path(__file__).resolve().parents[1]
    wheels, target = tmp_path / "wheels", tmp_path / "installed"

    def run(*args):
        result = subprocess.run([str(arg) for arg in args], cwd=tmp_path,
                                capture_output=True, text=True, encoding="utf-8", timeout=120)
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
import plaino.streaming_turn as composition
from plaino.responses import ResponsesClient
assert Path(composition.__file__).resolve().is_relative_to(Path(sys.argv[1]))
result = composition.compose_streamed_turn(
    ResponsesClient(sys.argv[2], timeout=3), {'model': 'installed', 'input': 'labels'})
assert result.status == result.terminal_status == 'completed'
assert result.output_events[-1].event.text == 'Installed output'
assert result.output_events[-1].event.reference.source == 'events/1/response/output/0/content/0'
assert result.usage == {'input_tokens': 7, 'output_tokens': 2, 'cached_tokens': 3}
print(json.dumps(result.telemetry, allow_nan=False))
"""
    wire = sse_frame(created()) + sse_frame(completed("Installed output"))
    with loopback_provider(wire) as (base, requests, peer_closed):
        metrics = json.loads(run(sys.executable, "-I", "-S", "-c", probe, target, base))
        assert metrics["event_count"] == 2
        assert metrics["total_latency_seconds"] >= metrics["time_to_first_event_seconds"] >= 0
        assert peer_closed.wait(timeout=3)
        assert requests == [{"model": "installed", "input": "labels", "stream": True}]

