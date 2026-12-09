"""Behavioral checks for the closeable streamed-turn composition."""

import json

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

    def __iter__(self):
        return self

    def __next__(self):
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


class Client:
    def __init__(self, stream):
        self.stream_object = stream
        self.payloads = []

    def stream(self, payload):
        self.payloads.append(payload)
        return self.stream_object


def collector():
    return iter([10.0, 10.25, 10.5, 10.75, 11.0, 11.25]).__next__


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


@pytest.mark.parametrize("events,expected", [
    ([created()], "partial"),
    ([created(), delta()], "partial"),
])
def test_eof_without_validated_terminal_is_partial(events, expected):
    stream = ProviderStream(events)
    result = StreamingTurn(Client(stream), {"model": "m", "input": "x"},
                           clock=iter([0, 1, 2]).__next__).run()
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

