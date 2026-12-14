import gc
import inspect
import json
from collections import UserDict
from collections.abc import Mapping
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from types import MappingProxyType
import traceback
import warnings

import pytest

from plaino.event_output import OutputEvent
from plaino.formatting import FormatEvent, SourceRef
from plaino.session import ToolObservations
from plaino.store import TurnStore
from plaino.streaming_store import DurableStreamingTurnRunner
from plaino.streaming_turn import StreamingTurn, StreamingTurnResult
from plaino.telemetry import TurnTelemetry, summarize_usage
from plaino.tools import ToolRegistry


def collector(*times):
    return TurnTelemetry(clock=iter(times).__next__)


class RecordingClock:
    def __init__(self, *times):
        self.times = iter(times)
        self.calls = 0

    def __call__(self):
        self.calls += 1
        return next(self.times)


def assert_content_free_json(snapshot, *markers):
    encoded = json.dumps(snapshot, ensure_ascii=False, allow_nan=False).encode("utf-8", "strict")
    assert json.loads(encoded) == snapshot
    for marker in markers:
        assert marker.encode("utf-8") not in encoded


_DEFERRED_NAME = "FAKE_PRIVATE_CLOCK_FUNCTION"
_DEFERRED_BODY = "FAKE-PRIVATE-CLOCK-BODY"


class DeferredClockProbe:
    """Separate synchronous wrapper effects from entry into deferred bodies."""

    def __init__(self, kind):
        self.wrapper_calls = 0
        self.body_entries = []
        self.returned = []
        self.awaitable_closes = 0

        async def coroutine():
            self.body_entries.append(_DEFERRED_BODY)
            return 1000

        def generator():
            self.body_entries.append(_DEFERRED_BODY)
            yield 1000

        async def async_generator():
            self.body_entries.append(_DEFERRED_BODY)
            yield 1000

        class Awaitable:
            def __await__(inner):
                self.body_entries.append(_DEFERRED_BODY)
                yield 1000

            def close(inner):
                self.awaitable_closes += 1
                raise AssertionError("custom close must stay caller-owned")

        self.factory = {"coroutine": coroutine, "generator": generator,
                        "async_generator": async_generator, "awaitable": Awaitable}[kind]
        self.factory.__qualname__ = _DEFERRED_NAME

    def wrapped(self):
        self.wrapper_calls += 1
        value = self.factory()
        self.returned.append(value)
        return value

    def clock(self, form):
        if form == "function":
            return self.factory
        if form == "wrapper":
            return self.wrapped
        if form == "deferred_callable":
            # A native deferred __call__ stays lazy just like a native function.
            factory = self.factory

            class DeferredCallable:
                pass

            DeferredCallable.__call__ = staticmethod(factory)
            return DeferredCallable()

        class WrapperCallable:
            def __call__(inner):
                return self.wrapped()

        return WrapperCallable()

    def assert_disposed_and_discard(self):
        assert self.body_entries == []
        assert self.awaitable_closes == 0
        for value in self.returned:
            if inspect.iscoroutine(value):
                assert inspect.getcoroutinestate(value) == inspect.CORO_CLOSED
                assert value.cr_frame is None
            elif inspect.isgenerator(value):
                assert inspect.getgeneratorstate(value) == inspect.GEN_CLOSED
                assert value.gi_frame is None
            elif inspect.isasyncgen(value):
                # No asynchronous close/finalization has been requested.
                assert value.ag_frame is not None
                assert value.ag_await is None
            else:
                assert inspect.isawaitable(value)
        self.returned.clear()


class StartedDeferredClockProbe:
    """A caller wrapper advances its result before transferring it to telemetry."""

    def __init__(self, kind, failure_type=RuntimeError):
        self.wrapper_calls = 0
        self.body_entries = []
        self.finalizer_calls = []
        self.returned = []

        class Pause:
            def __await__(inner):
                yield None

        async def coroutine():
            self.body_entries.append("entered by caller")
            try:
                await Pause()
            finally:
                self.finalizer_calls.append("closed")
                raise failure_type(_DEFERRED_BODY)

        def generator():
            self.body_entries.append("entered by caller")
            try:
                yield None
            finally:
                self.finalizer_calls.append("closed")
                raise failure_type(_DEFERRED_BODY)

        self.factory = {"coroutine": coroutine, "generator": generator}[kind]
        self.factory.__qualname__ = _DEFERRED_NAME

    def wrapped(self):
        self.wrapper_calls += 1
        value = self.factory()
        self.returned.append(value)
        # These effects belong to the clock wrapper, before result admission.
        assert value.send(None) is None
        return value

    def assert_disposed_and_discard(self):
        assert self.body_entries == ["entered by caller"]
        assert self.finalizer_calls == ["closed"]
        assert self.wrapper_calls == 1
        assert len(self.returned) == 1
        value = self.returned.pop()
        if inspect.iscoroutine(value):
            assert inspect.getcoroutinestate(value) == inspect.CORO_CLOSED
            assert value.cr_frame is None
        else:
            assert inspect.getgeneratorstate(value) == inspect.GEN_CLOSED
            assert value.gi_frame is None

    def clock(self, form):
        if form == "wrapper":
            return self.wrapped

        class WrapperCallable:
            def __call__(inner):
                return self.wrapped()

        return WrapperCallable()


def deferred_probe(kind):
    if kind.startswith("started_"):
        return StartedDeferredClockProbe(kind.removeprefix("started_"))
    return DeferredClockProbe(kind)


@contextmanager
def deferred_diagnostics(capsys, caplog):
    """Collect even diagnostics delayed until exception frames are released."""
    errors = []
    with warnings.catch_warnings(record=True) as emitted:
        warnings.simplefilter("always")
        yield errors
        diagnostics = []
        for error in errors:
            diagnostics.extend((str(error), repr(error),
                                "".join(traceback.format_exception(error))))
            error.__traceback__ = None
            # Caller-context frames can retain pytest's ExceptionInfo and its
            # original traceback, including an otherwise unreachable result.
            error.__context__ = None
            error.__cause__ = None
        errors.clear()
        gc.collect()
    diagnostics.extend(str(item.message) for item in emitted)
    assert not any(issubclass(item.category, RuntimeWarning)
                   and "never awaited" in str(item.message) for item in emitted)
    captured = capsys.readouterr()
    diagnostics.extend((captured.out, captured.err, caplog.text))
    for marker in (_DEFERRED_NAME, _DEFERRED_BODY):
        assert all(marker not in diagnostic for diagnostic in diagnostics)
    assert captured == ("", "")
    assert caplog.text == ""


def reject_clock_result(action, errors):
    # An active caller exception must not leak into the displayed rejection.
    try:
        raise LookupError(_DEFERRED_BODY)
    except LookupError:
        with pytest.raises(ValueError) as caught:
            action()
    assert str(caught.value) == "clock must return finite monotonic seconds"
    assert caught.value.__suppress_context__
    errors.append(caught.value)


@pytest.mark.parametrize("kind", ["coroutine", "generator", "async_generator", "awaitable"])
@pytest.mark.parametrize("form", ["function", "deferred_callable", "wrapper", "wrapper_callable"])
@pytest.mark.parametrize("detailed", [False, True])
def test_deferred_initial_clock_is_disposed_without_execution_or_diagnostics(
        kind, form, detailed, capsys, caplog):
    probe = DeferredClockProbe(kind)
    constructed = []
    clock = probe.clock(form)

    def construct():
        constructed.append(TurnTelemetry(clock=clock, include_usage_details=detailed))

    with deferred_diagnostics(capsys, caplog) as errors:
        reject_clock_result(construct, errors)
        assert constructed == []
        assert probe.wrapper_calls == int(form in ("wrapper", "wrapper_callable"))
        probe.assert_disposed_and_discard()


@pytest.mark.parametrize("kind", ["coroutine", "generator", "async_generator", "awaitable",
                                 "started_coroutine", "started_generator"])
@pytest.mark.parametrize("form", ["wrapper", "wrapper_callable"])
@pytest.mark.parametrize("operation", ["terminal", "text", "finish"])
@pytest.mark.parametrize("recovery", ["terminal", "finish"])
@pytest.mark.parametrize("detailed", [False, True])
def test_deferred_later_clock_preserves_full_state_and_numeric_boundary(
        kind, form, operation, recovery, detailed, capsys, caplog):
    probe = deferred_probe(kind)
    deferred = probe.clock(form)
    # Independent prefix: start=10, created=11, first text=13. Recovery at
    # exactly 13 proves rejection did not replace the last numeric boundary.
    samples = iter([10, 11, 13, None, 12, 13])
    calls = []

    def clock():
        calls.append("sample")
        value = next(samples)
        return deferred() if value is None else value

    turn = TurnTelemetry(clock=clock, include_usage_details=detailed)
    turn.record({"type": "response.created"})
    turn.record({"type": "response.output_text.delta", "delta": "accepted"})
    unknown_usage = {"input_tokens": None, "output_tokens": None, "cached_tokens": None}
    if detailed:
        unknown_usage.update(total_tokens=None, reasoning_tokens=None)
    preceding = {
        "status": "in_progress", "time_to_first_event_seconds": 1,
        "time_to_first_text_seconds": 3, "total_latency_seconds": None,
        "usage": unknown_usage, "event_count": 2,
        "event_counts": {"response.created": 1, "response.output_text.delta": 1},
    }
    assert turn.snapshot() == preceding
    terminal = {"type": "response.completed", "response": {"usage": {
        "input_tokens": 5, "output_tokens": 3,
        "input_tokens_details": {"cached_tokens": 2}, "total_tokens": 19,
        "output_tokens_details": {"reasoning_tokens": 1},
    }}}

    def attempt():
        if operation == "finish":
            turn.finish("completed")
        else:
            turn.record(terminal if operation == "terminal" else {
                "type": "response.output_text.delta", "delta": _DEFERRED_BODY,
            })

    with deferred_diagnostics(capsys, caplog) as errors:
        reject_clock_result(attempt, errors)
        assert len(calls) == 4 and probe.wrapper_calls == 1
        assert turn.snapshot() == preceding
        probe.assert_disposed_and_discard()
        with pytest.raises(ValueError, match="nondecreasing finite elapsed seconds"):
            turn.finish("failed")
        assert turn.snapshot() == preceding
        if recovery == "terminal":
            turn.record(terminal)
            usage = {"input_tokens": 5, "output_tokens": 3, "cached_tokens": 2}
            if detailed:
                usage.update(total_tokens=19, reasoning_tokens=1)
        else:
            turn.finish("cancelled")
            usage = unknown_usage
        assert turn.snapshot() == {
            "status": "completed" if recovery == "terminal" else "cancelled",
            "time_to_first_event_seconds": 1, "time_to_first_text_seconds": 3,
            "total_latency_seconds": 3, "usage": usage,
            "event_count": 3 if recovery == "terminal" else 2,
            "event_counts": {"response.created": 1, "response.output_text.delta": 1,
                             **({"response.completed": 1} if recovery == "terminal" else {})},
        }
        assert len(calls) == 6 and probe.wrapper_calls == 1


@pytest.mark.parametrize("kind", ["coroutine", "generator"])
@pytest.mark.parametrize("failure_type", [RuntimeError, KeyboardInterrupt, SystemExit])
@pytest.mark.parametrize("detailed", [False, True])
def test_started_deferred_initial_clock_cleanup_failure_keeps_fixed_rejection(
        kind, failure_type, detailed, capsys, caplog):
    probe = StartedDeferredClockProbe(kind, failure_type)
    constructed = []

    def construct():
        constructed.append(TurnTelemetry(
            clock=probe.wrapped, include_usage_details=detailed,
        ))

    with deferred_diagnostics(capsys, caplog) as errors:
        reject_clock_result(construct, errors)
        assert constructed == []
        probe.assert_disposed_and_discard()


@pytest.mark.parametrize("boundary", ["constructor", "record", "finish"])
@pytest.mark.parametrize("failure_type", [ValueError, RuntimeError, KeyboardInterrupt, SystemExit])
def test_clock_implementation_exceptions_keep_identity_and_wrapper_effects(boundary, failure_type):
    sentinel = failure_type(_DEFERRED_BODY)
    effects = []

    def clock():
        effects.append("called")
        if boundary != "constructor" and len(effects) == 1:
            return 10
        raise sentinel

    if boundary == "constructor":
        with pytest.raises(failure_type) as caught:
            TurnTelemetry(clock=clock)
        assert effects == ["called"]
    else:
        turn = TurnTelemetry(clock=clock)
        before = turn.snapshot()
        with pytest.raises(failure_type) as caught:
            if boundary == "record":
                turn.record({"type": "response.completed"})
            else:
                turn.finish("failed")
        assert turn.snapshot() == before
        assert effects == ["called", "called"]
    assert caught.value is sentinel
    assert str(caught.value) == _DEFERRED_BODY


@pytest.mark.parametrize("kind", ["coroutine", "generator", "async_generator", "awaitable",
                                 "started_coroutine", "started_generator"])
@pytest.mark.parametrize("initial", [True, False])
def test_real_streaming_turn_owns_deferred_clock_failure_and_stream_cleanup(
        kind, initial, capsys, caplog):
    events = [
        {"type": "response.created", "response": {
            "id": "resp-clock", "status": "in_progress",
        }},
        {"type": "response.output_text.delta", "item_id": "msg-1",
         "output_index": 0, "content_index": 0, "delta": "Earlier text"},
        {"type": "response.output_text.delta", "item_id": "msg-1",
         "output_index": 0, "content_index": 0, "delta": "Rejected text"},
        {"type": "response.completed", "response": {
            "id": "resp-clock", "status": "completed", "output": [],
            "usage": {"input_tokens": 500, "output_tokens": 300},
        }},
    ]

    class DictionaryStream:
        def __init__(self):
            self.pulls = 0
            self.closes = 0

        def __iter__(self):
            return self

        def __next__(self):
            event = events[self.pulls]
            self.pulls += 1
            return event

        def close(self):
            self.closes += 1

    class Client:
        def __init__(self):
            self.payloads = []

        def stream(self, payload):
            self.payloads.append(payload)
            return stream

    stream, client = DictionaryStream(), Client()
    probe = deferred_probe(kind)
    samples = iter([None] if initial else [10, 11, 13, None, 15])
    clock_calls = []

    def clock():
        clock_calls.append("sample")
        value = next(samples)
        return probe.wrapped() if value is None else value

    constructed = []

    def construct():
        constructed.append(StreamingTurn(
            client, {"model": "m", "input": "question"}, clock=clock, turn="turn-clock",
        ))

    with deferred_diagnostics(capsys, caplog) as errors:
        if initial:
            reject_clock_result(construct, errors)
            assert constructed == client.payloads == []
            assert stream.pulls == stream.closes == 0
            assert len(clock_calls) == 1
        else:
            construct()
            turn = constructed[0]
            reject_clock_result(lambda: turn.run(raise_errors=True), errors)
            result = turn.result
            expected_outputs = tuple(
                OutputEvent(
                    FormatEvent(
                        SourceRef("responses", f"events/{index}", "turn-clock"),
                        "metadata" if index == 0 else "assistant",
                        None if index == 0 else "Earlier text", False,
                        json.dumps(event, ensure_ascii=True, separators=(",", ":")), "json",
                    ),
                    index, event["type"], "resp-clock", None if index == 0 else "msg-1",
                    None, None if index == 0 else 0, None if index == 0 else 0,
                    "in_progress", "in_progress",
                ) for index, event in enumerate(events[:2])
            )
            expected = StreamingTurnResult(
                status="failed", terminal_status=None, response_id="resp-clock",
                raw_evidence=tuple(events[:2]), output_events=expected_outputs,
                telemetry={
                    "status": "failed", "time_to_first_event_seconds": 1,
                    "time_to_first_text_seconds": 3, "total_latency_seconds": 5,
                    "usage": {"input_tokens": None, "output_tokens": None, "cached_tokens": None},
                    "event_count": 2,
                    "event_counts": {"response.created": 1, "response.output_text.delta": 1},
                },
                error="telemetry_failure", cleanup_error=None,
            )
            assert result == expected
            assert turn.telemetry.snapshot() == expected.telemetry
            assert turn.result is turn.run() is turn.run(raise_errors=True) is turn.close() is result
            assert client.payloads == [{"model": "m", "input": "question"}]
            assert stream.pulls == 3 and stream.closes == 1
            assert len(clock_calls) == 5
        assert probe.wrapper_calls == 1
        probe.assert_disposed_and_discard()


@pytest.mark.parametrize("base", [2**54, -(2**54)])
@pytest.mark.parametrize("options, expected_usage", [
    ({}, {"input_tokens": 5, "output_tokens": 3, "cached_tokens": 2}),
    ({"include_usage_details": True}, {
        "input_tokens": 5, "output_tokens": 3, "cached_tokens": 2,
        "total_tokens": 19, "reasoning_tokens": 1,
    }),
])
def test_large_integer_samples_preserve_complete_elapsed_snapshot(base, options, expected_usage):
    marker = "FAKE-PRIVATE-BODY"
    clock = RecordingClock(base, base + 1, base + 3, base + 5)
    turn = TurnTelemetry(clock=clock, **options)
    turn.record({"type": "response.created", "response": {"id": marker}})
    turn.record({"type": "response.output_text.delta", "delta": marker})
    turn.record({"type": "response.completed", "response": {
        "output": marker, "usage": {
            "input_tokens": 5, "output_tokens": 3,
            "input_tokens_details": {"cached_tokens": 2},
            "total_tokens": 19, "output_tokens_details": {"reasoning_tokens": 1},
        },
    }})
    assert turn.snapshot() == {
        "status": "completed", "time_to_first_event_seconds": 1,
        "time_to_first_text_seconds": 3, "total_latency_seconds": 5,
        "usage": expected_usage, "event_count": 3,
        "event_counts": {"response.created": 1, "response.output_text.delta": 1,
                         "response.completed": 1},
    }
    assert clock.calls == 4
    assert_content_free_json(turn.snapshot(), marker)


@pytest.mark.parametrize("start, event, terminal, expected_first, expected_total", [
    (2**54, 2**54, 2**54, 0, 0),
    (float(2**54), 2**54 + 1, 2**54 + 3, 1, 3),
    (2**54 + 1, float(2**54 + 4), float(2**54 + 8), 3, 7),
    (float(-(2**54)), -(2**54) + 1, -(2**54) + 3, 1, 3),
    # Float samples have already rounded away the caller's one-second intent.
    (float(2**54), float(2**54 + 1), float(2**54 + 3), 0, 4),
])
def test_repeated_and_mixed_samples_use_supplied_numeric_precision(
        start, event, terminal, expected_first, expected_total):
    turn = collector(start, event, terminal)
    turn.record({"type": "response.output_text.delta", "delta": "text"})
    turn.finish("cancelled")
    assert turn.snapshot() == {
        "status": "cancelled", "time_to_first_event_seconds": expected_first,
        "time_to_first_text_seconds": expected_first, "total_latency_seconds": expected_total,
        "usage": {"input_tokens": None, "output_tokens": None, "cached_tokens": None},
        "event_count": 1, "event_counts": {"response.output_text.delta": 1},
    }
    assert_content_free_json(turn.snapshot())


@pytest.mark.parametrize("options, unknown_usage", [
    ({}, {"input_tokens": None, "output_tokens": None, "cached_tokens": None}),
    ({"include_usage_details": True}, {
        "input_tokens": None, "output_tokens": None, "cached_tokens": None,
        "total_tokens": None, "reasoning_tokens": None,
    }),
])
@pytest.mark.parametrize("accepted_prefix", [False, True])
@pytest.mark.parametrize("operation", ["terminal", "text", "private_event", "finish"])
@pytest.mark.parametrize("recovery", ["terminal", "finish"])
def test_large_clock_regressions_preserve_state_and_original_accepted_boundary(
        options, unknown_usage, accepted_prefix, operation, recovery):
    base = 2**54
    boundary = base + 5 if accepted_prefix else base
    times = [base] + ([boundary] if accepted_prefix else [])
    clock = RecordingClock(*times, boundary - 1, boundary - 1, boundary)
    turn = TurnTelemetry(clock=clock, **options)
    if accepted_prefix:
        turn.record({"type": "response.created"})
    expected_before = {
        "status": "in_progress",
        "time_to_first_event_seconds": 5 if accepted_prefix else None,
        "time_to_first_text_seconds": None, "total_latency_seconds": None,
        "usage": unknown_usage, "event_count": 1 if accepted_prefix else 0,
        "event_counts": {"response.created": 1} if accepted_prefix else {},
    }
    assert turn.snapshot() == expected_before
    event_marker, body_marker = "FAKE-PRIVATE-EVENT", "FAKE-PRIVATE-BODY"
    event = {
        "terminal": {"type": "response.completed", "response": {
            "id": body_marker, "output": body_marker, "usage": {
                "input_tokens": 5, "total_tokens": 19,
                "output_tokens_details": {"reasoning_tokens": 1},
            },
        }},
        "text": {"type": "response.output_text.delta", "delta": body_marker},
        "private_event": {"type": event_marker, "body": body_marker},
    }.get(operation)
    for attempt in (1, 2):
        with pytest.raises(ValueError) as caught:
            if operation == "finish":
                turn.finish("completed")
            else:
                turn.record(event)
        assert str(caught.value) == "clock must return nondecreasing finite elapsed seconds"
        assert event_marker not in str(caught.value)
        assert body_marker not in str(caught.value)
        assert turn.snapshot() == expected_before
        assert clock.calls == 1 + accepted_prefix + attempt
        assert_content_free_json(turn.snapshot(), event_marker, body_marker)
    # The repeated rejected sample must not replace the last accepted boundary.
    # Equality at that original boundary remains a valid deliberate continuation.
    if recovery == "terminal":
        turn.record({"type": "response.completed"})
    else:
        turn.finish("cancelled")
    counts = {"response.created": 1} if accepted_prefix else {}
    if recovery == "terminal":
        counts["response.completed"] = 1
    assert turn.snapshot() == {
        "status": "completed" if recovery == "terminal" else "cancelled",
        "time_to_first_event_seconds": 5 if accepted_prefix else (
            0 if recovery == "terminal" else None),
        "time_to_first_text_seconds": None,
        "total_latency_seconds": 5 if accepted_prefix else 0,
        "usage": unknown_usage,
        "event_count": int(accepted_prefix) + int(recovery == "terminal"),
        "event_counts": counts,
    }
    assert clock.calls == 4 + accepted_prefix
    assert_content_free_json(turn.snapshot(), event_marker, body_marker)


def test_real_streaming_turn_preserves_large_integer_timings_and_raw_evidence():
    marker = "FAKE-PRIVATE-BODY"
    events = [
        {"type": "response.created", "response": {
            "id": "resp-large", "status": "in_progress", "metadata": marker,
        }},
        {"type": "response.output_text.delta", "item_id": "msg-1",
         "output_index": 0, "content_index": 0, "delta": "Hello \u96ea"},
        {"type": "response.completed", "response": {
            "id": "resp-large", "status": "completed", "output": [{
                "id": "msg-1", "type": "message", "role": "assistant",
                "status": "completed", "content": [{
                    "type": "output_text", "text": "Hello \u96ea",
                }],
            }], "usage": {"input_tokens": 5, "output_tokens": 3,
                         "input_tokens_details": {"cached_tokens": 2}},
        }},
    ]
    original = json.loads(json.dumps(events, ensure_ascii=False))

    class DictionaryStream:
        def __init__(self):
            self.events = iter(events)
            self.closes = 0

        def __iter__(self):
            return self

        def __next__(self):
            return next(self.events)

        def close(self):
            self.closes += 1

    class Client:
        def __init__(self):
            self.payloads = []

        def stream(self, payload):
            self.payloads.append(payload)
            return stream

        def dispatch(self, *args, **kwargs):
            pytest.fail("streamed turn must not dispatch")

    stream, client = DictionaryStream(), Client()
    clock = RecordingClock(2**54, 2**54 + 1, 2**54 + 3, 2**54 + 5)
    turn = StreamingTurn(client, {"model": "m", "input": "question"}, clock=clock)
    result = turn.run()
    assert result.status == result.terminal_status == "completed"
    assert result.error is result.cleanup_error is None
    assert result.raw_evidence == tuple(original)
    assert events == original
    assert [(item.event.text, item.event.complete) for item in result.output_events
            if item.event.kind == "assistant"] == [("Hello \u96ea", False), ("Hello \u96ea", True)]
    assert result.telemetry == {
        "status": "completed", "time_to_first_event_seconds": 1,
        "time_to_first_text_seconds": 3, "total_latency_seconds": 5,
        "usage": {"input_tokens": 5, "output_tokens": 3, "cached_tokens": 2},
        "event_count": 3,
        "event_counts": {"response.created": 1, "response.output_text.delta": 1,
                         "response.completed": 1},
    }
    assert client.payloads == [{"model": "m", "input": "question"}]
    assert stream.closes == 1
    assert clock.calls == 4
    assert_content_free_json(result.telemetry, marker)
    json.dumps(result.raw_evidence, ensure_ascii=False, allow_nan=False).encode("utf-8", "strict")


class ObservedDeltaMapping(Mapping):
    """Expose lookup callbacks and traversal without replacing Mapping.get."""

    def __init__(self, contents, *, on_delta=None, error=None):
        self.contents = contents
        self.on_delta = on_delta
        self.error = error
        self.reads = []
        self.iterations = 0
        self.length_reads = 0

    def __getitem__(self, key):
        self.reads.append(key)
        if key == "delta":
            if self.on_delta is not None:
                self.on_delta()
            if self.error is not None:
                raise self.error
        return self.contents[key]

    def __iter__(self):
        self.iterations += 1
        return iter(self.contents)

    def __len__(self):
        self.length_reads += 1
        return len(self.contents)


@pytest.mark.parametrize("options", [{}, {"include_usage_details": True}])
@pytest.mark.parametrize("accepted_prefix", [False, True])
@pytest.mark.parametrize("recovery", ["terminal", "local"])
def test_failed_delta_lookup_preserves_state_and_clock_for_exact_continuation(
        options, accepted_prefix, recovery):
    clock = RecordingClock(10, 10.25, 10.5, 11)
    turn = TurnTelemetry(clock=clock, **options)
    unknown_usage = {"input_tokens": None, "output_tokens": None, "cached_tokens": None}
    if options:
        unknown_usage.update(total_tokens=None, reasoning_tokens=None)
    if accepted_prefix:
        turn.record({"type": "response.created"})
    preceding = {
        "status": "in_progress",
        "time_to_first_event_seconds": 0.25 if accepted_prefix else None,
        "time_to_first_text_seconds": None, "total_latency_seconds": None,
        "usage": unknown_usage, "event_count": 1 if accepted_prefix else 0,
        "event_counts": {"response.created": 1} if accepted_prefix else {},
    }
    assert turn.snapshot() == preceding
    observed = []
    sentinel = LookupError("delta lookup unavailable")
    contents = {"type": "response.output_text.delta", "delta": "private text",
                "unrelated": {"private": "metadata"}}
    event = ObservedDeltaMapping(
        contents, error=sentinel,
        on_delta=lambda: observed.append((turn.snapshot(), clock.calls)),
    )
    with pytest.raises(LookupError) as caught:
        turn.record(event)
    assert caught.value is sentinel
    assert turn.snapshot() == preceding
    assert clock.calls == 1 + accepted_prefix
    assert observed == [(preceding, 1 + accepted_prefix)]
    assert event.reads == ["type", "delta"]
    assert event.iterations == event.length_reads == 0
    assert contents == {"type": "response.output_text.delta", "delta": "private text",
                        "unrelated": {"private": "metadata"}}

    if not accepted_prefix:
        turn.record({"type": "response.created"})
    before_text = {
        "status": "in_progress", "time_to_first_event_seconds": 0.25,
        "time_to_first_text_seconds": None, "total_latency_seconds": None,
        "usage": unknown_usage, "event_count": 1,
        "event_counts": {"response.created": 1},
    }
    observed_text = []
    valid_contents = {"type": "response.output_text.delta", "delta": "accepted text",
                      "unrelated": "private metadata"}
    valid = ObservedDeltaMapping(
        valid_contents,
        on_delta=lambda: observed_text.append((turn.snapshot(), clock.calls)),
    )
    turn.record(valid)
    assert observed_text == [(before_text, 2)]
    assert valid.reads == ["type", "delta"]
    assert valid.iterations == valid.length_reads == 0
    assert valid_contents == {"type": "response.output_text.delta", "delta": "accepted text",
                              "unrelated": "private metadata"}
    counts = {"response.created": 1, "response.output_text.delta": 1}
    if recovery == "terminal":
        turn.record({"type": "response.completed", "response": {"usage": {
            "input_tokens": 5, "output_tokens": 3, "total_tokens": 8,
            "output_tokens_details": {"reasoning_tokens": 2},
        }}})
        expected_usage = {"input_tokens": 5, "output_tokens": 3, "cached_tokens": None}
        if options:
            expected_usage.update(total_tokens=8, reasoning_tokens=2)
        counts["response.completed"] = 1
    else:
        turn.finish("failed")
        expected_usage = unknown_usage
    assert turn.snapshot() == {
        "status": "completed" if recovery == "terminal" else "failed",
        "time_to_first_event_seconds": 0.25, "time_to_first_text_seconds": 0.5,
        "total_latency_seconds": 1, "usage": expected_usage,
        "event_count": 3 if recovery == "terminal" else 2, "event_counts": counts,
    }
    assert clock.calls == 4
    assert "private" not in json.dumps(turn.snapshot(), allow_nan=False)


@pytest.mark.parametrize("mapping_type", [MappingProxyType, UserDict])
@pytest.mark.parametrize("options", [{}, {"include_usage_details": True}])
def test_standard_mapping_events_and_nested_usage_remain_supported(mapping_type, options):
    turn = TurnTelemetry(clock=iter([10, 10.25, 10.5, 11]).__next__, **options)
    turn.record(mapping_type({"type": "response.created"}))
    turn.record(mapping_type({"type": "response.output_text.delta", "delta": "text"}))
    turn.record(mapping_type({"type": "response.completed", "response": mapping_type({
        "usage": mapping_type({
            "input_tokens": 5, "output_tokens": 3, "total_tokens": 8,
            "output_tokens_details": mapping_type({"reasoning_tokens": 2}),
        }),
    })}))
    usage = {"input_tokens": 5, "output_tokens": 3, "cached_tokens": None}
    if options:
        usage.update(total_tokens=8, reasoning_tokens=2)
    assert turn.snapshot() == {
        "status": "completed", "time_to_first_event_seconds": 0.25,
        "time_to_first_text_seconds": 0.5, "total_latency_seconds": 1,
        "usage": usage, "event_count": 3,
        "event_counts": {"response.created": 1, "response.output_text.delta": 1,
                         "response.completed": 1},
    }


@pytest.mark.parametrize("options", [{}, {"include_usage_details": True}])
@pytest.mark.parametrize("finalization", ["terminal", "local"])
def test_finalized_deliveries_read_only_type_and_keep_first_outcome(options, finalization):
    turn = TurnTelemetry(clock=iter([10, 10.25, 10.5, 11]).__next__, **options)
    if finalization == "terminal":
        turn.record({"type": "response.completed"})
    else:
        turn.finish("cancelled")
    usage = {"input_tokens": None, "output_tokens": None, "cached_tokens": None}
    if options:
        usage.update(total_tokens=None, reasoning_tokens=None)
    for event_type in ["response.output_text.delta", "response.failed"]:
        event = ObservedDeltaMapping(
            {"type": event_type, "delta": "ignored", "response": "ignored"},
            error=LookupError("ignored delta must not be read"),
        )
        turn.record(event)
        assert event.reads == ["type"]
        assert event.iterations == event.length_reads == 0
    counts = {"response.output_text.delta": 1, "response.failed": 1}
    if finalization == "terminal":
        counts["response.completed"] = 1
    assert turn.snapshot() == {
        "status": "completed" if finalization == "terminal" else "cancelled",
        "time_to_first_event_seconds": 0.25 if finalization == "terminal" else None,
        "time_to_first_text_seconds": None, "total_latency_seconds": 0.25,
        "usage": usage, "event_count": 3 if finalization == "terminal" else 2,
        "event_counts": counts,
    }


def test_exact_stream_timings_counts_and_reported_usage():
    turn = collector(10, 10.25, 10.5, 10.75, 11, 11.5, 12)
    turn.record({"type": "response.created", "response": {"created_at": 999999}})
    turn.record({"type": "response.output_text.delta", "delta": ""})
    turn.record({"type": "response.function_call_arguments.delta", "delta": "{}"})
    turn.record({"type": "response.output_text.delta", "delta": "Hello"})
    turn.record({"type": "response.output_text.delta", "delta": " world"})
    turn.record({"type": "response.completed", "response": {"usage": {
        "input_tokens": 120, "output_tokens": 17,
        "input_tokens_details": {"cached_tokens": 80},
    }}})
    assert turn.snapshot() == {
        "status": "completed",
        "time_to_first_event_seconds": 0.25,
        "time_to_first_text_seconds": 1.0,
        "total_latency_seconds": 2.0,
        "usage": {"input_tokens": 120, "output_tokens": 17, "cached_tokens": 80},
        "event_count": 6,
        "event_counts": {
            "response.created": 1, "response.output_text.delta": 3,
            "response.function_call_arguments.delta": 1, "response.completed": 1,
        },
    }


def test_unused_and_in_progress_snapshots_do_not_read_clock_or_invent_completion():
    turn = collector(0, 0)
    assert turn.snapshot() == {
        "status": "in_progress", "time_to_first_event_seconds": None,
        "time_to_first_text_seconds": None, "total_latency_seconds": None,
        "usage": {"input_tokens": None, "output_tokens": None, "cached_tokens": None},
        "event_count": 0, "event_counts": {},
    }
    turn.record({"type": "response.output_text.delta", "delta": "x"})
    assert turn.snapshot()["time_to_first_event_seconds"] == 0
    assert turn.snapshot()["time_to_first_text_seconds"] == 0
    assert turn.snapshot()["total_latency_seconds"] is None
    assert turn.snapshot()["status"] == "in_progress"


@pytest.mark.parametrize("ignored_delta", [None, "", 7, False, [], {}])
def test_only_nonempty_output_text_deltas_establish_first_text(ignored_delta):
    turn = collector(0, 1, 2, 3, 4, 5)
    turn.record({"type": "response.output_text.delta", "delta": ignored_delta})
    turn.record({"type": "response.output_text.done", "text": "full text"})
    turn.record({"type": "response.refusal.delta", "delta": "refusal"})
    turn.record({"type": "response.reasoning_summary_text.delta", "delta": "summary"})
    assert turn.snapshot()["time_to_first_text_seconds"] is None
    turn.record({"type": "response.output_text.delta", "delta": " "})
    assert turn.snapshot()["time_to_first_text_seconds"] == 5


@pytest.mark.parametrize("event_type, expected", [
    ("response.completed", "completed"), ("response.failed", "failed"),
    ("response.cancelled", "cancelled"), ("response.incomplete", "incomplete"),
    ("error", "failed"),
])
def test_terminal_outcomes_are_distinct_and_do_not_require_text(event_type, expected):
    turn = collector(20, 23)
    turn.record({"type": event_type})
    result = turn.snapshot()
    assert result["status"] == expected
    assert result["time_to_first_event_seconds"] == 3
    assert result["time_to_first_text_seconds"] is None
    assert result["total_latency_seconds"] == 3
    assert result["usage"] == {"input_tokens": None, "output_tokens": None, "cached_tokens": None}


@pytest.mark.parametrize("response, expected", [
    (None, {"input_tokens": None, "output_tokens": None, "cached_tokens": None}),
    ({}, {"input_tokens": None, "output_tokens": None, "cached_tokens": None}),
    ({"usage": None}, {"input_tokens": None, "output_tokens": None, "cached_tokens": None}),
    ({"usage": {"input_tokens": 5}}, {"input_tokens": 5, "output_tokens": None, "cached_tokens": None}),
    ({"usage": {"output_tokens": 0, "input_tokens_details": None}},
     {"input_tokens": None, "output_tokens": 0, "cached_tokens": None}),
    ({"usage": {"input_tokens_details": {"cached_tokens": 0}}},
     {"input_tokens": None, "output_tokens": None, "cached_tokens": 0}),
])
def test_missing_partial_and_zero_usage_remain_distinguishable(response, expected):
    turn = collector(0, 1)
    turn.record({"type": "response.completed", "response": response})
    assert turn.snapshot()["usage"] == expected


def test_duplicate_and_conflicting_terminals_count_deliveries_without_rewriting_outcome():
    turn = collector(0, 2, 3, 4, 5)
    event = {"type": "response.completed", "response": {"usage": {"input_tokens": 4}}}
    turn.record(event)
    event["response"]["usage"]["input_tokens"] = 999
    turn.record(event)
    turn.record({"type": "response.failed", "response": {"usage": "ignored after terminal"}})
    turn.record({"type": "response.output_text.delta", "delta": "late"})
    turn.finish("cancelled")
    assert turn.snapshot() == {
        "status": "completed", "time_to_first_event_seconds": 2,
        "time_to_first_text_seconds": None, "total_latency_seconds": 2,
        "usage": {"input_tokens": 4, "output_tokens": None, "cached_tokens": None},
        "event_count": 4,
        "event_counts": {"response.completed": 2, "response.failed": 1, "response.output_text.delta": 1},
    }


@pytest.mark.parametrize("status", ["completed", "failed", "cancelled", "incomplete"])
def test_explicit_local_finish_without_provider_terminal(status):
    turn = collector(4, 4.5, 6, 7)
    turn.record({"type": "response.output_text.delta", "delta": "partial"})
    turn.finish(status)
    turn.finish("completed")  # Must not sample time or overwrite the first outcome.
    turn.record({"type": "response.completed", "response": {"usage": {"output_tokens": 9}}})
    result = turn.snapshot()
    assert result["status"] == status
    assert result["total_latency_seconds"] == 2
    assert result["time_to_first_text_seconds"] == 0.5
    assert result["usage"] == {"input_tokens": None, "output_tokens": None, "cached_tokens": None}
    assert result["event_count"] == 2


def test_local_cancellation_before_any_event_does_not_manufacture_first_event():
    turn = collector(1, 1.25)
    turn.finish("cancelled")
    result = turn.snapshot()
    assert result["time_to_first_event_seconds"] is None
    assert result["time_to_first_text_seconds"] is None
    assert result["total_latency_seconds"] == 0.25
    assert result["event_count"] == 0


def test_interleaved_turns_and_mutated_snapshots_are_isolated():
    first, second = collector(0, 1, 5), collector(10, 12, 14)
    first.record({"type": "response.created"})
    second.record({"type": "response.output_text.delta", "delta": "x"})
    original = first.snapshot()
    edited = first.snapshot()
    edited["event_counts"]["response.created"] = 100
    edited["usage"]["input_tokens"] = 99
    edited["status"] = "completed"
    assert first.snapshot() == original
    first.finish("failed")
    second.record({"type": "response.completed", "response": {"usage": {"output_tokens": 2}}})
    assert original["status"] == "in_progress"
    assert first.snapshot()["total_latency_seconds"] == 5
    assert first.snapshot()["time_to_first_text_seconds"] is None
    assert second.snapshot()["total_latency_seconds"] == 4
    assert second.snapshot()["time_to_first_text_seconds"] == 2
    assert first.snapshot()["usage"]["output_tokens"] is None
    assert second.snapshot()["usage"]["output_tokens"] == 2


def test_snapshots_exclude_content_credentials_arbitrary_event_names_and_usage_fields():
    marker = "FAKE-PRIVATE-CONTENT"
    turn = collector(0, 1, 2, 3, 4)
    turn.record({"type": marker, "api_key": marker, "prompt": marker})
    turn.record({"type": "response.function_call_arguments.delta", "delta": marker})
    turn.record({"type": "response.output_text.delta", "delta": marker})
    turn.record({"type": "response.failed", "error": {"message": marker}, "response": {
        "id": marker, "output": marker, "usage": {"input_tokens": 1, marker: marker},
    }})
    result = turn.snapshot()
    encoded = json.dumps(result, allow_nan=False)
    assert marker not in encoded
    assert json.loads(encoded) == result
    assert result["event_counts"]["other"] == 1


def test_unknown_event_names_share_one_bounded_counter():
    turn = TurnTelemetry(clock=lambda: 1)
    for index in range(1000):
        turn.record({"type": f"unknown.{index}"})
    assert turn.snapshot()["event_counts"] == {"other": 1000}
    assert turn.snapshot()["event_count"] == 1000


@pytest.mark.parametrize("event", [None, [], "private"])
def test_non_mapping_events_are_rejected(event):
    turn = collector(0)
    with pytest.raises(TypeError, match="event must be a mapping"):
        turn.record(event)
    assert turn.snapshot()["event_count"] == 0


@pytest.mark.parametrize("event", [{}, {"type": ""}, {"type": 7}])
def test_missing_or_invalid_types_are_rejected_without_sampling_time(event):
    turn = collector(0)
    with pytest.raises(ValueError, match="event type"):
        turn.record(event)
    assert turn.snapshot()["event_count"] == 0


@pytest.mark.parametrize("response", [
    "FAKE-PRIVATE-CONTENT", {"usage": []}, {"usage": {"input_tokens_details": []}},
    {"usage": {"input_tokens": -1}}, {"usage": {"output_tokens": True}},
    {"usage": {"input_tokens": 1.5}}, {"usage": {"output_tokens": float("nan")}},
    {"usage": {"input_tokens_details": {"cached_tokens": "FAKE-PRIVATE-CONTENT"}}},
])
def test_invalid_terminal_usage_is_atomic_and_errors_do_not_echo_payloads(response):
    turn = collector(0, 2)
    before = turn.snapshot()
    with pytest.raises(ValueError) as error:
        turn.record({"type": "response.completed", "response": response})
    assert "FAKE-PRIVATE-CONTENT" not in str(error.value)
    assert turn.snapshot() == before
    turn.finish("failed")
    assert turn.snapshot()["total_latency_seconds"] == 2


@pytest.mark.parametrize("value", [True, "private", None, float("nan"), float("inf"), 10**400])
def test_invalid_initial_clock_values_are_rejected(value):
    with pytest.raises(ValueError, match="clock must return"):
        TurnTelemetry(clock=lambda: value)


@pytest.mark.parametrize("method", ["record", "finish"])
@pytest.mark.parametrize("invalid", [
    9, float("nan"), float("inf"), -float("inf"), "private", True, False,
    10**400, -(10**400),
])
def test_invalid_later_clock_values_leave_state_unchanged(method, invalid):
    turn = collector(10, invalid, 12)
    before = turn.snapshot()
    with pytest.raises(ValueError, match="clock must return"):
        if method == "record":
            turn.record({"type": "response.created"})
        else:
            turn.finish("failed")
    assert turn.snapshot() == before
    turn.finish("cancelled")
    assert turn.snapshot()["total_latency_seconds"] == 2


def test_clock_cannot_regress_after_a_successful_event():
    turn = collector(10, 12, 11)
    turn.record({"type": "response.created"})
    before = turn.snapshot()
    with pytest.raises(ValueError, match="nondecreasing"):
        turn.record({"type": "response.completed"})
    assert turn.snapshot() == before


@pytest.mark.parametrize("start, end", [
    (-1e308, 1e308), (-(10**308), 10**308),
    (-1e308, 10**308), (-(10**308), 1e308),
])
@pytest.mark.parametrize("method", ["record", "finish"])
def test_overflowing_elapsed_time_is_not_json_compatible_and_is_rejected(start, end, method):
    turn = collector(start, end, start)
    before = turn.snapshot()
    with pytest.raises(ValueError, match="finite elapsed"):
        if method == "record":
            turn.record({"type": "response.completed"})
        else:
            turn.finish("failed")
    assert turn.snapshot() == before
    assert_content_free_json(turn.snapshot())
    turn.finish("cancelled")
    assert turn.snapshot() == {
        "status": "cancelled", "time_to_first_event_seconds": None,
        "time_to_first_text_seconds": None, "total_latency_seconds": 0,
        "usage": {"input_tokens": None, "output_tokens": None, "cached_tokens": None},
        "event_count": 0, "event_counts": {},
    }


def test_invalid_clock_and_final_status_are_visible():
    with pytest.raises(TypeError, match="clock must be callable"):
        TurnTelemetry(clock=1)
    turn = collector(0)
    with pytest.raises(ValueError, match="status must be"):
        turn.finish("success")
    assert turn.snapshot()["status"] == "in_progress"


@pytest.mark.parametrize("method", ["record", "finish"])
def test_clock_failure_is_propagated_without_publishing_completion(method):
    sentinel = RuntimeError("clock unavailable")

    def broken_clock():
        yield 0
        raise sentinel

    turn = TurnTelemetry(clock=broken_clock().__next__)
    before = turn.snapshot()
    with pytest.raises(RuntimeError, match="clock unavailable") as caught:
        if method == "record":
            turn.record({"type": "response.completed"})
        else:
            turn.finish("completed")
    assert caught.value is sentinel
    assert turn.snapshot() == before


def test_documented_example_runs_with_exact_metrics():
    guide = Path(__file__).resolve().parents[1] / "docs" / "telemetry.md"
    example = guide.read_text(encoding="utf-8").split("```python\n", 1)[1].split("```", 1)[0]
    namespace = {}
    exec(compile(example, str(guide), "exec"), namespace)
    assert namespace["metrics"]["usage"] == {
        "input_tokens": 120, "output_tokens": 17, "cached_tokens": 80,
    }


def detailed_collector(*times):
    return TurnTelemetry(clock=iter(times).__next__, include_usage_details=True)


@pytest.mark.parametrize("value", [None, 0, 1, "private", [], {}])
def test_usage_details_option_requires_bool_before_sampling_clock(value):
    samples = []
    with pytest.raises(TypeError, match="include_usage_details must be a bool"):
        TurnTelemetry(clock=lambda: samples.append(0), include_usage_details=value)
    assert samples == []


@pytest.mark.parametrize("options", [{}, {"include_usage_details": False}])
@pytest.mark.parametrize("extra_usage", [
    {"total_tokens": 8, "output_tokens_details": {"reasoning_tokens": 2}},
    {"total_tokens": True, "output_tokens_details": []},
    {"total_tokens": "private", "output_tokens_details": {"reasoning_tokens": -1}},
])
def test_default_mode_does_not_read_or_validate_detailed_usage(options, extra_usage):
    turn = TurnTelemetry(clock=iter([0, 1]).__next__, **options)
    turn.record({"type": "response.completed", "response": {"usage": {
        "input_tokens": 5, "output_tokens": 3, **extra_usage,
    }}})
    assert turn.snapshot() == {
        "status": "completed", "time_to_first_event_seconds": 1,
        "time_to_first_text_seconds": None, "total_latency_seconds": 1,
        "usage": {"input_tokens": 5, "output_tokens": 3, "cached_tokens": None},
        "event_count": 1, "event_counts": {"response.completed": 1},
    }


@pytest.mark.parametrize("event_type, status", [
    ("response.completed", "completed"), ("response.failed", "failed"),
    ("response.incomplete", "incomplete"), ("response.cancelled", "cancelled"),
    ("error", "failed"),
])
def test_detailed_usage_copies_first_terminal_reports_without_content(event_type, status):
    marker = "FAKE-PRIVATE-CONTENT"
    turn = detailed_collector(10, 11, 12)
    turn.record({"type": "response.created", "response": {"usage": {
        "total_tokens": marker, "output_tokens_details": marker,
    }}})
    turn.record({"type": event_type, "error": {"message": marker}, "response": {
        "id": marker, "output": marker, "usage": {
            "input_tokens": 5, "output_tokens": 3, "total_tokens": 8,
            "output_tokens_details": {"reasoning_tokens": 2, marker: marker},
            marker: marker,
        },
    }})
    result = turn.snapshot()
    assert result == {
        "status": status, "time_to_first_event_seconds": 1,
        "time_to_first_text_seconds": None, "total_latency_seconds": 2,
        "usage": {"input_tokens": 5, "output_tokens": 3, "cached_tokens": None,
                  "total_tokens": 8, "reasoning_tokens": 2},
        "event_count": 2, "event_counts": {"response.created": 1, event_type: 1},
    }
    assert marker not in json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("response, total, reasoning", [
    (None, None, None),
    ({}, None, None),
    ({"usage": None}, None, None),
    ({"usage": {"input_tokens": 5, "output_tokens": 3}}, None, None),
    ({"usage": {"total_tokens": None, "output_tokens_details": None}}, None, None),
    ({"usage": {"output_tokens_details": {"reasoning_tokens": None}}}, None, None),
    ({"usage": {"output_tokens_details": {}}}, None, None),
    ({"usage": {"total_tokens": 8}}, 8, None),
    ({"usage": {"output_tokens_details": {"reasoning_tokens": 2}}}, None, 2),
    ({"usage": {"total_tokens": 0, "output_tokens_details": {"reasoning_tokens": 0}}}, 0, 0),
    ({"usage": {"input_tokens": 5, "output_tokens": 3, "total_tokens": 99,
                "output_tokens_details": {"reasoning_tokens": 7}}}, 99, 7),
])
def test_detailed_usage_preserves_unknown_zero_and_independent_reports(response, total, reasoning):
    turn = detailed_collector(0, 1)
    turn.record({"type": "response.completed", "response": response})
    usage = turn.snapshot()["usage"]
    assert usage["total_tokens"] == total
    assert usage["reasoning_tokens"] == reasoning


@pytest.mark.parametrize("counter", ["total_tokens", "reasoning_tokens"])
@pytest.mark.parametrize("invalid", [-1, True, False, 1.5, float("nan"), float("inf"),
                                      "FAKE-PRIVATE-CONTENT", [], {}])
@pytest.mark.parametrize("recovery", ["terminal", "local"])
def test_invalid_detailed_counters_are_atomic_and_recoverable(counter, invalid, recovery):
    usage = {"input_tokens": 5, "output_tokens": 3, "total_tokens": 8,
             "output_tokens_details": {"reasoning_tokens": 2}}
    if counter == "total_tokens":
        usage[counter] = invalid
    else:
        usage["output_tokens_details"][counter] = invalid
    turn = detailed_collector(0, 1, 3)
    turn.record({"type": "response.output_text.delta", "delta": "partial"})
    before = turn.snapshot()
    with pytest.raises(ValueError, match="token counts") as error:
        turn.record({"type": "response.completed", "response": {"usage": usage}})
    assert "FAKE-PRIVATE-CONTENT" not in str(error.value)
    assert turn.snapshot() == before
    if recovery == "terminal":
        turn.record({"type": "response.incomplete", "response": {"usage": {
            "total_tokens": 8, "output_tokens_details": {"reasoning_tokens": 2},
        }}})
        assert turn.snapshot()["status"] == "incomplete"
        assert turn.snapshot()["usage"] == {
            "input_tokens": None, "output_tokens": None, "cached_tokens": None,
            "total_tokens": 8, "reasoning_tokens": 2,
        }
    else:
        turn.finish("failed")
        assert turn.snapshot()["status"] == "failed"
        assert turn.snapshot()["usage"] == {
            "input_tokens": None, "output_tokens": None, "cached_tokens": None,
            "total_tokens": None, "reasoning_tokens": None,
        }
    assert turn.snapshot()["total_latency_seconds"] == 3
    assert turn.snapshot()["time_to_first_text_seconds"] == 1
    assert turn.snapshot()["event_count"] == (2 if recovery == "terminal" else 1)


@pytest.mark.parametrize("details", [[], "FAKE-PRIVATE-CONTENT", 1, True])
def test_invalid_output_details_container_does_not_sample_time_or_change_state(details):
    turn = detailed_collector(0, 2)
    before = turn.snapshot()
    with pytest.raises(ValueError, match="output_tokens_details must be a mapping or None") as error:
        turn.record({"type": "response.failed", "response": {"usage": {
            "total_tokens": 8, "output_tokens_details": details,
        }}})
    assert "FAKE-PRIVATE-CONTENT" not in str(error.value)
    assert turn.snapshot() == before
    turn.finish("failed")
    assert turn.snapshot()["total_latency_seconds"] == 2
    assert turn.snapshot()["event_count"] == 0


def test_detailed_usage_is_detached_and_first_terminal_wins_over_late_malformed_usage():
    turn = detailed_collector(0, 1, 2, 3, 4)
    event = {"type": "response.completed", "response": {"usage": {
        "input_tokens": 5, "output_tokens": 3, "total_tokens": 8,
        "output_tokens_details": {"reasoning_tokens": 2},
    }}}
    turn.record(event)
    original = turn.snapshot()
    event["response"]["usage"]["total_tokens"] = 99
    event["response"]["usage"]["output_tokens_details"]["reasoning_tokens"] = 99
    edited = turn.snapshot()
    edited["usage"]["total_tokens"] = 100
    edited["usage"]["reasoning_tokens"] = 100
    assert turn.snapshot() == original
    turn.record(event)
    turn.record({"type": "response.failed", "response": {"usage": {
        "total_tokens": True, "output_tokens_details": [],
    }}})
    turn.record({"type": "response.incomplete", "response": {"usage": {
        "output_tokens_details": {"reasoning_tokens": "FAKE-PRIVATE-CONTENT"},
    }}})
    turn.finish("failed")
    assert turn.snapshot() == {
        "status": "completed", "time_to_first_event_seconds": 1,
        "time_to_first_text_seconds": None, "total_latency_seconds": 1,
        "usage": {"input_tokens": 5, "output_tokens": 3, "cached_tokens": None,
                  "total_tokens": 8, "reasoning_tokens": 2},
        "event_count": 4,
        "event_counts": {"response.completed": 2, "response.failed": 1,
                         "response.incomplete": 1},
    }


@pytest.mark.parametrize("status", ["completed", "failed", "cancelled", "incomplete"])
def test_detailed_usage_stays_unknown_after_local_finish_and_late_provider_reports(status):
    turn = detailed_collector(0, 1, 2, 3)
    assert turn.snapshot()["usage"] == {
        "input_tokens": None, "output_tokens": None, "cached_tokens": None,
        "total_tokens": None, "reasoning_tokens": None,
    }
    turn.finish(status)
    turn.finish("failed")
    turn.record({"type": "response.completed", "response": {"usage": {
        "total_tokens": 8, "output_tokens_details": {"reasoning_tokens": 2},
    }}})
    turn.record({"type": "response.failed", "response": {"usage": {
        "total_tokens": True, "output_tokens_details": [],
    }}})
    assert turn.snapshot() == {
        "status": status, "time_to_first_event_seconds": None,
        "time_to_first_text_seconds": None, "total_latency_seconds": 1,
        "usage": {"input_tokens": None, "output_tokens": None, "cached_tokens": None,
                  "total_tokens": None, "reasoning_tokens": None},
        "event_count": 2, "event_counts": {"response.completed": 1, "response.failed": 1},
    }


def test_documented_usage_details_example_reports_exact_counters():
    guide = Path(__file__).resolve().parents[1] / "docs" / "telemetry.md"
    example = guide.read_text(encoding="utf-8").split("```python\n")[2].split("```", 1)[0]
    namespace = {}
    exec(compile(example, str(guide), "exec"), namespace)
    assert namespace["metrics"]["usage"] == {
        "input_tokens": 5, "output_tokens": 3, "cached_tokens": None,
        "total_tokens": 8, "reasoning_tokens": 2,
    }


def test_summarize_reported_tool_round_usage(tmp_path):
    requests = []
    invocations = []
    observations = ToolObservations()
    tools = ToolRegistry(observe=observations)

    def lookup(order):
        invocations.append(order)
        return {"status": "shipped"}

    tools.register("lookup", "Look up an order", {
        "type": "object", "properties": {"order": {"type": "string"}},
        "required": ["order"], "additionalProperties": False,
    }, lookup)

    class OrderProvider:
        def stream(self, payload):
            requests.append(payload)
            if len(requests) == 1:
                identity = "lookup-request"
                output = {"type": "function_call", "id": "item-1", "status": "completed",
                          "name": "lookup", "call_id": "call-1", "arguments": '{"order":"A42"}'}
                usage = {"input_tokens": 7, "output_tokens": 2, "total_tokens": 9,
                         "input_tokens_details": {"cached_tokens": 0}}
            else:
                identity = "lookup-answer"
                output = {"type": "message", "id": "item-2", "status": "completed",
                          "role": "assistant", "content": [
                              {"type": "output_text", "text": "Order A42 shipped."}]}
                usage = {"input_tokens": 5, "output_tokens": 3, "total_tokens": 8,
                         "output_tokens_details": {"reasoning_tokens": 1}}
            yield {"type": "response.created", "response": {"id": identity, "status": "in_progress"}}
            yield {"type": "response.completed", "response": {
                "id": identity, "status": "completed", "output": [output], "usage": usage,
            }}

    path = tmp_path / "orders.sqlite"
    with TurnStore(path) as store:
        store.create_session("orders")
        runner = DurableStreamingTurnRunner(
            OrderProvider(), store, tools=tools, tool_observations=observations,
            include_usage_details=True,
        )
        runner.run("orders", "Where is A42?", max_tool_rounds=1)

    with TurnStore(path) as reopened:
        turn, = reopened.recover("orders")
    assert turn["status"] == "published"
    assert turn["response"]["messages"][-1]["content"] == "Order A42 shipped."
    retained = turn["response"]["telemetry"]["rounds"]
    assert [item["response_id"] for item in retained] == ["lookup-request", "lookup-answer"]
    assert [item["telemetry"]["usage"]["cached_tokens"] for item in retained] == [0, None]
    rounds = tuple((item["effect_id"], item["telemetry"]) for item in retained)
    before = deepcopy(retained)
    summary = summarize_usage(rounds, max_rounds=2)
    assert retained == before
    assert invocations == ["A42"]
    assert len(requests) == 2
    assert requests[1]["previous_response_id"] == "lookup-request"
    assert requests[1]["input"] == [{
        "type": "function_call_output", "call_id": "call-1", "output": '{"status":"shipped"}',
    }]
    assert summary == {
        "input_tokens": {"reported_subtotal": 12, "reporting_rounds": 2, "total": 12},
        "output_tokens": {"reported_subtotal": 5, "reporting_rounds": 2, "total": 5},
        "cached_tokens": {"reported_subtotal": 0, "reporting_rounds": 1, "total": None},
        "total_tokens": {"reported_subtotal": 17, "reporting_rounds": 2, "total": 17},
        "reasoning_tokens": {"reported_subtotal": 1, "reporting_rounds": 1, "total": None},
    }
    assert_content_free_json(summary, "A42", "shipped", "lookup-request", retained[0]["effect_id"])
    cached = summary["cached_tokens"]
    print(f"input={summary['input_tokens']['total']} cached_reports={cached['reporting_rounds']} "
          f"cached_total={json.dumps(cached['total'])} total={summary['total_tokens']['total']}")


def test_summary_keeps_unreported_totals_unknown_across_default_and_interrupted_rounds():
    first = detailed_collector(0, 1)
    first.record({"type": "response.completed", "response": {"usage": {
        "input_tokens": 4, "output_tokens": 2, "total_tokens": 6,
    }}})
    second = collector(0, 1)
    second.record({"type": "response.completed", "response": {"usage": {
        "input_tokens": 3, "output_tokens": 1, "total_tokens": 4,
    }}})
    rounds = (("first", first.snapshot()), ("second", second.snapshot()))
    summary = summarize_usage(rounds, max_rounds=2)
    assert summary["input_tokens"]["total"] == 7
    assert summary["output_tokens"]["total"] == 3
    assert summary["total_tokens"] == {"reported_subtotal": 6, "reporting_rounds": 1, "total": None}
    assert summary["cached_tokens"] == {"reported_subtotal": 0, "reporting_rounds": 0, "total": None}

    interrupted = detailed_collector(0, 1)
    interrupted.finish("cancelled")
    partial = summarize_usage(rounds + (("interrupted", interrupted.snapshot()),), max_rounds=3)
    assert partial["input_tokens"] == {"reported_subtotal": 7, "reporting_rounds": 2, "total": None}
    assert all(counter["total"] is None for counter in partial.values())


def test_summary_excludes_unrelated_content_and_distinguishes_empty_from_zero():
    empty = summarize_usage((), max_rounds=1)
    assert empty["input_tokens"] == {"reported_subtotal": 0, "reporting_rounds": 0, "total": None}
    snapshot = {"message": "private text", "usage": {"input_tokens": 0, "private key": 99}}
    summary = summarize_usage((("private ID", snapshot),), max_rounds=1)
    assert summary["input_tokens"] == {"reported_subtotal": 0, "reporting_rounds": 1, "total": 0}
    assert_content_free_json(summary, "private")


def test_summary_validates_identity_and_bound_before_counting_twice():
    snapshot = {"usage": {"input_tokens": 2}}
    with pytest.raises(ValueError, match="duplicate round ID"):
        summarize_usage((("same", snapshot), ("same", {})), max_rounds=2)
    with pytest.raises(ValueError, match="nonblank"):
        summarize_usage(((" ", snapshot),), max_rounds=1)
    with pytest.raises(ValueError, match="exceeds max_rounds"):
        summarize_usage((("first", None), ("second", snapshot)), max_rounds=1)
    with pytest.raises(ValueError, match="positive integer"):
        summarize_usage((), max_rounds=True)
    with pytest.raises(TypeError, match="tuple"):
        summarize_usage(iter(()), max_rounds=1)


@pytest.mark.parametrize("invalid", [True, -1, 1.0, "private text"])
def test_summary_rejects_invalid_reports_without_echoing_content(invalid):
    snapshot = {"usage": {"reasoning_tokens": invalid}}
    with pytest.raises(ValueError, match="^token counts must be nonnegative integers or None$"):
        summarize_usage((("private ID", snapshot),), max_rounds=1)
