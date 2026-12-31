"""Behavioral checks for the closeable streamed-turn composition."""

import copy
import gc
import inspect
import json
import operator
from contextlib import contextmanager
from dataclasses import asdict
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import count
from pathlib import Path
import subprocess
import sys
import threading
import traceback
from types import MethodType, SimpleNamespace, coroutine
import warnings

import pytest

from plaino.cancellation import CancellationRequested, CancellationToken
from plaino.session import ToolObservations, TurnError, TurnRunner
from plaino.store import TurnStore
from plaino.tools import ToolRegistry
from plaino.streaming_turn import (
    StreamedResponsesClient, StreamingTurnError,
    StreamingTurn, StreamingTurnLimits, compose_streamed_turn,
    run_streaming_turn, stream_turn,
)


@pytest.fixture(scope="module", autouse=True)
def collect_prior_test_resources():
    # Warning checks below force collection of their own deferred resources.
    # Collect unreachable resources from earlier modules first, while pytest
    # still owns warning reporting, so their finalizers cannot pollute those
    # checks (notably sqlite3.Connection ResourceWarning on Python 3.13).
    gc.collect()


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


def detailed_completed(text="Hello"):
    event = completed(text)
    event["response"]["usage"].update({
        "total_tokens": 9, "output_tokens_details": {"reasoning_tokens": 1},
    })
    return event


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


class ReaderStream:
    """Retain a separate reader; close releases only the wrapper's resources."""

    def __init__(self, reader, releases, *, acquisition_error=None, close_error=None):
        self.reader = reader
        self.releases = releases
        self.acquisition_error = acquisition_error
        self.close_error = close_error
        self.acquisitions = 0

    def __iter__(self):
        self.acquisitions += 1
        if self.acquisition_error is not None:
            raise self.acquisition_error
        return self.reader

    def close(self):
        self.releases.append("wrapper")
        if self.close_error is not None:
            raise self.close_error


class TrackedReader(ProviderStream):
    def __init__(self, events, releases, *, error=None, close_error=None):
        super().__init__(events, error=error)
        self.releases = releases
        self.close_error = close_error

    def close(self):
        super().close()
        self.releases.append("reader")
        if self.close_error is not None:
            raise self.close_error


def test_completed_turn_releases_distinct_file_reader_before_return(tmp_path):
    path = tmp_path / "events.jsonl"
    values = [created(), delta("Checking notes"), completed("Use Python 3.14")]
    path.write_text("".join(json.dumps(event) + "\n" for event in [
        *values, completed("Must not be pulled"),
    ]), encoding="utf-8")
    releases = []

    class FileReader:
        def __init__(self):
            self.file = path.open(encoding="utf-8")
            self.pulls = 0

        def __iter__(self):
            return self

        def __next__(self):
            self.pulls += 1
            return json.loads(next(self.file))

        def close(self):
            releases.append("reader")
            self.file.close()

    reader = FileReader()
    stream = ReaderStream(reader, releases)
    observed = []
    turn = StreamingTurn(Client(stream), {"model": "m"}, origin="provider-a",
                         turn="turn-a", on_output=observed.append)
    try:
        result = turn.run()
        assert reader.file.closed  # Strong references rule out GC as cleanup.
        assert releases == ["reader", "wrapper"]
        assert result.status == result.terminal_status == "completed"
        assert result.error is result.cleanup_error is None
        assert result.response_id == "resp-1"
        assert result.raw_evidence == tuple(values)
        answer = result.output_events[-1]
        assert answer.event.text == "Use Python 3.14" and answer.event.complete
        assert (answer.response_id, answer.item_id, answer.output_index,
                answer.content_index) == ("resp-1", "msg-1", 0, 0)
        assert asdict(answer.event.reference) == {
            "origin": "provider-a", "turn": "turn-a", "sequence": None,
            "source": "events/2/response/output/0/content/0",
        }
        assert [item.event.reference.source for item in result.output_events] == [
            "events/0", "events/1", "events/2", "events/2/response/output/0",
            "events/2/response/output/0/content/0",
        ]
        assert turn.run() is turn.close() is result
        assert len(observed) == 5
        assert stream.acquisitions == 1 and reader.pulls == 3
        assert releases == ["reader", "wrapper"]
        # Windows permits immediate reuse only after the consumed file closes.
        path.rename(tmp_path / "released.jsonl")
    finally:
        reader.file.close()


@pytest.mark.parametrize("mode,status,category,pulls", [
    ("eof", "partial", None, 2),
    ("malformed", "failed", "malformed_event", 2),
    ("cancelled", "cancelled", "cancelled", 1),
    ("observer", "failed", "output_callback_failure", 1),
    ("iteration", "failed", "transport_failure", 2),
])
def test_distinct_reader_is_released_on_each_nonterminal_exit(mode, status, category, pulls):
    releases, observed = [], []
    cancellation = threading.Event()
    primary = ConnectionError("private iteration error")
    reader = TrackedReader(
        [delta("Earlier preview"), *([None, completed()] if mode == "malformed" else [])],
        releases, error=primary if mode == "iteration" else None,
    )
    stream = ReaderStream(reader, releases)

    def observe(output):
        observed.append(output)
        if mode == "cancelled":
            cancellation.set()
        if mode == "observer":
            raise RuntimeError("private observer error")

    turn = StreamingTurn(Client(stream), {"model": "m"}, cancellation=cancellation,
                         on_output=observe)
    result = turn.run()
    assert result.status == status and result.error == category
    assert result.cleanup_error is None and result.terminal_status is None
    assert result.raw_evidence == (delta("Earlier preview"),)
    assert result.output_events[-1].event.text == "Earlier preview"
    assert not result.output_events[-1].event.complete
    assert result.telemetry["event_count"] == 1
    assert turn.run() is turn.close() is result
    assert stream.acquisitions == reader.close_count == len(observed) == 1
    assert reader.pull_count == pulls
    assert releases == ["reader", "wrapper"]


def test_iterator_acquisition_failure_releases_only_the_wrapper():
    releases = []
    primary = RuntimeError("private acquisition error")
    reader = TrackedReader([completed()], releases)
    stream = ReaderStream(reader, releases, acquisition_error=primary,
                          close_error=OSError("private cleanup error"))
    turn = StreamingTurn(Client(stream), {"model": "m"})
    with pytest.raises(RuntimeError) as caught:
        turn.run(raise_errors=True)
    assert caught.value is primary
    result = turn.result
    assert result.status == "failed" and result.error == "failed"
    assert result.cleanup_error == "stream_close_failure"
    assert result.raw_evidence == result.output_events == ()
    assert turn.run() is turn.close() is result
    assert stream.acquisitions == 1
    assert reader.pull_count == reader.close_count == 0
    assert releases == ["wrapper"]


def test_close_before_run_never_acquires_distinct_reader():
    releases = []
    reader = TrackedReader([completed()], releases)
    stream = ReaderStream(reader, releases, acquisition_error=AssertionError("must stay lazy"))
    turn = StreamingTurn(Client(stream), {"model": "m"})
    result = turn.close()
    assert result.status == "cancelled"
    assert result.raw_evidence == result.output_events == ()
    assert turn.run() is turn.close() is result
    assert stream.acquisitions == reader.pull_count == reader.close_count == 0
    assert releases == ["wrapper"]


@pytest.mark.parametrize("reader_fails,wrapper_fails", [(True, False), (False, True), (True, True)])
def test_distinct_cleanup_failures_preserve_terminal_and_attempt_both_releases(
    reader_fails, wrapper_fails,
):
    releases = []
    reader_error = OSError("private reader close") if reader_fails else None
    wrapper_error = RuntimeError("private wrapper close") if wrapper_fails else None
    reader = TrackedReader([completed("Use Python 3.14"), None], releases,
                           close_error=reader_error)
    stream = ReaderStream(reader, releases, close_error=wrapper_error)
    turn = StreamingTurn(Client(stream), {"model": "m"})
    with pytest.raises(type(reader_error or wrapper_error)) as caught:
        turn.run(raise_errors=True)
    assert caught.value is (reader_error or wrapper_error)
    result = turn.result
    assert result.status == "failed"
    assert result.error == result.cleanup_error == "stream_close_failure"
    assert result.terminal_status == result.telemetry["status"] == "completed"
    assert result.raw_evidence == (completed("Use Python 3.14"),)
    assert result.output_events[-1].event.text == "Use Python 3.14"
    assert result.usage == {"input_tokens": 7, "output_tokens": 2, "cached_tokens": 3}
    assert turn.close() is turn.run() is result
    assert stream.acquisitions == reader.pull_count == reader.close_count == 1
    assert releases == ["reader", "wrapper"]


@pytest.mark.parametrize("mode", ["iteration", "observer"])
def test_primary_error_survives_both_distinct_cleanup_failures(mode):
    releases = []
    primary = RuntimeError("private primary error")
    reader = TrackedReader([delta("Earlier preview")], releases,
                           error=primary if mode == "iteration" else None,
                           close_error=OSError("private reader close"))
    stream = ReaderStream(reader, releases, close_error=OSError("private wrapper close"))

    def observe(output):
        raise primary

    turn = StreamingTurn(Client(stream), {"model": "m"},
                         on_output=observe if mode == "observer" else None)
    with pytest.raises(RuntimeError) as caught:
        turn.run(raise_errors=True)
    assert caught.value is primary
    assert turn.result.raw_evidence == (delta("Earlier preview"),)
    assert turn.result.error == ("output_callback_failure" if mode == "observer" else "failed")
    assert turn.result.cleanup_error == "stream_close_failure"
    assert turn.result.telemetry["event_count"] == 1
    assert turn.close() is turn.run() is turn.result
    assert reader.pull_count == (1 if mode == "observer" else 2)
    assert releases == ["reader", "wrapper"]


@pytest.mark.parametrize("interrupt_at", ["iteration", "reader", "wrapper"])
def test_process_control_propagates_after_both_distinct_releases(interrupt_at):
    releases = []
    primary = KeyboardInterrupt()
    reader = TrackedReader(
        [delta("Earlier preview")], releases,
        error=primary if interrupt_at == "iteration" else None,
        close_error=primary if interrupt_at == "reader" else OSError("reader close"),
    )
    stream = ReaderStream(reader, releases,
                          close_error=primary if interrupt_at == "wrapper" else OSError("wrapper close"))
    turn = StreamingTurn(Client(stream), {"model": "m"})
    with pytest.raises(KeyboardInterrupt) as caught:
        turn.run()
    assert caught.value is primary
    assert turn.result.raw_evidence == (delta("Earlier preview"),)
    assert turn.result.cleanup_error == "stream_close_failure"
    assert turn.close() is turn.run() is turn.result
    assert stream.acquisitions == reader.close_count == 1 and reader.pull_count == 2
    assert releases == ["reader", "wrapper"]


def test_self_iterating_stream_is_acquired_and_released_once():
    class CountedStream(ProviderStream):
        acquisitions = 0

        def __iter__(self):
            self.acquisitions += 1
            return self

    stream = CountedStream([completed(), None])
    turn = StreamingTurn(Client(stream), {"model": "m"})
    result = turn.run()
    assert result.status == "completed"
    assert turn.close() is turn.run() is result
    assert stream.acquisitions == stream.pull_count == stream.close_count == 1


def test_distinct_iterator_without_close_keeps_existing_stream_contract():
    releases = []
    stream = ReaderStream(iter([completed(), None]), releases)
    result = StreamingTurn(Client(stream), {"model": "m"}).run()
    assert result.status == "completed" and result.cleanup_error is None
    assert stream.acquisitions == 1 and releases == ["wrapper"]


def test_output_observer_receives_admitted_preview_before_next_pull():
    observed = []

    class GatedStream(ProviderStream):
        def __next__(self):
            if self.index == 1:
                assert [item.event.text for item in observed] == ["Checking notes"]
            return super().__next__()

    values = [delta("Checking notes"), created(), completed("Use Python 3.14")]
    stream = GatedStream(values)

    def observe(output):
        assert stream.pull_count == output.input_index + 1
        assert asdict(output.event.reference) == {
            "origin": "provider-a", "turn": "turn-a", "sequence": None,
            "source": ("events/2/response/output/0/content/0"
                       if output.event.complete and output.event.kind == "assistant" else
                       "events/2/response/output/0" if output.item_id and output.input_index == 2
                       else f"events/{output.input_index}"),
        }
        observed.append(output)

    turn = StreamingTurn(Client(stream), {"model": "m"}, origin="provider-a", turn="turn-a",
                         on_output=observe)
    result = turn.run()
    assert result.status == "completed"
    assert [item.input_index for item in observed] == [0, 1, 2, 2, 2]
    assert [item.response_id for item in observed] == ["response", "resp-1", "resp-1", "resp-1", "resp-1"]
    preview = observed[0]
    assert (preview.item_id, preview.output_index, preview.content_index) == ("msg-1", 0, 0)
    assert not preview.event.complete
    assert result.output_events[0].response_id == "resp-1"  # Binding never redelivers.
    assert observed[-1].event.text == "Use Python 3.14" and observed[-1].event.complete
    assert result.raw_evidence == tuple(values)
    assert stream.pull_count == 3 and stream.close_count == 1
    assert turn.run() is turn.close() is result
    assert len(observed) == 5


@pytest.mark.parametrize("details", [{"reason": "max_output_tokens"}, {}, False, 0, "", []])
def test_completed_with_incomplete_details_rejects_terminal_atomically(details):
    prefix = [created(), delta("Checking notes")]
    terminal = completed("Unfinished answer: 3.13.")
    terminal["response"]["incomplete_details"] = details
    observed = []
    stream = ProviderStream([*prefix, terminal, completed("Never pull")])
    turn = StreamingTurn(Client(stream), {"model": "m"}, on_output=observed.append)
    result = turn.run()
    assert (result.status, result.error, result.terminal_status) == ("failed", "malformed_event", None)
    assert result.response_id == "resp-1"
    assert result.raw_evidence == tuple(prefix)
    assert tuple(observed) == result.output_events
    assert not any(output.event.complete for output in observed)
    assert result.telemetry["status"] == "failed"
    assert result.telemetry["event_count"] == 2
    assert result.telemetry["usage"]["input_tokens"] is None
    assert stream.close_count == 1 and stream.pull_count == 3
    assert turn.run() is turn.close() is result
    assert stream.close_count == 1


@pytest.mark.parametrize("explicit_null", [False, True])
def test_completed_with_missing_or_null_incomplete_details_remains_complete(explicit_null):
    terminal = completed("Current version: 3.14.")
    if explicit_null:
        terminal["response"]["incomplete_details"] = None
    stream = ProviderStream([created(), terminal])
    result = StreamingTurn(Client(stream), {"model": "m"}).run()
    assert result.status == result.terminal_status == "completed"
    assert result.raw_evidence == (created(), terminal)
    assert result.output_events[-1].event.text == "Current version: 3.14."
    assert result.output_events[-1].event.complete
    assert result.telemetry["event_count"] == 2
    assert result.telemetry["usage"]["input_tokens"] == 7
    assert stream.close_count == 1


def test_output_observer_nested_mutations_do_not_change_retained_evidence():
    values = [created(), delta("Checking notes"), completed("Use Python 3.14")]
    expected = copy.deepcopy(values)
    observed = []

    def mutate(output):
        observed.append(output)
        # Frozen records discourage edits; even deliberate nested mutation of
        # the callback's copy must not reach the evidence owner's records.
        object.__setattr__(output.event.reference, "origin", "changed")
        object.__setattr__(output.event, "text", "changed")
        object.__setattr__(output.event, "raw", "changed")

    result = StreamingTurn(Client(ProviderStream(values)), {"model": "m"},
                           on_output=mutate).run()
    assert result.status == "completed" and result.raw_evidence == tuple(expected)
    assert [item.event.text for item in result.output_events] == [
        None, "Checking notes", None, None, "Use Python 3.14",
    ]
    assert all(item.event.reference.origin == "responses" for item in result.output_events)
    assert [json.loads(item.event.raw) for item in result.output_events[:3]] == expected
    assert all(item.event.reference.origin == "changed" for item in observed)


@pytest.mark.parametrize("failure", ["adapter", "telemetry", "outputs", "characters", "raw"])
def test_rejected_input_never_reaches_output_observer(failure):
    first = delta("Checking notes")
    terminal = completed("Use Python 3.14")
    options = {}
    if failure == "adapter":
        terminal["response"]["output"][0]["id"] = "conflicting-item"
    elif failure == "telemetry":
        terminal["response"]["usage"]["input_tokens"] = -1
    elif failure == "outputs":
        options["max_output_events"] = 2  # Terminal's two outputs must fail together.
    elif failure == "characters":
        options["max_output_chars"] = len("Checking notes")
    else:
        options["max_raw_evidence_chars"] = len(json.dumps(first, separators=(",", ":")))
    observed = []
    stream = ProviderStream([first, terminal])
    turn = StreamingTurn(Client(stream), {"model": "m"}, on_output=observed.append,
                         limits=StreamingTurnLimits(**options))
    result = turn.run()
    assert result.status == "failed" and result.terminal_status is None
    assert result.raw_evidence == (first,)
    assert len(observed) == len(result.output_events) == 1
    assert observed[0].event.text == "Checking notes"
    assert result.telemetry["event_count"] == 1
    assert stream.close_count == 1
    assert turn.run() is result and len(observed) == 1


@pytest.mark.parametrize("definition", ["noncallable", "coroutine", "bound-generator", "partial-async-generator"])
def test_invalid_output_observer_rejected_before_clock_and_client_access(definition):
    entries = []
    callback = {
        "noncallable": lambda: 42,
        "coroutine": lambda: deferred_probe("coroutine", entries),
        "bound-generator": lambda: probe_form(deferred_probe("generator", entries), "bound"),
        "partial-async-generator": lambda: partial(deferred_probe("async-generator", entries)),
    }[definition]()

    class UntouchedClient:
        @property
        def stream(self):
            pytest.fail("client.stream accessed before callback admission")

    def clock():
        pytest.fail("clock accessed before callback admission")

    with pytest.raises(TypeError, match="on_output must be"):
        StreamingTurn(UntouchedClient(), {"model": "m"}, clock=clock, on_output=callback)
    assert entries == []


@pytest.mark.parametrize("failure", ["exception", "coroutine", "generator", "async-generator", "awaitable",
                                    "interrupt", "exit", "provider-exception", "terminal"])
def test_output_observer_failure_retains_admitted_event_and_closes_once(failure):
    entries, deliveries = [], []
    error = {"interrupt": KeyboardInterrupt(), "exit": SystemExit(7)}.get(
        failure, RuntimeError("private-callback-payload"))
    if failure == "provider-exception":
        from plaino.responses import ResponsesProviderError
        error = ResponsesProviderError(event=completed())

    class Awaitable:
        def __await__(self):
            entries.append("awaited")
            yield

    def observe(output):
        deliveries.append(output)
        if output.event.text != "Checking notes" and failure != "terminal":
            return
        if failure == "terminal" and not output.event.complete:
            return
        if failure in ("coroutine", "generator", "async-generator"):
            return deferred_probe(failure, entries)()
        if failure == "awaitable":
            return Awaitable()
        raise error

    values = [delta("Checking notes"), completed("Use Python 3.14")]
    stream = ProviderStream(values)
    turn = StreamingTurn(Client(stream), {"model": "m"}, on_output=observe)
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        if failure in ("interrupt", "exit"):
            with pytest.raises(type(error)) as caught:
                turn.run()
            assert caught.value is error
        else:
            result = turn.run()
            assert "private-callback-payload" not in repr(result)
        gc.collect()
    assert recorded == [] and entries == []
    result = turn.result
    assert result.status == "failed" and result.error == "output_callback_failure"
    assert result.cleanup_error is None
    assert result.raw_evidence == tuple(values if failure == "terminal" else values[:1])
    assert stream.pull_count == (2 if failure == "terminal" else 1)
    assert stream.close_count == 1
    count_before = len(deliveries)
    assert turn.run() is turn.close() is result and len(deliveries) == count_before


def test_output_observer_can_request_cancellation_before_next_pull():
    token = threading.Event()
    observed = []

    def observe(output):
        observed.append(output)
        token.set()

    stream = ProviderStream([delta("Checking notes"), completed("Use Python 3.14")])
    result = StreamingTurn(Client(stream), {"model": "m"}, cancellation=token,
                           on_output=observe).run()
    assert result.status == "cancelled" and result.terminal_status is None
    assert len(observed) == 1 and observed[0].event.text == "Checking notes"
    assert result.raw_evidence == (delta("Checking notes"),)
    assert stream.pull_count == stream.close_count == 1


def test_output_observer_raise_errors_preserves_primary_failure_after_failed_cleanup():
    error = ValueError("private-callback-payload")

    class BadClose(ProviderStream):
        def close(self):
            super().close()
            raise OSError("private-cleanup-payload")

    def fail(output):
        raise error

    stream = BadClose([delta("Checking notes"), completed()])
    turn = StreamingTurn(Client(stream), {"model": "m"}, on_output=fail)
    with pytest.raises(ValueError) as caught:
        turn.run(raise_errors=True)
    assert caught.value is error
    assert turn.result.error == "output_callback_failure"
    assert turn.result.cleanup_error == "stream_close_failure"
    assert turn.result.raw_evidence == (delta("Checking notes"),)
    assert "private-" not in repr(turn.result)
    assert stream.pull_count == stream.close_count == 1
    assert turn.close() is turn.run() is turn.result


def test_explicit_none_output_observer_preserves_default_result():
    values = [created(), delta("Checking notes"), completed("Use Python 3.14")]
    default = StreamingTurn(Client(ProviderStream(values)), {"model": "m"}, clock=collector()).run()
    explicit = StreamingTurn(Client(ProviderStream(values)), {"model": "m"}, clock=collector(),
                             on_output=None).run()
    assert explicit == default and explicit.status == "completed"


PROBE_DIAGNOSTIC = "cancellation probes must be synchronous"
PRIVATE_PROBE_MARKERS = (
    "fake-private-probe", "fake-private-body", "fake-private-request",
    "fake-private-finalizer",
)


def deferred_probe(kind, entries):
    async def coroutine(*args):
        entries.append("fake-private-body")

    async def async_generator(*args):
        entries.append("fake-private-body")
        yield True

    def generator(*args):
        entries.append("fake-private-body")
        yield True

    return {"coroutine": coroutine, "async-generator": async_generator,
            "generator": generator}[kind]


def probe_form(probe, form):
    class CallableProbe:
        __call__ = probe

    class PropertyCall:
        @property
        def __call__(self):
            return probe

    class PropertyPartial(partial):
        @property
        def __call__(self):
            return probe

    class CallableDescriptor(CallableProbe):
        def __get__(self, instance, owner=None):
            return self

    class BoundProbe:
        check = probe

    class BindingDescriptor(CallableProbe):
        def __get__(self, instance, owner=None):
            return self if instance is None else MethodType(self, instance)

    class BindingOwner:
        check = BindingDescriptor()

    class NestedBindingDescriptor(BindingDescriptor):
        __call__ = BindingDescriptor()

    class NestedBoundCallable:
        __call__ = NestedBindingDescriptor()

    class PartialProbe(partial):
        pass

    def nested(implementation):
        inner = PartialProbe(implementation)
        # A populated instance dictionary prevents Python's partial flattening.
        inner.marker = "caller-owned"
        return partial(inner)

    return {
        "direct": lambda: probe,
        "bound": lambda: BoundProbe().check,
        "callable": CallableProbe,
        "partial": lambda: partial(probe),
        "partial-callable": lambda: partial(CallableProbe()),
        "nested-partial": lambda: nested(CallableProbe()),
        "descriptor": CallableDescriptor,
        "partial-descriptor": lambda: partial(CallableDescriptor()),
        "nested-partial-descriptor": lambda: nested(CallableDescriptor()),
        "bound-descriptor": lambda: BindingOwner().check,
        "partial-bound-descriptor": lambda: partial(BindingOwner().check),
        "nested-partial-bound-descriptor": lambda: nested(BindingOwner().check),
        "nested-bound-callable": NestedBoundCallable,
        "partial-nested-bound-callable": lambda: partial(NestedBoundCallable()),
        "nested-partial-nested-bound-callable": lambda: nested(NestedBoundCallable()),
        "property-call": PropertyCall,
        "partial-property-call": lambda: partial(PropertyCall()),
        "nested-partial-property-call": lambda: nested(PropertyCall()),
        "property-partial-override": lambda: PropertyPartial(lambda: False),
    }[form]()


def cancellation_at(path, probe):
    if path == "predicate":
        return probe
    token = type("ProbeToken", (), {})()
    setattr(token, path, probe)
    return token


def assert_probe_diagnostic(error):
    assert type(error) is TypeError
    assert str(error) == PROBE_DIAGNOSTIC
    assert repr(error) == f"TypeError('{PROBE_DIAGNOSTIC}')"
    assert error.__cause__ is None and error.__suppress_context__
    rendered = "".join(traceback.format_exception(error))
    for marker in PRIVATE_PROBE_MARKERS:
        assert marker not in rendered
    assert "RuntimeError:" not in rendered


@pytest.mark.parametrize("path", ["checkpoint", "is_set", "predicate"])
@pytest.mark.parametrize("kind", ["coroutine", "async-generator", "generator"])
@pytest.mark.parametrize("form", [
    "direct", "bound", "callable", "partial", "partial-callable", "nested-partial",
    "descriptor", "partial-descriptor", "nested-partial-descriptor",
    "bound-descriptor", "partial-bound-descriptor", "nested-partial-bound-descriptor",
    "nested-bound-callable", "partial-nested-bound-callable",
    "nested-partial-nested-bound-callable",
    "property-call", "partial-property-call", "nested-partial-property-call",
    "property-partial-override",
])
@pytest.mark.parametrize("immediate_close", [False, True])
def test_deferred_probes_reject_before_clock_or_stream(
    path, kind, form, immediate_close, capsys, caplog,
):
    entries, samples, turns, results = [], [], [], []
    probe = probe_form(deferred_probe(kind, entries), form)
    if "nested-bound-callable" in form:
        # Establish the fixture's effective Python invocation independently.
        # Do not retain intermediate descriptor-bound methods: their temporary
        # identities may be reused as admission follows the nested bindings.
        witness = probe()
        assert {"coroutine": inspect.iscoroutine,
                "async-generator": inspect.isasyncgen,
                "generator": inspect.isgenerator}[kind](witness)
        if kind != "async-generator":
            witness.close()
        del witness
    token = cancellation_at(path, probe)
    payload = {"model": "m", "input": ["fake-private-request"]}
    original = copy.deepcopy(payload)
    original_input = payload["input"]
    stream = ProviderStream([created(), completed()])
    client = Client(stream)

    def clock():
        samples.append(0)
        return 0

    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        with pytest.raises(TypeError) as caught:
            try:
                raise RuntimeError("fake-private-probe")
            except RuntimeError:
                turns.append(StreamingTurn(client, payload, cancellation=token, clock=clock))
                results.append(turns[-1].close() if immediate_close else turns[-1].run())
        assert_probe_diagnostic(caught.value)
        gc.collect()
    assert recorded == []
    assert samples == entries == turns == results == client.payloads == []
    assert client.stream_constructions == stream.pull_count == stream.close_count == 0
    assert payload == original and payload["input"] is original_input
    assert capsys.readouterr() == ("", "") and caplog.text == ""


@pytest.mark.parametrize("path", ["checkpoint", "is_set", "predicate"])
@pytest.mark.parametrize("form", [
    "direct", "bound", "callable", "partial", "partial-callable", "nested-partial",
    "descriptor", "partial-descriptor", "nested-partial-descriptor",
    "bound-descriptor", "partial-bound-descriptor", "nested-partial-bound-descriptor",
    "nested-bound-callable", "partial-nested-bound-callable",
    "nested-partial-nested-bound-callable",
    "property-call", "partial-property-call", "nested-partial-property-call",
    "property-partial-override",
    "partial-override", "event", "token",
])
def test_synchronous_probes_preserve_complete_evidence(path, form):
    from plaino.cancellation import CancellationToken

    calls = []

    def synchronous(*args):
        calls.append("probe")
        # A checkpoint's ordinary return is ignored, even if truthy.
        return path == "checkpoint"

    if form == "partial-override":
        class SynchronousPartial(partial):
            __call__ = synchronous

        probe = SynchronousPartial(deferred_probe("coroutine", []))
    elif form == "event":
        probe = threading.Event().is_set
    elif form == "token":
        probe = CancellationToken().checkpoint
    else:
        probe = probe_form(synchronous, form)
    events = [created(), delta("Preview"), completed("Final answer")]
    original = copy.deepcopy(events)
    stream = ProviderStream(events)
    client = Client(stream)
    result = StreamingTurn(client, {"model": "m", "input": "labels"},
                           cancellation=cancellation_at(path, probe), clock=collector()).run()
    assert result.status == result.terminal_status == "completed"
    assert result.error is result.cleanup_error is None
    assert result.raw_evidence == tuple(original) and events == original
    assert result.output_events[1].event.text == "Preview"
    assert result.output_events[-1].event.text == "Final answer"
    assert result.output_events[-1].event.complete
    assert result.telemetry["event_count"] == 3
    assert result.usage == {"input_tokens": 7, "output_tokens": 2, "cached_tokens": 3}
    assert calls == ([] if form in ("event", "token") else ["probe"] * 6)
    assert client.stream_constructions == stream.close_count == 1
    assert stream.pull_count == 3


@pytest.mark.parametrize("path", ["checkpoint", "is_set", "predicate"])
@pytest.mark.parametrize("wrapped", [False, True])
def test_call_descriptor_uses_instance_binding_instead_of_class_access(path, wrapped):
    entries, calls, bindings = [], [], []

    def synchronous():
        calls.append("probe")
        return path == "checkpoint"

    class CallDescriptor:
        def __get__(self, instance, owner=None):
            bindings.append(instance)
            return deferred_probe("coroutine", entries) if instance is None else synchronous

    class Probe:
        __call__ = CallDescriptor()

    class PartialProbe(partial):
        __call__ = CallDescriptor()

    probe = PartialProbe(deferred_probe("generator", entries)) if wrapped else Probe()
    # Special-method lookup must also ignore an instance attribute of this name.
    probe.__call__ = deferred_probe("async-generator", entries)
    events = [created(), delta("Preview"), completed("Final answer")]
    stream = ProviderStream(events)
    client = Client(stream)
    turn = StreamingTurn(client, {"input": "labels"},
                         cancellation=cancellation_at(path, probe), clock=collector())
    try:
        assert calls == entries == []
        result = turn.run(raise_errors=True)
        assert result.status == result.terminal_status == "completed"
        assert result.error is result.cleanup_error is None
        assert result.raw_evidence == tuple(events)
        assert result.output_events[1].event.text == "Preview"
        assert result.output_events[-1].event.text == "Final answer"
        assert result.output_events[-1].event.complete
        assert result.telemetry["event_count"] == 3
        assert result.usage == {"input_tokens": 7, "output_tokens": 2, "cached_tokens": 3}
        assert calls == ["probe"] * 6 and entries == []
        assert bindings and all(instance is probe for instance in bindings)
        assert client.stream_constructions == stream.close_count == 1
        assert stream.pull_count == 3
        assert turn.run() is turn.close() is result
    finally:
        turn.close()


def test_checkpoint_excludes_unused_deferred_fallbacks_and_truth_testing():
    calls, entries = [], []

    class NoTruth:
        def __bool__(self):
            pytest.fail("checkpoint return must not be tested for truth")

    class Token:
        def checkpoint(self):
            calls.append("checkpoint")
            return NoTruth()

        @property
        def is_set(self):
            pytest.fail("effective checkpoint excludes fallback lookup")

        __call__ = deferred_probe("coroutine", entries)

    result = StreamingTurn(Client(ProviderStream([completed()])), {"input": "labels"},
                           cancellation=Token()).run()
    assert result.status == "completed"
    assert calls == ["checkpoint", "checkpoint"] and entries == []


@pytest.mark.parametrize("kind", ["coroutine", "async-generator", "generator"])
@pytest.mark.parametrize("form", [
    "direct", "nested-bound-callable", "partial-nested-bound-callable",
    "nested-partial-nested-bound-callable",
])
def test_synchronous_checkpoint_ignores_deferred_event_and_predicate(kind, form):
    entries, calls = [], []
    unused = probe_form(deferred_probe(kind, entries), form)

    class Token:
        def checkpoint(self):
            calls.append("checkpoint")

        is_set = unused
        __call__ = unused

    events = [created(), completed("Answer")]
    result = StreamingTurn(Client(ProviderStream(events)), {"input": "labels"},
                           cancellation=Token()).run()
    assert result.status == "completed" and result.raw_evidence == tuple(events)
    assert entries == [] and calls == ["checkpoint"] * 4


@pytest.mark.parametrize("kind", ["coroutine", "async-generator", "generator"])
@pytest.mark.parametrize("path", ["checkpoint", "is_set", "predicate"])
@pytest.mark.parametrize("nested", [False, True])
def test_partial_subclass_effective_call_overrides_wrapped_synchronous_function(kind, path, nested):
    entries = []

    class DeferredPartial(partial):
        __call__ = deferred_probe(kind, entries)

    probe = DeferredPartial(lambda: False)
    if nested:
        probe.marker = "caller-owned"
        probe = partial(probe)
    client = Client(ProviderStream([completed()]))
    with pytest.raises(TypeError) as caught:
        StreamingTurn(client, {"input": "labels"},
                      cancellation=cancellation_at(path, probe))
    assert_probe_diagnostic(caught.value)
    assert entries == [] and client.stream_constructions == 0


def shadowed_partial(target, shadow, lookup, nested, lookups):
    class PropertyPartial(partial):
        @property
        def func(self):
            lookups.append("func")
            return shadow

    class AttributePartial(partial):
        def __getattribute__(self, name):
            if name == "func":
                lookups.append("func")
                return shadow
            return super().__getattribute__(name)

    owner = PropertyPartial if lookup == "property" else AttributePartial
    probe = owner(target)
    # Keep the outer native partial from flattening away the subclass instance.
    probe.marker = "caller-owned"
    return partial(probe) if nested else probe


@pytest.mark.parametrize("path", ["checkpoint", "is_set", "predicate"])
@pytest.mark.parametrize("kind", ["coroutine", "async-generator", "generator"])
@pytest.mark.parametrize("lookup", ["property", "getattribute"])
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("immediate_close", [False, True])
def test_shadowed_partial_deferred_target_rejects_before_boundaries(
    path, kind, lookup, nested, immediate_close, capsys, caplog,
):
    entries, shadow_calls, lookups, samples, turns, results = [], [], [], [], [], []

    def shadow():
        shadow_calls.append("shadow")
        return False

    probe = shadowed_partial(deferred_probe(kind, entries), shadow, lookup, nested, lookups)
    stream = ProviderStream([created(), completed()])
    client = Client(stream)
    payload = {"input": ["fake-private-request"]}
    original = copy.deepcopy(payload)
    original_input = payload["input"]

    def clock():
        samples.append(0)
        return 0

    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        # Independently establish what native partial invocation actually does.
        witness = probe()
        assert {"coroutine": inspect.iscoroutine,
                "async-generator": inspect.isasyncgen,
                "generator": inspect.isgenerator}[kind](witness)
        if kind != "async-generator":
            witness.close()
        del witness
        with pytest.raises(TypeError) as caught:
            try:
                raise RuntimeError("fake-private-probe")
            except RuntimeError:
                turns.append(StreamingTurn(client, payload,
                                           cancellation=cancellation_at(path, probe), clock=clock))
                results.append(turns[-1].close() if immediate_close else turns[-1].run())
        assert_probe_diagnostic(caught.value)
        gc.collect()
    assert recorded == []
    assert entries == shadow_calls == lookups == samples == turns == results == client.payloads == []
    assert client.stream_constructions == stream.pull_count == stream.close_count == 0
    assert payload == original and payload["input"] is original_input
    assert capsys.readouterr() == ("", "") and caplog.text == ""


@pytest.mark.parametrize("path", ["checkpoint", "is_set", "predicate"])
@pytest.mark.parametrize("shadow_kind", ["coroutine", "async-generator", "generator"])
@pytest.mark.parametrize("lookup", ["property", "getattribute"])
@pytest.mark.parametrize("nested", [False, True])
def test_shadowed_partial_synchronous_target_preserves_complete_evidence(
    path, shadow_kind, lookup, nested,
):
    calls, entries, lookups, samples = [], [], [], []

    def target():
        calls.append("probe")
        return path == "checkpoint"

    probe = shadowed_partial(target, deferred_probe(shadow_kind, entries), lookup, nested, lookups)
    assert probe() is (path == "checkpoint")
    assert calls == ["probe"]
    calls.clear()
    events = [created(), delta("Earlier preview"), completed("Final answer")]
    original = copy.deepcopy(events)
    stream = ProviderStream(events)
    client = Client(stream)

    def clock():
        samples.append(float(len(samples)))
        return samples[-1]

    turn = StreamingTurn(client, {"input": "labels"},
                         cancellation=cancellation_at(path, probe), clock=clock)
    try:
        assert calls == entries == lookups == []
        assert samples == [0.0] and turn.result is None
        result = turn.run(raise_errors=True)
        assert result.status == result.terminal_status == "completed"
        assert result.error is result.cleanup_error is None
        assert result.raw_evidence == tuple(original) and events == original
        assert [json.loads(item.event.raw) for item in result.output_events[:3]] == original
        assert result.output_events[1].event.text == "Earlier preview"
        assert result.output_events[-1].event.text == "Final answer"
        assert result.output_events[-1].event.complete
        assert result.telemetry["event_count"] == 3
        assert result.usage == {"input_tokens": 7, "output_tokens": 2, "cached_tokens": 3}
        assert calls == ["probe"] * 6 and entries == lookups == []
        assert client.stream_constructions == stream.close_count == 1
        assert stream.pull_count == 3
        assert samples == [0.0, 1.0, 2.0, 3.0]
        assert turn.run() is turn.close() is result
    finally:
        turn.close()


@pytest.mark.parametrize("kind", ["event", "token", "wrapped-instance"])
def test_ordinary_token_objects_and_synchronous_wrappers_are_admitted(kind):
    from plaino.cancellation import CancellationToken

    calls, entries = [], []

    class Wrapped:
        # Metadata is not the implementation invoked by Python.
        __wrapped__ = deferred_probe("coroutine", entries)

        def __call__(self):
            calls.append("wrapper")
            return False

    token = {"event": threading.Event, "token": CancellationToken,
             "wrapped-instance": Wrapped}[kind]()
    result = StreamingTurn(Client(ProviderStream([completed("Answer")])),
                           {"input": "labels"}, cancellation=token).run()
    assert result.status == "completed" and result.raw_evidence == (completed("Answer"),)
    assert entries == []
    assert calls == (["wrapper", "wrapper"] if kind == "wrapped-instance" else [])


@pytest.mark.parametrize("path", ["checkpoint", "is_set", "predicate"])
@pytest.mark.parametrize("form", [
    "class", "bound-native", "wrapped-native-callable", "partial-class",
    "nested-partial-native-callable", "nested-partial-class",
])
def test_native_synchronous_probes_terminate_inspection_and_complete(path, form):
    event = threading.Event()
    native_methodcaller = operator.methodcaller("is_set")
    probe = {
        "class": bool,
        "bound-native": False.__bool__,
        "wrapped-native-callable": partial(native_methodcaller, event),
        "partial-class": partial(bool),
        "nested-partial-native-callable": partial(partial(native_methodcaller, event)),
        "nested-partial-class": partial(partial(bool)),
    }[form]
    events = [created(), delta("Native probe"), completed("Complete")]
    expected = copy.deepcopy(events)
    stream = ProviderStream(events)
    client = Client(stream)
    clock_samples = []

    def clock():
        clock_samples.append(len(clock_samples))
        return float(clock_samples[-1])

    result = StreamingTurn(client, {"input": "labels"},
                           cancellation=cancellation_at(path, probe),
                           clock=clock).run()

    assert result.status == result.terminal_status == "completed"
    assert result.error is result.cleanup_error is None
    assert result.raw_evidence == tuple(expected) and events == expected
    assert result.output_events[1].event.text == "Native probe"
    assert result.output_events[-1].event.text == "Complete"
    assert result.output_events[-1].event.complete is True
    assert result.telemetry["event_count"] == 3
    assert client.stream_constructions == stream.close_count == 1
    assert stream.pull_count == 3
    assert clock_samples


@pytest.mark.parametrize("event_value", [False, True])
def test_event_precedes_predicate_with_ordinary_truth_semantics(event_value):
    calls = []

    class Truth:
        def __init__(self, name, value):
            self.name, self.value = name, value

        def __bool__(self):
            calls.append(self.name)
            return self.value

    class Token:
        checkpoint = None

        def is_set(self):
            calls.append("event")
            return Truth("event truth", event_value)

        def __call__(self):
            calls.append("predicate")
            return Truth("predicate truth", True)

    stream = ProviderStream([completed()])
    result = StreamingTurn(Client(stream), {"input": "labels"}, cancellation=Token()).run()
    assert result.status == result.error == "cancelled"
    assert calls == (["event", "event truth"] if event_value else
                     ["event", "event truth", "predicate", "predicate truth"])
    assert stream.pull_count == 0 and stream.close_count == 1


def test_potential_predicate_rejects_even_with_synchronous_event():
    entries, samples = [], []

    class Token:
        def is_set(self):
            pytest.fail("admission must not poll the event")

        __call__ = deferred_probe("generator", entries)

    client = Client(ProviderStream([completed()]))
    with pytest.raises(TypeError) as caught:
        StreamingTurn(client, {"input": "labels"}, cancellation=Token(),
                      clock=lambda: samples.append(0))
    assert_probe_diagnostic(caught.value)
    assert entries == samples == [] and client.stream_constructions == 0


@pytest.mark.parametrize("kind", ["coroutine", "async-generator", "generator"])
def test_deferred_event_rejects_before_synchronous_predicate(kind):
    entries, calls = [], []

    class Token:
        checkpoint = None
        is_set = deferred_probe(kind, entries)

        def __call__(self):
            calls.append("predicate")
            return False

    client = Client(ProviderStream([completed()]))
    with pytest.raises(TypeError) as caught:
        StreamingTurn(client, {"input": "labels"}, cancellation=Token())
    assert_probe_diagnostic(caught.value)
    assert entries == calls == [] and client.stream_constructions == 0


class GuardedProbeStream(ProviderStream):
    def __init__(self, prefix, *, cleanup_failure=False):
        super().__init__([*prefix, completed("Must not be pulled")])
        self.allowed_pulls = len(prefix)
        self.cleanup_failure = cleanup_failure

    def __next__(self):
        assert self.pull_count < self.allowed_pulls, "pulled following provider evidence"
        return super().__next__()

    def close(self):
        super().close()
        if self.cleanup_failure:
            raise OSError("fake-private-request")


@pytest.mark.parametrize("path", ["checkpoint", "is_set", "predicate"])
@pytest.mark.parametrize("kind", ["coroutine", "async-generator", "generator", "awaitable"])
@pytest.mark.parametrize("prefix", [False, True], ids=["before-pull", "after-prefix"])
@pytest.mark.parametrize("raise_errors", [False, True])
def test_hidden_deferred_returns_fail_with_exact_prior_evidence(
    path, kind, prefix, raise_errors, capsys, caplog,
):
    entries, calls, samples = [], [], []
    earlier = [created(), delta("Earlier preview")] if prefix else []
    stream = GuardedProbeStream(earlier)
    client = Client(stream)
    native = deferred_probe(kind, entries) if kind != "awaitable" else None

    class Awaitable:
        def __await__(self):
            entries.append("fake-private-body")
            yield

        def __bool__(self):
            pytest.fail("deferred return must not be tested for truth")

    def wrapper():
        calls.append("fake-private-probe")
        if len(calls) == 2 * len(earlier) + 1:
            return Awaitable() if native is None else native()
        return False

    def clock():
        samples.append(float(len(samples)))
        return samples[-1]

    payload = {"model": "m", "input": ["fake-private-request"]}
    original = copy.deepcopy(payload)
    turn = StreamingTurn(client, payload, cancellation=cancellation_at(path, wrapper), clock=clock)
    assert turn.result is None
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        try:
            raise RuntimeError("fake-private-probe")
        except RuntimeError:
            if raise_errors:
                with pytest.raises(TypeError) as caught:
                    turn.run(raise_errors=True)
                assert_probe_diagnostic(caught.value)
            else:
                turn.run()
        gc.collect()
    assert recorded == [] and entries == []
    result = turn.result
    assert result.status == result.telemetry["status"] == "failed"
    assert result.error == "invalid_cancellation" and result.cleanup_error is None
    assert result.terminal_status is None
    assert result.raw_evidence == tuple(earlier)
    assert [json.loads(item.event.raw) for item in result.output_events] == earlier
    assert [item.event.reference.source for item in result.output_events] == [
        f"events/{index}" for index in range(len(earlier))
    ]
    assert not any(item.event.complete for item in result.output_events)
    if prefix:
        assert result.output_events[1].event.text == "Earlier preview"
    assert result.telemetry == {
        "status": "failed", "time_to_first_event_seconds": 1.0 if prefix else None,
        "time_to_first_text_seconds": 2.0 if prefix else None,
        "total_latency_seconds": 3.0 if prefix else 1.0,
        "event_count": len(earlier),
        "event_counts": {"response.created": 1, "response.output_text.delta": 1} if prefix else {},
        "usage": {"input_tokens": None, "output_tokens": None, "cached_tokens": None},
    }
    assert payload == original
    assert turn.run() is turn.run(raise_errors=True) is turn.close() is turn.result is result
    assert len(calls) == 2 * len(earlier) + 1
    assert len(samples) == len(earlier) + 2
    assert client.stream_constructions == stream.close_count == 1
    assert stream.pull_count == len(earlier)
    assert capsys.readouterr() == ("", "") and caplog.text == ""


@pytest.mark.parametrize("path", ["checkpoint", "is_set", "predicate"])
@pytest.mark.parametrize("kind", ["generator", "coroutine"])
@pytest.mark.parametrize("failing_finalizer", [False, True])
@pytest.mark.parametrize("prefix", [False, True], ids=["before-pull", "after-prefix"])
@pytest.mark.parametrize("raise_errors", [False, True])
def test_started_deferred_returns_keep_finalization_caller_owned(
    path, kind, failing_finalizer, prefix, raise_errors, capsys, caplog,
):
    entries, finalizations, calls, samples = [], [], [], []
    earlier = [created(), delta("Earlier preview")] if prefix else []
    stream = GuardedProbeStream(earlier, cleanup_failure=failing_finalizer)
    client = Client(stream)

    def generator():
        entries.append("fake-private-body")
        try:
            yield
        finally:
            finalizations.append("fake-private-finalizer")
            if failing_finalizer:
                raise ValueError("fake-private-finalizer")

    class Pause:
        def __await__(self):
            yield

    async def coroutine():
        entries.append("fake-private-body")
        try:
            await Pause()
        finally:
            finalizations.append("fake-private-finalizer")
            if failing_finalizer:
                raise ValueError("fake-private-finalizer")

    # The synchronous wrapper starts and retains its resource. Rejection must
    # neither resume it nor take over its eventual caller-owned finalization.
    owned = []

    def wrapper():
        calls.append("fake-private-probe")
        if len(calls) == 2 * len(earlier) + 1:
            value = generator() if kind == "generator" else coroutine()
            owned.append(value)
            assert value.send(None) is None
            return value
        return False

    def clock():
        samples.append(float(len(samples)))
        return samples[-1]

    payload = {"model": "m", "input": ["fake-private-request"]}
    original = copy.deepcopy(payload)
    turn = StreamingTurn(client, payload, cancellation=cancellation_at(path, wrapper), clock=clock)
    try:
        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always")
            try:
                raise RuntimeError("fake-private-probe")
            except RuntimeError:
                if raise_errors:
                    with pytest.raises(TypeError) as caught:
                        turn.run(raise_errors=True)
                    assert_probe_diagnostic(caught.value)
                else:
                    turn.run()
            gc.collect()
        assert recorded == []
        assert finalizations == [] and entries == ["fake-private-body"]
        if kind == "generator":
            assert inspect.getgeneratorstate(owned[0]) == inspect.GEN_SUSPENDED
        else:
            assert inspect.getcoroutinestate(owned[0]) == inspect.CORO_SUSPENDED
        result = turn.result
        assert result.status == result.telemetry["status"] == "failed"
        assert result.error == "invalid_cancellation" and result.terminal_status is None
        assert result.cleanup_error == ("stream_close_failure" if failing_finalizer else None)
        assert result.raw_evidence == tuple(earlier)
        assert [json.loads(item.event.raw) for item in result.output_events] == earlier
        assert not any(item.event.complete for item in result.output_events)
        if prefix:
            assert result.output_events[1].event.text == "Earlier preview"
        assert result.telemetry == {
            "status": "failed", "time_to_first_event_seconds": 1.0 if prefix else None,
            "time_to_first_text_seconds": 2.0 if prefix else None,
            "total_latency_seconds": 3.0 if prefix else 1.0,
            "event_count": len(earlier),
            "event_counts": {"response.created": 1, "response.output_text.delta": 1} if prefix else {},
            "usage": {"input_tokens": None, "output_tokens": None, "cached_tokens": None},
        }
        assert payload == original
        assert turn.run() is turn.run(raise_errors=True) is turn.close() is turn.result is result
        assert len(calls) == 2 * len(earlier) + 1
        assert len(samples) == len(earlier) + 2
        assert client.stream_constructions == stream.close_count == 1
        assert stream.pull_count == len(earlier)
        assert finalizations == []
        assert capsys.readouterr() == ("", "") and caplog.text == ""
    finally:
        # Even on a regression, test cleanup belongs to the caller and must not
        # leak the deliberately failing finalizer as an unraisable GC error.
        for value in owned:
            try:
                value.close()
            except ValueError as error:
                assert str(error) == "fake-private-finalizer"
    assert finalizations == ["fake-private-finalizer"]


def test_invalid_cancellation_and_cleanup_failure_remain_independent():
    entries = []
    native = deferred_probe("coroutine", entries)
    stream = GuardedProbeStream([created(), delta("Earlier preview")], cleanup_failure=True)
    calls = []

    def wrapper():
        calls.append("wrapper")
        return native() if len(calls) == 5 else False

    turn = StreamingTurn(Client(stream), {"input": "labels"}, cancellation=wrapper)
    with pytest.raises(TypeError) as caught:
        turn.run(raise_errors=True)
    assert_probe_diagnostic(caught.value)
    assert turn.result.error == "invalid_cancellation"
    assert turn.result.cleanup_error == "stream_close_failure"
    assert turn.result.raw_evidence == (created(), delta("Earlier preview"))
    assert turn.close() is turn.run() is turn.result
    assert stream.close_count == 1 and stream.pull_count == 2 and entries == []
    # A deliberate new valid turn is independent of the failed activation.
    valid = StreamingTurn(Client(ProviderStream([completed("Separate answer")])),
                          {"input": "labels"}, cancellation=lambda: False).run()
    assert valid.status == "completed" and valid.raw_evidence == (completed("Separate answer"),)


@pytest.mark.parametrize("path", ["checkpoint", "is_set", "predicate"])
@pytest.mark.parametrize("error", [
    TypeError(PROBE_DIAGNOSTIC), ValueError("caller failure"),
    KeyboardInterrupt(), SystemExit(3), GeneratorExit(),
])
def test_probe_callback_exceptions_keep_existing_ownership(path, error):
    calls = []

    def probe():
        calls.append("probe")
        raise error

    stream = GuardedProbeStream([])
    turn = StreamingTurn(Client(stream), {"input": "labels"},
                         cancellation=cancellation_at(path, probe))
    with pytest.raises(type(error)) as caught:
        turn.run(raise_errors=True)
    assert caught.value is error
    expected = "cancelled" if isinstance(error, (KeyboardInterrupt, GeneratorExit)) else (
        "malformed_event" if isinstance(error, (TypeError, ValueError)) else "failed"
    )
    assert turn.result.error == expected and turn.result.raw_evidence == ()
    assert turn.run() is turn.close() is turn.result
    assert calls == ["probe"] and stream.close_count == 1


def test_probe_process_control_propagates_without_exception_option():
    primary = KeyboardInterrupt()

    def probe():
        raise primary

    stream = GuardedProbeStream([])
    turn = StreamingTurn(Client(stream), {"input": "labels"}, cancellation=probe)
    with pytest.raises(KeyboardInterrupt) as caught:
        turn.run()
    assert caught.value is primary and turn.result.status == "cancelled"
    assert turn.run() is turn.close() is turn.result and stream.close_count == 1


def test_hidden_deferred_return_after_delivery_rejects_unadmitted_event():
    entries, calls = [], []
    native = deferred_probe("coroutine", entries)

    def probe():
        calls.append("wrapper")
        return native() if len(calls) == 4 else False

    stream = ProviderStream([created(), delta("Unadmitted preview"), completed()])
    turn = StreamingTurn(Client(stream), {"input": "labels"}, cancellation=probe)
    result = turn.run()
    assert result.status == "failed" and result.error == "invalid_cancellation"
    assert result.raw_evidence == (created(),) and len(result.output_events) == 1
    assert result.telemetry["event_count"] == 1 and result.terminal_status is None
    assert stream.pull_count == 2 and stream.close_count == 1
    assert entries == [] and calls == ["wrapper"] * 4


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


@pytest.mark.parametrize("invalid", [None, 0, 1, "true"])
def test_usage_details_option_rejects_before_clock_or_stream(invalid):
    samples = []
    stream = ProviderStream([detailed_completed()])
    client = Client(stream)
    with pytest.raises(TypeError, match="^include_usage_details must be a bool$"):
        StreamingTurn(client, {"model": "m", "input": "labels"},
                      clock=lambda: samples.append(0), include_usage_details=invalid)
    assert samples == []
    assert client.stream_constructions == stream.pull_count == stream.close_count == 0


@pytest.mark.parametrize("options,expected_usage", [
    ({}, {"input_tokens": 7, "output_tokens": 2, "cached_tokens": 3}),
    ({"include_usage_details": False},
     {"input_tokens": 7, "output_tokens": 2, "cached_tokens": 3}),
    ({"include_usage_details": True},
     {"input_tokens": 7, "output_tokens": 2, "cached_tokens": 3,
      "total_tokens": 9, "reasoning_tokens": 1}),
])
def test_streaming_turn_reports_usage_without_changing_answer_or_evidence(options, expected_usage):
    events = [created(), delta("Preview"), detailed_completed("Complete answer")]
    stream = ProviderStream(events)
    client = Client(stream)
    turn = StreamingTurn(client, {"model": "m", "input": "labels"},
                         clock=collector(), origin="fixture", turn="turn-usage", **options)
    result = turn.run()
    assert result.status == result.terminal_status == "completed"
    assert result.usage == expected_usage
    assert result.raw_evidence == tuple(events)
    assert [item.event.reference.source for item in result.output_events] == [
        "events/0", "events/1", "events/2", "events/2/response/output/0",
        "events/2/response/output/0/content/0",
    ]
    assert all(item.event.reference.origin == "fixture"
               and item.event.reference.turn == "turn-usage" for item in result.output_events)
    assert json.loads(result.output_events[2].event.raw) == events[2]
    assert result.output_events[-1].event.text == "Complete answer"
    assert result.output_events[-1].event.complete
    assert result.telemetry == {
        "status": "completed", "time_to_first_event_seconds": 0.25,
        "time_to_first_text_seconds": 0.5, "total_latency_seconds": 0.75,
        "usage": expected_usage, "event_count": 3,
        "event_counts": {"response.created": 1, "response.output_text.delta": 1,
                         "response.completed": 1},
    }
    result.usage["total_tokens"] = 999
    assert turn.telemetry.snapshot()["usage"] == expected_usage
    assert turn.run() is turn.close() is result
    assert client.payloads == [{"model": "m", "input": "labels"}]
    assert client.stream_constructions == stream.close_count == 1
    assert stream.pull_count == 3


@pytest.mark.parametrize("entrypoint", [compose_streamed_turn, run_streaming_turn, stream_turn])
def test_streaming_helpers_forward_usage_details(entrypoint):
    stream = ProviderStream([detailed_completed()])
    result = entrypoint(Client(stream), {"model": "m", "input": "labels"},
                        include_usage_details=True)
    assert result.status == "completed"
    assert result.usage == {"input_tokens": 7, "output_tokens": 2, "cached_tokens": 3,
                            "total_tokens": 9, "reasoning_tokens": 1}
    assert stream.pull_count == stream.close_count == 1


@pytest.mark.parametrize("usage,expected_usage", [
    (None, {"input_tokens": None, "output_tokens": None, "cached_tokens": None,
            "total_tokens": None, "reasoning_tokens": None}),
    ({"input_tokens": 7, "output_tokens": 2},
     {"input_tokens": 7, "output_tokens": 2, "cached_tokens": None,
      "total_tokens": None, "reasoning_tokens": None}),
    ({"total_tokens": 0, "output_tokens_details": {"reasoning_tokens": 0}},
     {"input_tokens": None, "output_tokens": None, "cached_tokens": None,
      "total_tokens": 0, "reasoning_tokens": 0}),
    ({"input_tokens": 7, "output_tokens": 2, "total_tokens": 99,
      "output_tokens_details": None},
     {"input_tokens": 7, "output_tokens": 2, "cached_tokens": None,
      "total_tokens": 99, "reasoning_tokens": None}),
])
def test_detailed_stream_usage_preserves_missing_zero_and_independent_reports(usage, expected_usage):
    terminal = completed()
    terminal["response"]["usage"] = usage
    result = StreamingTurn(Client(ProviderStream([terminal])),
                           {"model": "m", "input": "labels"}, include_usage_details=True).run()
    assert result.status == result.terminal_status == "completed"
    assert result.usage == expected_usage
    assert result.raw_evidence == (terminal,)


@pytest.mark.parametrize("malformed", [
    {"total_tokens": True},
    {"output_tokens_details": {"reasoning_tokens": -1}},
    {"output_tokens_details": []},
])
def test_invalid_detailed_usage_retains_exact_prefix_while_default_completes(malformed):
    earlier = [created(), delta("Accepted preview")]
    terminal = detailed_completed("Complete answer")
    terminal["response"]["usage"].update(malformed)
    partial = StreamingTurn(Client(ProviderStream(earlier)),
                            {"model": "m", "input": "labels"}, include_usage_details=True).run()
    default = StreamingTurn(Client(ProviderStream([*earlier, terminal])),
                            {"model": "m", "input": "labels"}).run()
    assert default.status == default.terminal_status == "completed"
    assert default.usage == {"input_tokens": 7, "output_tokens": 2, "cached_tokens": 3}
    assert default.raw_evidence == (*earlier, terminal)
    assert default.output_events[-1].event.text == "Complete answer"
    assert default.output_events[-1].event.complete

    stream = ProviderStream([*earlier, terminal, detailed_completed("Never consume")])
    client = Client(stream)
    turn = StreamingTurn(client, {"model": "m", "input": "labels"},
                         clock=collector(), include_usage_details=True)
    result = turn.run()
    assert partial.status == "partial"
    assert result.status == result.telemetry["status"] == "failed"
    assert result.error == "telemetry_failure" and result.cleanup_error is None
    assert result.terminal_status is None
    assert result.raw_evidence == partial.raw_evidence == tuple(earlier)
    assert result.output_events == partial.output_events
    assert not any(item.event.complete for item in result.output_events)
    assert result.telemetry["event_counts"] == {
        "response.created": 1, "response.output_text.delta": 1,
    }
    assert result.telemetry["event_count"] == 2
    assert result.telemetry["total_latency_seconds"] == 0.75
    assert result.usage == {"input_tokens": None, "output_tokens": None, "cached_tokens": None,
                            "total_tokens": None, "reasoning_tokens": None}
    assert turn.run() is turn.close() is result
    assert client.stream_constructions == stream.close_count == 1
    assert stream.pull_count == 3
    recovered_stream = ProviderStream([detailed_completed()])
    client.stream_object = recovered_stream
    recovered = StreamingTurn(client, {"model": "m", "input": "new explicit turn"},
                              include_usage_details=True).run()
    assert recovered.status == recovered.terminal_status == "completed"
    assert recovered.usage == {"input_tokens": 7, "output_tokens": 2, "cached_tokens": 3,
                               "total_tokens": 9, "reasoning_tokens": 1}
    assert client.stream_constructions == 2
    assert recovered_stream.pull_count == recovered_stream.close_count == 1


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
        "incomplete_details": {"reason": "max_output_tokens"},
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
    assert turn.run() is first
    assert stream.close_count == 1 and stream.pull_count == 0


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
    turn = StreamingTurn(client, {"model": "m", "input": "x"},
                         clock=iter([0, 1, 2]).__next__)
    result = turn.run()
    assert result.status == "completed"
    assert len(client.payloads) == 1
    assert stream.closed is True
    assert turn.run() is turn.close() is result
    assert stream.close_count == 1 and stream.pull_count == 2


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


class DeferredCloseStream(ProviderStream):
    """Count synchronous close effects separately from deferred body entries."""

    def __init__(self, events, kind, *, error=None):
        super().__init__(events, error=error)
        self.wrapper_calls = []
        self.entries = []
        self.returned = []
        self.kind = kind

    def close(self):
        super().close()
        self.wrapper_calls.append("fake-private-stream")
        if self.kind == "awaitable":
            entries = self.entries

            class Awaitable:
                def __await__(self):
                    entries.append("fake-private-body")
                    yield

                def close(self):
                    pytest.fail("custom awaitables remain caller-owned")

                def __bool__(self):
                    pytest.fail("deferred cleanup must not be tested for truth")

                def __repr__(self):
                    return "fake-private-deferred"

            value = Awaitable()
        else:
            value = deferred_probe(self.kind, self.entries)()
        self.returned.append(value)
        return value


def assert_close_diagnostic(error):
    assert type(error) is TypeError
    assert str(error) == "stream close must complete synchronously"
    diagnostic = "".join(traceback.format_exception(error))
    for marker in (*PRIVATE_PROBE_MARKERS, "fake-private-stream", "fake-private-deferred"):
        assert marker not in diagnostic
    assert error.__cause__ is None and error.__suppress_context__


@pytest.mark.parametrize("kind", ["coroutine", "generator", "async-generator", "awaitable"])
@pytest.mark.parametrize("owner", ["reader", "wrapper"])
def test_distinct_deferred_cleanup_releases_both_owners_without_entering_body(kind, owner):
    releases = []
    deferred = DeferredCloseStream([], kind)

    class Reader(TrackedReader):
        def close(self):
            super().close()
            if owner == "reader":
                return deferred.close()

    class Wrapper(ReaderStream):
        def close(self):
            super().close()
            if owner == "wrapper":
                return deferred.close()

    reader = Reader([completed("Use Python 3.14"), None], releases)
    stream = Wrapper(reader, releases)
    turn = StreamingTurn(Client(stream), {"model": "m"})
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        with pytest.raises(TypeError) as caught:
            turn.run(raise_errors=True)
        assert_close_diagnostic(caught.value)
        result = turn.result
        assert result.status == "failed"
        assert result.error == result.cleanup_error == "stream_close_failure"
        assert result.terminal_status == result.telemetry["status"] == "completed"
        assert result.raw_evidence == (completed("Use Python 3.14"),)
        assert result.output_events[-1].event.text == "Use Python 3.14"
        assert result.output_events[-1].event.reference.source == (
            "events/0/response/output/0/content/0"
        )
        assert result.usage == {"input_tokens": 7, "output_tokens": 2, "cached_tokens": 3}
        assert turn.close() is turn.run() is result
        assert stream.acquisitions == reader.pull_count == reader.close_count == 1
        assert releases == ["reader", "wrapper"]
        assert deferred.close_count == 1 and deferred.entries == []
        value, = deferred.returned
        if kind == "coroutine":
            assert inspect.getcoroutinestate(value) == inspect.CORO_CLOSED
        elif kind == "generator":
            assert inspect.getgeneratorstate(value) == inspect.GEN_CLOSED
        elif kind == "async-generator":
            assert value.ag_frame is not None  # Caller still owns async finalization.
        deferred.returned.clear()
        del value
        gc.collect()
    assert recorded == []


def test_deferred_reader_cleanup_retains_partial_eof_evidence():
    releases, entries = [], []

    class Reader(TrackedReader):
        def close(self):
            super().close()
            return deferred_probe("generator", entries)()

    reader = Reader([delta("Earlier preview")], releases)
    stream = ReaderStream(reader, releases)
    turn = StreamingTurn(Client(stream), {"model": "m"})
    result = turn.run()
    assert result.status == "failed" and result.terminal_status is None
    assert result.error == result.cleanup_error == "stream_close_failure"
    assert result.raw_evidence == (delta("Earlier preview"),)
    assert result.output_events[-1].event.text == "Earlier preview"
    assert not result.output_events[-1].event.complete
    assert result.telemetry["event_count"] == 1
    assert result.usage == {"input_tokens": None, "output_tokens": None, "cached_tokens": None}
    assert turn.close() is turn.run() is result
    assert entries == [] and releases == ["reader", "wrapper"]
    assert stream.acquisitions == reader.close_count == 1 and reader.pull_count == 2


def test_started_deferred_reader_cleanup_preserves_primary_and_caller_ownership():
    releases, finalizations = [], []
    primary = RuntimeError("private observer error")

    def deferred():
        try:
            yield
        finally:
            finalizations.append("caller finalization")

    owned = deferred()
    next(owned)

    class Reader(TrackedReader):
        def close(self):
            super().close()
            return owned

    reader = Reader([delta("Earlier preview"), completed()], releases)
    stream = ReaderStream(reader, releases, close_error=OSError("private wrapper close"))

    def observe(output):
        raise primary

    turn = StreamingTurn(Client(stream), {"model": "m"}, on_output=observe)
    try:
        with pytest.raises(RuntimeError) as caught:
            turn.run(raise_errors=True)
        assert caught.value is primary
        assert turn.result.error == "output_callback_failure"
        assert turn.result.cleanup_error == "stream_close_failure"
        assert turn.result.raw_evidence == (delta("Earlier preview"),)
        assert inspect.getgeneratorstate(owned) == inspect.GEN_SUSPENDED
        assert finalizations == [] and releases == ["reader", "wrapper"]
        assert turn.close() is turn.run() is turn.result
        assert stream.acquisitions == reader.pull_count == reader.close_count == 1
    finally:
        owned.close()
    assert finalizations == ["caller finalization"]


@pytest.mark.parametrize("kind", ["coroutine", "generator", "async-generator", "awaitable"])
@pytest.mark.parametrize("mode", ["completed", "incomplete", "immediate-close"])
@pytest.mark.parametrize("raise_errors", [False, True])
def test_deferred_close_fails_and_preserves_accepted_terminal(
    kind, mode, raise_errors, capsys, caplog,
):
    terminal = completed("fake-private-provider")
    if mode == "incomplete":
        terminal["type"] = "response.incomplete"
        terminal["response"]["status"] = "incomplete"
    earlier = [created(), delta("Earlier preview"), terminal]
    stream = DeferredCloseStream([*earlier, completed("Must not be pulled")], kind)
    client = Client(stream)
    turn = StreamingTurn(client, {"input": "fake-private-request"}, clock=count().__next__)
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        try:
            raise RuntimeError("fake-private-stream")
        except RuntimeError:
            if mode == "immediate-close":
                result = turn.close()
            elif raise_errors:
                with pytest.raises(TypeError) as caught:
                    turn.run(raise_errors=True)
                assert_close_diagnostic(caught.value)
                result = turn.result
            else:
                result = turn.run()
        assert result.status == "failed"
        assert result.error == result.cleanup_error == "stream_close_failure"
        immediate = mode == "immediate-close"
        assert result.terminal_status == (None if immediate else mode)
        assert result.raw_evidence == (() if immediate else tuple(earlier))
        assert result.telemetry == {
            "status": "failed" if immediate else mode,
            "time_to_first_event_seconds": None if immediate else 1.0,
            "time_to_first_text_seconds": None if immediate else 2.0,
            "total_latency_seconds": 1.0 if immediate else 3.0,
            "event_count": 0 if immediate else 3,
            "event_counts": {} if immediate else {
                "response.created": 1, "response.output_text.delta": 1,
                terminal["type"]: 1,
            },
            "usage": {"input_tokens": None, "output_tokens": None, "cached_tokens": None}
            if immediate else {"input_tokens": 7, "output_tokens": 2, "cached_tokens": 3},
        }
        if immediate:
            assert result.output_events == ()
        else:
            assert [json.loads(item.event.raw) for item in result.output_events[:3]] == earlier
            assert result.output_events[1].event.text == "Earlier preview"
            assert result.output_events[-1].event.text == "fake-private-provider"
            assert result.output_events[-1].event.complete is (mode == "completed")
            assert result.output_events[-1].event.reference.source == (
                "events/2/response/output/0/content/0"
            )
        assert turn.run() is turn.run(raise_errors=True) is turn.close() is result
        assert client.stream_constructions == stream.close_count == len(stream.wrapper_calls) == 1
        assert stream.closed and stream.pull_count == (0 if immediate else 3)
        assert stream.entries == [] and len(stream.returned) == 1
        value = stream.returned.pop()
        if kind == "coroutine":
            assert inspect.getcoroutinestate(value) == inspect.CORO_CLOSED
        elif kind == "generator":
            assert inspect.getgeneratorstate(value) == inspect.GEN_CLOSED
        elif kind == "async-generator":
            assert value.ag_frame is not None  # No aclose() was scheduled.
        del value
        gc.collect()
    assert recorded == []
    assert capsys.readouterr() == ("", "") and caplog.text == ""


@pytest.mark.parametrize("kind", ["coroutine", "generator", "async-generator", "awaitable"])
@pytest.mark.parametrize("raise_errors", [False, True])
@pytest.mark.parametrize("error_type,category", [
    (ConnectionError, "transport_failure"), (ValueError, "malformed_event"),
])
def test_deferred_close_preserves_primary_stream_exception(kind, raise_errors, error_type, category):
    primary = error_type("fake-private-provider")
    earlier = [created(), delta("Earlier preview")]
    stream = DeferredCloseStream(earlier, kind, error=primary)
    turn = StreamingTurn(Client(stream), {"input": "labels"}, clock=count().__next__)
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        if raise_errors:
            with pytest.raises(error_type) as caught:
                turn.run(raise_errors=True)
            assert caught.value is primary
        else:
            turn.run()
        result = turn.result
        assert result.status == result.telemetry["status"] == "failed"
        assert result.error == category
        assert result.cleanup_error == "stream_close_failure" and result.terminal_status is None
        assert result.raw_evidence == tuple(earlier)
        assert [json.loads(item.event.raw) for item in result.output_events] == earlier
        assert result.output_events[-1].event.text == "Earlier preview"
        assert not any(item.event.complete for item in result.output_events)
        assert result.telemetry["event_count"] == 2
        assert result.telemetry["total_latency_seconds"] == 3.0
        assert result.usage == {"input_tokens": None, "output_tokens": None, "cached_tokens": None}
        assert turn.run(raise_errors=True) is turn.close() is result
        assert stream.close_count == len(stream.wrapper_calls) == 1
        assert stream.entries == [] and stream.pull_count == 3
        stream.returned.clear()
        gc.collect()
    assert recorded == []


def test_deferred_close_preserves_accepted_provider_failure_category():
    failure = {"type": "error", "code": "fake-private-provider"}
    stream = DeferredCloseStream([created(), failure, completed("Must not be pulled")], "generator")
    turn = StreamingTurn(Client(stream), {"input": "labels"})
    result = turn.run()
    assert result.status == result.telemetry["status"] == "failed"
    assert result.error == "provider_error" and result.cleanup_error == "stream_close_failure"
    assert result.terminal_status is None and result.raw_evidence == (created(), failure)
    assert [json.loads(item.event.raw) for item in result.output_events] == [created(), failure]
    assert turn.run() is turn.close() is result
    assert stream.close_count == len(stream.wrapper_calls) == 1
    assert stream.entries == [] and stream.pull_count == 2


@pytest.mark.parametrize("kind", ["coroutine", "generator", "async-generator"])
@pytest.mark.parametrize("immediate", [False, True])
def test_native_deferred_close_methods_do_not_enter_their_bodies(kind, immediate):
    entries = []

    class NativeCloseStream(ProviderStream):
        close = deferred_probe(kind, entries)

    stream = NativeCloseStream([completed()])
    turn = StreamingTurn(Client(stream), {"input": "labels"})
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        if immediate:
            result = turn.close()
        else:
            with pytest.raises(TypeError) as caught:
                turn.run(raise_errors=True)
            assert_close_diagnostic(caught.value)
            result = turn.result
        assert result.status == "failed"
        assert result.error == result.cleanup_error == "stream_close_failure"
        assert turn.run() is turn.close() is result
        assert entries == [] and stream.pull_count == (0 if immediate else 1)
        gc.collect()
    assert recorded == []


@pytest.mark.parametrize("kind", ["generator", "coroutine"])
def test_deferred_close_leaves_started_native_resource_caller_owned(kind):
    entries, finalizations = [], []

    def generator():
        entries.append("body")
        try:
            yield
        finally:
            finalizations.append("finalizer")
            raise ValueError("fake-private-finalizer")

    class Pause:
        def __await__(self):
            yield

    async def coroutine():
        entries.append("body")
        try:
            await Pause()
        finally:
            finalizations.append("finalizer")
            raise ValueError("fake-private-finalizer")

    owned = generator() if kind == "generator" else coroutine()
    assert owned.send(None) is None

    class StartedCloseStream(ProviderStream):
        def close(self):
            super().close()
            return owned

    stream = StartedCloseStream([completed()])
    turn = StreamingTurn(Client(stream), {"input": "labels"})
    try:
        with pytest.raises(TypeError) as caught:
            turn.run(raise_errors=True)
        assert_close_diagnostic(caught.value)
        assert entries == ["body"] and finalizations == []
        state = inspect.getgeneratorstate if kind == "generator" else inspect.getcoroutinestate
        assert state(owned) == (inspect.GEN_SUSPENDED if kind == "generator"
                                else inspect.CORO_SUSPENDED)
        assert turn.result.error == turn.result.cleanup_error == "stream_close_failure"
        assert turn.result.terminal_status == "completed"
        assert turn.run() is turn.close() is turn.result
        assert stream.close_count == stream.pull_count == 1
    finally:
        with pytest.raises(ValueError, match="fake-private-finalizer"):
            owned.close()
    assert finalizations == ["finalizer"]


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
def loopback_provider(wire, *, request_bodies=None):
    """Observe one real HTTP request and the peer closing its connection."""
    requests, errors = [], []
    peer_closed = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_POST(self):
            try:
                body = self.rfile.read(int(self.headers["Content-Length"]))
                if request_bodies is not None:
                    request_bodies.append(body)
                requests.append(json.loads(body))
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


@pytest.mark.parametrize("malformed", [False, True])
def test_detailed_usage_over_real_http_preserves_request_provenance_and_cleanup(malformed):
    from plaino.responses import ResponsesClient

    earlier = [created(), delta("Accepted preview")]
    terminal = detailed_completed("Complete answer")
    if malformed:
        terminal["response"]["usage"]["output_tokens_details"] = []
    events = [*earlier, terminal]
    bodies, constructions, closes = [], [], []

    class ObservedStream:
        def __init__(self, stream):
            self.stream = stream

        def __iter__(self):
            return self

        def __next__(self):
            return next(self.stream)

        def close(self):
            closes.append("close")
            self.stream.close()

    class ObservedClient(ResponsesClient):
        def stream(self, payload):
            constructions.append(copy.deepcopy(payload))
            return ObservedStream(super().stream(payload))

    wire = b"".join(sse_frame(event) for event in events)
    with loopback_provider(wire, request_bodies=bodies) as (base, requests, peer_closed):
        turn = StreamingTurn(ObservedClient(base, timeout=3), {"model": "m", "input": "labels"},
                             include_usage_details=True, origin="loopback", turn="usage-turn")
        result = turn.run()
        assert peer_closed.wait(timeout=3), "provider did not observe connection release"
        assert result.raw_evidence == tuple(earlier if malformed else events)
        assert [json.loads(item.event.raw) for item in result.output_events[:3]] == (
            earlier if malformed else events
        )
        assert all(item.event.reference.origin == "loopback"
                   and item.event.reference.turn == "usage-turn" for item in result.output_events)
        if malformed:
            assert result.status == result.telemetry["status"] == "failed"
            assert result.error == "telemetry_failure"
            assert result.terminal_status is None
            assert [item.event.reference.source for item in result.output_events] == [
                "events/0", "events/1",
            ]
            assert result.output_events[-1].event.text == "Accepted preview"
            assert not any(item.event.complete for item in result.output_events)
            assert result.telemetry["event_count"] == 2
            assert result.usage == {
                "input_tokens": None, "output_tokens": None, "cached_tokens": None,
                "total_tokens": None, "reasoning_tokens": None,
            }
        else:
            assert result.status == result.terminal_status == "completed"
            assert result.error is None
            assert result.output_events[-1].event.reference.source == (
                "events/2/response/output/0/content/0"
            )
            assert result.output_events[-1].event.text == "Complete answer"
            assert result.output_events[-1].event.complete
            assert result.telemetry["event_count"] == 3
            assert result.usage == {
                "input_tokens": 7, "output_tokens": 2, "cached_tokens": 3,
                "total_tokens": 9, "reasoning_tokens": 1,
            }
        assert result.cleanup_error is None
        assert turn.run() is turn.close() is result
        assert constructions == [{"model": "m", "input": "labels"}]
        assert requests == [{"model": "m", "input": "labels", "stream": True}]
        assert bodies == [b'{"model": "m", "input": "labels", "stream": true}']
        assert closes == ["close"]


def test_hidden_deferred_probe_releases_real_http_after_exact_prefix(capsys, caplog):
    from plaino.responses import ResponsesClient

    earlier = [created(), delta("Earlier preview")]
    terminal = completed("Later answer must not be consumed")
    requests, errors, calls, entries, pulls, closes = [], [], [], [], [], []
    terminal_supplied, peer_closed = threading.Event(), threading.Event()
    native = deferred_probe("coroutine", entries)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_POST(self):
            try:
                requests.append((self.path, json.loads(
                    self.rfile.read(int(self.headers["Content-Length"]))
                )))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(b"".join(sse_frame(event) for event in [*earlier, terminal]))
                self.wfile.flush()
                terminal_supplied.set()
                # No EOF or timeout drives the failure: the client must release
                # the still-open response while a valid terminal is available.
                self.connection.settimeout(3)
                assert self.rfile.read(1) == b""
                peer_closed.set()
            except ConnectionResetError:
                peer_closed.set()
            except BaseException as error:
                errors.append(error)
            finally:
                self.close_connection = True

    class ObservedStream:
        def __init__(self, stream):
            self.stream = stream

        def __iter__(self):
            return self

        def __next__(self):
            assert len(pulls) < 2, "composition pulled the supplied later terminal"
            pulls.append("pull")
            return next(self.stream)

        def close(self):
            closes.append("close")
            self.stream.close()

    class ObservedClient(ResponsesClient):
        def stream(self, payload):
            return ObservedStream(super().stream(payload))

    def probe():
        calls.append("wrapper")
        if len(calls) == 5:
            assert terminal_supplied.wait(3), "peer did not supply the later terminal"
            return native()
        return False

    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
            thread.start()
            try:
                turn = StreamingTurn(
                    ObservedClient(f"http://127.0.0.1:{server.server_port}",
                                   api_key="fake-private-probe", timeout=3),
                    {"model": "m", "input": "fake-private-request"},
                    cancellation=probe, clock=iter([0, 1, 2, 3]).__next__,
                )
                with pytest.raises(TypeError) as caught:
                    turn.run(raise_errors=True)
                assert_probe_diagnostic(caught.value)
                assert peer_closed.wait(3), "peer did not observe client connection release"
                result = turn.result
                assert result.status == result.telemetry["status"] == "failed"
                assert result.error == "invalid_cancellation" and result.cleanup_error is None
                assert result.terminal_status is None and result.raw_evidence == tuple(earlier)
                assert [json.loads(item.event.raw) for item in result.output_events] == earlier
                assert result.output_events[1].event.text == "Earlier preview"
                assert not any(item.event.complete for item in result.output_events)
                assert result.telemetry["event_counts"] == {
                    "response.created": 1, "response.output_text.delta": 1,
                }
                assert result.telemetry["event_count"] == 2
                assert result.telemetry["time_to_first_event_seconds"] == 1
                assert result.telemetry["time_to_first_text_seconds"] == 2
                assert result.telemetry["total_latency_seconds"] == 3
                assert result.usage == {
                    "input_tokens": None, "output_tokens": None, "cached_tokens": None,
                }
                assert turn.run() is turn.close() is result
                assert requests == [("/responses", {
                    "model": "m", "input": "fake-private-request", "stream": True,
                })]
                assert pulls == ["pull"] * 2 and closes == ["close"]
                assert entries == [] and calls == ["wrapper"] * 5
            finally:
                server.shutdown()
                thread.join(timeout=3)
                assert not thread.is_alive()
        gc.collect()
    assert recorded == errors == []
    assert capsys.readouterr() == ("", "") and caplog.text == ""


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


@pytest.mark.parametrize("include_usage_details", [False, True])
def test_installed_composition_runs_real_http_stream_outside_checkout(tmp_path, include_usage_details):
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
include_usage_details = json.loads(sys.argv[3])
result = composition.compose_streamed_turn(
    ResponsesClient(sys.argv[2], timeout=3), {'model': 'installed', 'input': 'labels'},
    include_usage_details=include_usage_details)
assert result.status == result.terminal_status == 'completed'
assert result.output_events[-1].event.text == 'Installed output'
assert result.output_events[-1].event.reference.source == 'events/1/response/output/0/content/0'
if include_usage_details:
    assert result.usage == {'input_tokens': 7, 'output_tokens': 2, 'cached_tokens': 3,
                            'total_tokens': 9, 'reasoning_tokens': 1}
else:
    assert result.usage == {'input_tokens': 7, 'output_tokens': 2, 'cached_tokens': 3}
assert result.raw_evidence[-1]['response']['usage'] == {
    'input_tokens': 7, 'output_tokens': 2, 'input_tokens_details': {'cached_tokens': 3},
    'total_tokens': 9, 'output_tokens_details': {'reasoning_tokens': 1}}
assert result.output_events[-1].event.complete
print(json.dumps(result.telemetry, allow_nan=False))
"""
    wire = sse_frame(created()) + sse_frame(detailed_completed("Installed output"))
    with loopback_provider(wire) as (base, requests, peer_closed):
        metrics = json.loads(run(sys.executable, "-I", "-S", "-c", probe, target, base,
                                 json.dumps(include_usage_details)))
        assert metrics["event_count"] == 2
        assert metrics["total_latency_seconds"] >= metrics["time_to_first_event_seconds"] >= 0
        assert peer_closed.wait(timeout=3)
        assert requests == [{"model": "installed", "input": "labels", "stream": True}]


def proposed_read():
    return {"id": "item-1", "type": "function_call", "call_id": "read-1", "name": "read_file",
            "arguments": '{ "path" : "version.txt" }', "status": "completed"}


def test_streamed_create_preserves_terminal_instead_of_rebuilding_previews():
    event = detailed_completed("Final")
    response = event["response"]
    response["extension"] = {"routing": ["blue"]}
    response["output"][0]["content"].append({"type": "refusal", "refusal": "No details"})
    response["output"].append(proposed_read())
    response["output"].append({"type": "reasoning", "id": "note", "summary": []})
    stream = ProviderStream([delta("Draft"), event])
    client, outputs = Client(stream), []
    adapter = StreamedResponsesClient(client, on_output=outputs.append)
    payload = {"model": "test", "input": [{"role": "user", "content": "version?"}],
               "previous_response_id": "parent", "metadata": {"key": "value"}}
    for conflict in (False, None, 1, "true"):
        with pytest.raises(ValueError, match="stream"):
            adapter.create({**payload, "stream": conflict})
    assert client.stream_constructions == 0 and outputs == []
    result = adapter.create(payload)
    assert client.payloads == [{**payload, "stream": True}] and "stream" not in payload
    assert result == response and outputs[0].event.text == "Draft"
    result["extension"]["routing"].clear()
    client.payloads[0]["metadata"].clear()
    assert response["extension"] == {"routing": ["blue"]} and payload["metadata"] == {"key": "value"}
    assert client.stream_constructions == stream.close_count == 1


@pytest.mark.parametrize("kind, field, value", [
    ("message", "status", "in_progress"), ("message", "role", "user"),
    ("message", "status", ...), ("function_call", "status", ...),
    ("function_call", "status", None), ("function_call", "status", "in_progress"),
    ("function_call", "call_id", " "),
])
def test_streamed_create_rejects_unfinished_or_invalid_terminal_items(kind, field, value):
    event = completed()
    item = proposed_read() if kind == "function_call" else event["response"]["output"][0]
    if value is ...:
        del item[field]
    else:
        item[field] = value
    event["response"]["output"] = [item]
    with pytest.raises(StreamingTurnError) as caught:
        StreamedResponsesClient(Client(ProviderStream([event]))).create({"stream": True})
    assert not hasattr(caught.value, "response")
    assert caught.value.result.raw_evidence == (event,)


def test_streamed_create_does_not_settle_an_eager_stream_exception_as_a_response():
    from plaino.responses import ResponsesProviderError

    class EagerClient:
        def stream(self, payload):
            raise ResponsesProviderError(response=completed()["response"])

    runner = TurnRunner(StreamedResponsesClient(EagerClient()))
    with pytest.raises(TurnError) as stopped:
        runner.run("test", "version?")
    failure = stopped.value.__cause__
    assert isinstance(failure, StreamingTurnError) and failure.result is None
    assert not hasattr(failure, "response")
    assert [event["type"] for event in runner.store.events("test")] == ["proposal", "attempt"]


@pytest.mark.parametrize("path", ["checkpoint", "is_set", "predicate"])
def test_streamed_create_checks_cancellation_before_eager_entry(path):
    token = CancellationToken(turn_id="prompt")
    event = threading.Event()
    probe = {"checkpoint": token, "is_set": event, "predicate": event.is_set}[path]
    client = Client(ProviderStream([completed()]))
    adapter = StreamedResponsesClient(client, cancellation=probe)
    token.request()
    event.set()
    with pytest.raises(StreamingTurnError) as stopped:
        adapter.create({"input": "version?"})
    assert client.payloads == []
    assert isinstance(stopped.value.cause, CancellationRequested)
    assert stopped.value.result is None and not hasattr(stopped.value, "response")


def test_streamed_create_rechecks_cancellation_after_request_preparation():
    token = CancellationToken(turn_id="prompt")

    class History(list):
        def __iter__(self):
            token.request()
            return super().__iter__()

    client = Client(ProviderStream([completed()]))
    adapter = StreamedResponsesClient(client, cancellation=token)
    with pytest.raises(StreamingTurnError) as stopped:
        adapter.create({"input": History([{"role": "user", "content": "version?"}])})
    assert client.payloads == [] and isinstance(stopped.value.cause, CancellationRequested)
    assert stopped.value.result is None and not hasattr(stopped.value, "response")


def test_streamed_create_rejects_async_callables_at_assembly():
    operations = [probe_form(deferred_probe(kind, []), "callable") for kind in ("coroutine", "async-generator")]
    if hasattr(inspect, "markcoroutinefunction"):
        class Marked:
            def __call__(self, payload):
                return operations[0](payload)

        class Proxy:
            __call__ = inspect.markcoroutinefunction(Marked())

        operations.append(Proxy())

    for operation in operations:
        for stream in (operation, operation.__call__):
            with pytest.raises(TypeError, match="synchronous stream"):
                StreamedResponsesClient(SimpleNamespace(stream=stream))

    def stream(payload):
        yield completed()

    assert StreamedResponsesClient(SimpleNamespace(stream=stream)).create({}) == completed()["response"]


def test_streamed_create_rejects_generator_coroutines_before_attempt(tmp_path):
    visits = []

    class Operation:
        @coroutine
        def __call__(self, payload):
            visits.append(payload)
            yield completed()

    operation = Operation()
    with TurnStore(tmp_path / "turns.sqlite") as store:
        store.create_session("test")
        for stream in (operation, operation.__call__, partial(operation), Operation.__call__):
            with pytest.raises(TypeError, match="synchronous stream"):
                StreamedResponsesClient(SimpleNamespace(stream=stream))
        assert visits == store.events("test") == []


@pytest.mark.parametrize("boundary", ["stream", "reader"])
@pytest.mark.parametrize("kind", ["generator-coroutine", "coroutine", "async-generator", "sync"])
def test_streamed_create_runtime_awaitables_before_tool_dispatch(boundary, kind):
    visits, releases, reads, requests = [], [], [], []

    def events():
        visits.append("entered")
        proposal = completed()
        proposal["response"]["output"] = [proposed_read()]
        yield proposal

    if kind == "generator-coroutine":
        reader = coroutine(events)()
    elif kind == "sync":
        reader = events()
    else:
        reader = deferred_probe(kind, visits)()

    def stream(payload):
        requests.append(payload)
        if len(requests) == 2:
            terminal = completed("3.14")
            terminal["response"]["id"] = "resp-2"
            return ProviderStream([terminal])
        return ReaderStream(reader, releases) if boundary == "reader" else reader

    runner = read_runner(stream, lambda path: reads.append(path) or "3.14")
    try:
        if kind == "sync":
            result = runner.run("test", "version?", max_tool_rounds=1)
            assert result.messages[-1]["content"] == "3.14" and reads == ["version.txt"]
            assert len(requests) == 2 and runner.store.events("test")[-1]["type"] == "published"
        else:
            with pytest.raises(TurnError) as stopped:
                runner.run("test", "version?", max_tool_rounds=1)
            failure = stopped.value.__cause__
            assert isinstance(failure, StreamingTurnError) and not hasattr(failure, "response")
            assert visits == reads == [] and len(requests) == 1
            assert [event["type"] for event in runner.store.events("test")] == ["proposal", "attempt"]
            if boundary == "reader":
                assert failure.result.status == "failed" and not failure.result.raw_evidence
            else:
                assert failure.result is None
        assert releases == (["wrapper"] if boundary == "reader" else [])
        if inspect.isgenerator(reader) or (kind == "coroutine" and boundary == "stream"):
            assert (reader.gi_frame if inspect.isgenerator(reader) else reader.cr_frame) is None
    finally:
        if inspect.iscoroutine(reader) and boundary == "reader":
            reader.close()


def test_streamed_create_preserves_interrupt_before_eager_entry():
    def interrupt():
        raise KeyboardInterrupt

    client = Client(ProviderStream([completed()]))
    adapter = StreamedResponsesClient(client, cancellation=interrupt)
    with pytest.raises(KeyboardInterrupt):
        adapter.create({"input": "version?"})
    assert client.payloads == []


def read_runner(stream, read, cancellation=None):
    observations = ToolObservations()
    tools = ToolRegistry(observe=observations)
    tools.register("read_file", "Read the version", {
        "type": "object", "properties": {"path": {"type": "string"}},
        "required": ["path"], "additionalProperties": False,
    }, read)
    client = StreamedResponsesClient(SimpleNamespace(stream=stream), cancellation=cancellation)
    return TurnRunner(client, tools, tool_observations=observations)


def test_streamed_create_does_not_send_tool_output_after_cancellation(tmp_path):
    token = CancellationToken(turn_id="read")
    version = tmp_path / "version.txt"
    version.write_text("3.14", encoding="utf-8")
    reads = []

    def read(path):
        if path != version.name:
            raise PermissionError(path)
        reads.append(version.read_text(encoding="utf-8"))
        token.request()
        return reads[-1]

    proposal = completed()
    proposal["response"]["output"] = [proposed_read()]
    client = Client(ProviderStream([proposal]))
    runner = read_runner(client.stream, read, token)
    with pytest.raises(TurnError) as stopped:
        runner.run("test", "version?", max_tool_rounds=1)
    assert reads == ["3.14"] and len(client.payloads) == 1
    failure = stopped.value.__cause__
    assert isinstance(failure, StreamingTurnError) and isinstance(failure.cause, CancellationRequested)
    assert failure.result is None and not hasattr(failure, "response")
    assert [event["type"] for event in runner.store.events("test")] == [
        "proposal", "attempt", "observation", "attempt", "observation", "attempt",
    ]


@pytest.mark.parametrize("output", [
    [], [{"type": "reasoning", "id": "note", "summary": []}],
    [dict(completed()["response"]["output"][0], content=[])],
    [dict(completed()["response"]["output"][0], content=[{"type": "future_part"}])],
])
def test_streamed_create_requires_an_answer_or_tool_before_publication(output, tmp_path):
    terminal = completed()
    terminal["response"]["output"] = output
    events = [terminal] if output and output[0]["type"] == "reasoning" else [delta("preview"), terminal]
    with TurnStore(tmp_path / "turns.sqlite") as store:
        store.create_session("test")
        runner = TurnRunner(StreamedResponsesClient(Client(ProviderStream(events))), store=store)
        with pytest.raises(TurnError) as stopped:
            runner.run("test", "Which version?")
    failure = stopped.value.__cause__
    assert isinstance(failure, StreamingTurnError) and not hasattr(failure, "response")
    assert failure.result.raw_evidence == tuple(events) and failure.result.terminal_status == "completed"
    with TurnStore(tmp_path / "turns.sqlite") as reopened:
        assert [event["type"] for event in reopened.events("test")] == ["proposal", "attempt"]
        assert not reopened.messages("test")


@pytest.mark.parametrize("part", [{"type": "output_text", "text": ""}, {"type": "refusal", "refusal": "No"}])
def test_streamed_create_accepts_recognized_content_alongside_extensions(part):
    terminal = completed()
    terminal["response"]["output"][0]["content"] = [{"type": "future_part"}, part]
    assert StreamedResponsesClient(Client(ProviderStream([terminal]))).create({}) == terminal["response"]


def test_streamed_create_incomplete_is_observed_without_dispatch_or_publication():
    response = {"id": "unfinished", "status": "incomplete", "output": [proposed_read()],
                "incomplete_details": {"reason": "max_output_tokens"}}
    client = Client(ProviderStream([{"type": "response.incomplete", "response": response}]))
    observations = ToolObservations()
    runner = TurnRunner(StreamedResponsesClient(client), ToolRegistry(observe=observations),
                        tool_observations=observations)
    with pytest.raises(TurnError) as stopped:
        runner.run("test", "version?")
    assert stopped.value.code == "unfinished_response"
    assert stopped.value.result.telemetry["status"] == "incomplete"
    assert stopped.value.result.responses == (response,)
    assert [event["type"] for event in runner.store.events("test")] == ["proposal", "attempt", "observation"]
    assert observations.events() == [] and client.stream_constructions == 1


@pytest.mark.parametrize("failure", ["eof", "budget", "cancel", "callback", "close", "interrupt"])
def test_streamed_create_retains_failure_without_settling_attempt(failure):
    preview = delta("Draft")
    events = [preview] if failure == "eof" else [preview, completed()]
    stream = TrackedReader(events, [], close_error=OSError() if failure == "close" else None)
    client = Client(stream)
    cancelled = threading.Event()

    def observe(output):
        if failure == "cancel":
            cancelled.set()
        if output.event.complete:
            if failure == "callback":
                raise RuntimeError("presentation failed")
            if failure == "interrupt":
                raise KeyboardInterrupt

    adapter = StreamedResponsesClient(client, on_output=observe, cancellation=cancelled,
                                      limits=StreamingTurnLimits(max_events=1 if failure == "budget" else 2))
    with pytest.raises(KeyboardInterrupt if failure == "interrupt" else StreamingTurnError) as caught:
        adapter.create({"stream": True})
    assert client.stream_constructions == stream.close_count == 1
    assert not hasattr(caught.value, "response")
    if failure != "interrupt":
        result = caught.value.result
        assert result.raw_evidence == (tuple(events) if failure in ("callback", "close") else (preview,))
        assert result.status == {"eof": "partial", "cancel": "cancelled"}.get(failure, "failed")
        assert result.cleanup_error == ("stream_close_failure" if failure == "close" else None)


def installed_probe(tmp_path):
    root = Path(__file__).resolve().parents[1]
    assert not tmp_path.resolve().is_relative_to(root)
    wheels, target = tmp_path / "wheels", tmp_path / "installed"

    def run(*args):
        result = subprocess.run([str(arg) for arg in args], cwd=tmp_path,
                                capture_output=True, text=True, encoding="utf-8", timeout=120)
        assert result.returncode == 0, result.stdout + result.stderr
        return result.stdout

    run(sys.executable, "-m", "pip", "wheel", "--no-cache-dir", "--no-index", "--no-deps",
        "--no-build-isolation", "--wheel-dir", wheels, root)
    wheel, = wheels.glob("*.whl")
    run(sys.executable, "-m", "pip", "install", "--no-cache-dir", "--no-index", "--no-deps",
        "--target", target, wheel)
    return partial(run, sys.executable, "-I", "-S", "-B", "-W", "error", "-c"), target


def _installed_read_host():
    import json
    from pathlib import Path
    import sys
    from types import SimpleNamespace

    target, base = sys.argv[1:]
    sys.path.insert(0, target)
    import plaino.streaming_turn
    from plaino.file_tools import ScopedFiles
    from plaino.responses import ResponsesClient
    from plaino.session import ToolObservations, TurnError, TurnRunner
    from plaino.store import TurnStore
    from plaino.streaming_turn import StreamedResponsesClient, StreamingTurnError
    from plaino.tools import ToolRegistry

    assert Path(plaino.streaming_turn.__file__).resolve().is_relative_to(Path(target))
    root = Path("project")
    root.mkdir()
    (root / "version.txt").write_bytes(b"3.14")
    files = ScopedFiles(root)
    revision = files.inspect_file("version.txt")["source"]["revision"]
    approved = dict(path="version.txt", revision=revision, start=0, end=4, max_bytes=4)
    prompt = "Which version?"
    options = dict(model="reader", instructions="Use only the approved read.", max_tool_rounds=1)

    def prepare(prefix):
        reads, outputs = [], []
        observations = ToolObservations()
        tools = ToolRegistry(observe=observations)

        def read(**arguments):
            if arguments != approved or reads:
                raise PermissionError("Only one pinned read was approved")
            reads.append(arguments)
            return files.read_file(**arguments)

        tools.register("read_file", "Read the approved version", {
            "type": "object", "required": list(approved), "additionalProperties": False,
            "properties": {key: {"type": "string" if isinstance(value, str) else "integer"}
                           for key, value in approved.items()},
        }, read)
        http = ResponsesClient(f"{base}/{prefix}/v1", timeout=5)
        client = http if prefix == "read-json" else StreamedResponsesClient(
            SimpleNamespace(stream=http.stream), on_output=outputs.append)
        assert not reads and not outputs and not observations.events()
        return client, tools, observations, reads, outputs

    def ready(prefix, tools):
        Path(prefix + ".ready").write_text(json.dumps(tools.specifications()), encoding="utf-8")

    standalone, tools, observations, reads, outputs = prepare("adapter")
    ready("adapter", tools)
    terminal = standalone.create({"model": "reader", "input": prompt, "stream": True,
                                  "tools": tools.specifications()})
    call, = terminal["output"]
    assert call["call_id"] == "read-1" and call["arguments"] == json.dumps(approved)
    assert outputs and not reads and not observations.events()

    def assemble(prefix, store=None):
        client, tools, observations, reads, outputs = prepare(prefix)
        runner = TurnRunner(client, tools, store, tool_observations=observations)
        ready(prefix, tools)
        return runner, reads, outputs

    def run_read(prefix, store=None):
        runner, reads, outputs = assemble(prefix, store)
        result = runner.run("read", prompt, **options)
        assert reads == [approved]
        assert [event["phase"] for event in runner.tool_observations.events()] == ["attempted", "completed"]
        publication, = [event["data"] for event in runner.store.events("read") if event["type"] == "published"]
        saved, = runner.store.messages("read")
        assert json.loads(saved["content"]) == publication
        assert publication["responses"] == list(result.responses)
        assert publication["messages"] == list(result.messages) == [
            {"role": "user", "content": prompt}, {"role": "assistant", "content": "Selected version: 3.14"}]
        if prefix != "read-json":
            assert any(output.event.text == "preview only" for output in outputs)
        return result.messages[-1]["content"]

    answer = run_read("read-json")
    assert run_read("memory-stream") == answer
    with TurnStore("turns.sqlite") as store:
        store.create_session("read")
        assert run_read("read-stream", store) == answer
        store.create_session("lost")
        runner, reads, outputs = assemble("lost-stream", store)
        try:
            runner.run("lost", prompt, **options)
        except TurnError as error:
            failure = error.__cause__
            assert isinstance(failure, StreamingTurnError) and not hasattr(failure, "response")
            assert failure.result.terminal_status is None
            assert failure.result.raw_evidence[-1]["delta"] == outputs[-1].event.text == "preview only"
        else:
            raise AssertionError("lost continuation returned an answer")

    with TurnStore("turns.sqlite") as reopened:
        turn, = reopened.recover("lost")
        first, read, second = turn["effects"]
        assert turn["status"] == "needs_reconciliation" and turn["response"] is None
        assert first["status"] == read["status"] == "observed"
        assert read["tool_call"]["type"] == "function_call" and read["call_id"] == "lost-read-1"
        assert json.loads(read["result"]["output"])["source"]["revision"] == revision
        assert second["status"] == "unknown" and second["tool_call"]["type"] == "model_request"
        assert second["tool_call"]["arguments"]["input"] == [read["result"]]
        before = reopened.events("lost")
        assert not reopened.messages("lost") and not any(event["type"] == "published" for event in before)
        successor, later_reads, _ = assemble("successor", reopened)
        try:
            successor.run("lost", "Try again", **options)
        except TurnError as error:
            fence = error.code
            assert fence == "needs_reconciliation"
        else:
            raise AssertionError("successor bypassed the unknown request")
        assert reopened.events("lost") == before and not later_reads and reads == [approved]
    print(answer)
    print(f"interrupted: reads={len(reads)} successor={fence}")


def test_installed_stream_only_read_turn(tmp_path):
    import hashlib
    import shutil
    from uuid import uuid4

    from test_streaming_store import provider

    run, target = installed_probe(tmp_path)
    revision = "sha256:" + hashlib.sha256(b"3.14").hexdigest()
    selection = dict(path="version.txt", revision=revision, start=0, end=4, max_bytes=4)
    evidence = {"kind": "evidence", "source": {"path": "version.txt", "revision": revision,
                "encoding": "utf-8", "bytes": 4, "characters": 4}, "start": 0, "end": 4,
                "text": "3.14", "selected_bytes": 4}
    paths, proposals = [], {}

    def respond(handler, request):
        paths.append(handler.path)
        prefix = handler.path.split("/")[1]
        selected = json.loads((tmp_path / (prefix + ".ready")).read_text(encoding="utf-8"))
        assert [tool["name"] for tool in selected] == ["read_file"]
        streamed = prefix != "read-json"
        media = "text/event-stream" if streamed else "application/json"
        assert handler.headers["Accept"] == media and request["stream"] is streamed
        common = {"stream": streamed, "model": "reader", "tools": selected}
        if prefix != "adapter":
            common["instructions"] = "Use only the approved read."
        if prefix not in proposals:
            prompt = "Which version?"
            initial = prompt if prefix == "adapter" else [{"role": "user", "content": prompt}]
            assert request == {**common, "input": initial}
            call_id = "lost-read-1" if prefix == "lost-stream" else "read-1"
            call = {**proposed_read(), "call_id": call_id, "arguments": json.dumps(selection)}
            response = {"id": uuid4().hex, "status": "completed", "output": [call]}
            proposals[prefix] = response
            events = [{"type": "response.completed", "response": response}]
        else:
            first = proposals[prefix]
            expected = {"type": "function_call_output", "call_id": first["output"][0]["call_id"],
                        "output": json.dumps(evidence, separators=(",", ":"))}
            assert request == {**common, "previous_response_id": first["id"], "input": [expected]}
            version = json.loads(request["input"][0]["output"])["text"]
            terminal = completed("Selected version: " + version)
            response = terminal["response"]
            events = [delta("preview only")]
            if prefix != "lost-stream":
                events.append(terminal)
        body = b"".join(map(sse_frame, events)) if streamed else json.dumps(response).encode()
        handler.send_response(200)
        handler.send_header("Content-Type", media)
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)
        handler.wfile.flush()

    with provider(respond=respond) as (base, requests):
        report = run(inspect.getsource(_installed_read_host) + "\n_installed_read_host()", target, base)
    assert paths == [f"/{prefix}/v1/responses" for prefix in (
        "adapter", "read-json", "read-json", "memory-stream", "memory-stream",
        "read-stream", "read-stream", "lost-stream", "lost-stream")]
    assert len(requests) == len(paths)
    journal = Path(__file__).resolve().parents[1] / ".state" / "atdd-stream-only.sqlite"
    journal.parent.mkdir(exist_ok=True)
    shutil.copyfile(tmp_path / "turns.sqlite", journal)
    print(report, end="")
