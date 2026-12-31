from contextlib import closing, contextmanager
from hashlib import sha256
from pathlib import Path
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer
from functools import partial
import http.client
import inspect
import json
import os
import sqlite3
import subprocess
import sys
import threading
import traceback

import pytest
from test_cli import completed, installed_cli, provider, saved_state_snapshot

from plaino.cancellation import CancellationRequested, CancellationToken
from plaino.responses import ResponsesClient
from plaino.streaming_turn import StreamingTurn
import plaino.streaming as streaming
from plaino.streaming import (
    MAX_FRAME_BYTES,
    IncompleteSSEFrameError,
    SSEFrameTooLargeError,
    iter_sse,
)


class _FileChunks:
    def __init__(self, path, chunks, failure=None, on_pull=None):
        path.write_bytes(b"".join(chunks))
        self.file = path.open("rb")
        self.sizes = iter(map(len, chunks))
        self.failure = failure
        self.on_pull = on_pull
        self.iter_calls = 0
        self.next_calls = 0
        self.close_calls = 0

    def __iter__(self):
        self.iter_calls += 1
        return self

    def __next__(self):
        self.next_calls += 1
        try:
            size = next(self.sizes)
        except StopIteration:
            if self.failure is not None:
                raise self.failure
            raise
        chunk = self.file.read(size)
        if self.on_pull is not None:
            self.on_pull(self.next_calls)
        return chunk

    def close(self):
        self.close_calls += 1
        self.file.close()


class _ChunkSource:
    def __init__(self, reader):
        self.reader = reader
        self.iter_calls = 0
        self.close_calls = 0

    def __iter__(self):
        self.iter_calls += 1
        return self.reader

    def close(self):
        self.close_calls += 1
        raise AssertionError("the iterable is not the acquired reader")


@pytest.fixture
def file_chunks(tmp_path):
    sources = []

    def create(chunks, failure=None, on_pull=None):
        reader = _FileChunks(tmp_path / f"stream-{len(sources)}.sse", chunks, failure, on_pull)
        source = _ChunkSource(reader)
        sources.append(source)
        return source

    yield create
    for source in sources:
        source.reader.file.close()


def test_cancellation_configuration_is_strict_immediate_and_keyword_only(file_chunks):
    source = file_chunks([b"data: {}\n\n"])

    class Lookalike:
        def checkpoint(self):
            pytest.fail("invalid cancellation must not be invoked")

    for invalid in (False, 0, 1, "cancel", [], object(), Lookalike()):
        with pytest.raises(TypeError) as caught:
            iter_sse(source, cancellation=invalid)
        assert str(caught.value) == "cancellation must be a CancellationToken or None"
    with pytest.raises(TypeError):
        iter_sse(source, False, CancellationToken())
    assert source.iter_calls == source.reader.next_calls == source.reader.close_calls == 0
    assert not source.reader.file.closed


def test_cancellation_is_lazy_and_pre_requested_token_prevents_acquisition(file_chunks):
    class ObservedToken(CancellationToken):
        checkpoints = 0

        def checkpoint(self):
            self.checkpoints += 1
            super().checkpoint()

    token = ObservedToken(turn_id="local-sse")
    token.request("  stop caf\u00e9 \U0001f30d  ")
    for owned in (False, True):
        source = file_chunks([b"data: {}\n\n"])
        unstarted = iter_sse(source, close_chunks=owned, cancellation=token)
        unstarted.close()
        assert token.checkpoints == 0
        events = iter_sse(source, close_chunks=owned, cancellation=token)
        assert token.checkpoints == 0
        with pytest.raises(CancellationRequested) as caught:
            next(events)
        assert caught.value.reason == "  stop caf\u00e9 \U0001f30d  "
        assert caught.value.turn_id == "local-sse"
        assert source.iter_calls == source.reader.next_calls == source.reader.close_calls == 0
        assert not source.reader.file.closed
        token.checkpoints = 0
    assert not token.snapshot().stopped
    assert not token.snapshot().external_outcome_unknown
    assert not token.snapshot().closed


@pytest.mark.parametrize("terminal", [
    b'data: {"type":"response.completed","response":{"status":"completed"}}\n\n',
    b"data: [DONE]\r\n\r\n",
])
def test_cancel_during_pull_preserves_earlier_unicode_and_suppresses_terminal(file_chunks, terminal):
    token = CancellationToken(turn_id="partial-turn")

    def cancel_terminal(pull):
        if pull == 2:
            token.request("stop before terminal")

    source = file_chunks([
        b'data: {"delta":"caf\xc3\xa9 e\xcc\x81"}\n\n'
        b'data: {"delta":"\xf0\x9f\x8c\x8d"}\n\n',
        terminal,
        b"unrequested tail",
    ], on_pull=cancel_terminal)
    reader = source.reader
    events = iter_sse(source, close_chunks=True, cancellation=token)
    delivered = [next(events), next(events)]
    with pytest.raises(CancellationRequested) as caught:
        next(events)
    # Retain both the exception traceback and reader: GC must not be the closer.
    assert caught.value.__traceback__ is not None
    assert caught.value.reason == "stop before terminal"
    assert caught.value.turn_id == "partial-turn"
    assert delivered == [{"delta": "caf\u00e9 e\u0301"}, {"delta": "\U0001f30d"}]
    assert reader.file.closed
    assert reader.next_calls == 2
    assert reader.close_calls == source.iter_calls == 1
    assert reader.iter_calls == source.close_calls == 0
    assert list(events) == []
    events.close()
    assert reader.close_calls == 1
    assert not token.snapshot().stopped
    assert not token.snapshot().external_outcome_unknown
    assert not token.snapshot().closed


@pytest.mark.parametrize("owned", [False, True])
def test_heartbeat_cancellation_stops_without_data_eof_or_another_pull(file_chunks, owned):
    token = CancellationToken()

    def cancel_heartbeat(pull):
        if pull == 3:
            token.request("heartbeat stop")

    source = file_chunks([
        b": first heartbeat\r\n\r\n", b"\n\r\n", b": stop here\n\n", b": caller tail\n\n",
    ], on_pull=cancel_heartbeat)
    reader = source.reader
    events = iter_sse(source, close_chunks=owned, cancellation=token)
    with pytest.raises(CancellationRequested, match="heartbeat stop") as caught:
        next(events)
    assert caught.value.__traceback__ is not None
    assert reader.next_calls == 3
    assert source.iter_calls == 1
    assert reader.iter_calls == source.close_calls == 0
    assert reader.close_calls == int(owned)
    assert reader.file.closed is owned
    if not owned:
        assert next(reader) == b": caller tail\n\n"
    events.close()
    assert reader.close_calls == int(owned)


def test_http_heartbeat_stop_keeps_unknown_attempts(tmp_path, monkeypatch):
    from plaino.store import TurnStore
    from plaino.streaming_store import DurableStreamingTurnError, DurableStreamingTurnRunner

    state = tmp_path / "stop.sqlite"
    token = CancellationToken(turn_id="heartbeat")
    first = b": still working\r\n\r\n"
    second = b": another heartbeat\n\n"
    received = bytearray()
    reading_again = threading.Event()
    disconnected = threading.Event()
    requests, errors = [], []
    read = http.client.HTTPResponse.read1

    def observe_read(response, size=-1):
        if received == first:
            reading_again.set()
        chunk = read(response, size)
        received.extend(chunk)
        return chunk

    monkeypatch.setattr(http.client.HTTPResponse, "read1", observe_read)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_POST(self):
            self.close_connection = True
            self.connection.settimeout(3)
            requests.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(first)
            assert reading_again.wait(3), "client did not consume the first heartbeat"
            assert token.request("stop during heartbeat read")
            self.wfile.write(second)
            try:
                assert self.rfile.read(1) == b""
            except (ConnectionResetError, ConnectionAbortedError):
                pass
            disconnected.set()

    class HeartbeatServer(HTTPServer):
        def handle_error(self, request, client_address):
            errors.append(sys.exception())

    with HeartbeatServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        base = f"http://127.0.0.1:{server.server_port}/stop/v1"
        try:
            with TurnStore(state) as store:
                store.create_session("chat")
                client = ResponsesClient(base, timeout=10, stream_cancellation=token)
                runner = DurableStreamingTurnRunner(client, store)
                with pytest.raises(DurableStreamingTurnError) as stopped:
                    runner.run("chat", "Start", model="local-test")
                assert not errors, errors
                assert stopped.value.code == "stream_unknown"
                assert stopped.value.stream_result.status == "cancelled"
                assert disconnected.wait(3), "client did not release the open stream"
                assert received.startswith(first) and len(received) > len(first)
                assert (first + second).startswith(received)
                assert token.requested and not token.snapshot().closed

            with TurnStore(state) as store:
                runner = DurableStreamingTurnRunner(ResponsesClient(base, timeout=3), store)
                turn, = runner.recover("chat")
                assert turn["status"] == "needs_reconciliation"
                assert {effect["tool_call"]["type"] for effect in turn["effects"]
                        if effect["status"] == "unknown"} == {"model_request", "stream_publication"}
                evidence, = [effect["tool_call"]["arguments"]["observation"] for effect in turn["effects"]
                             if effect["tool_call"]["type"] == "stream_evidence"]
                print(evidence["status"])
                assert evidence["status"] == "cancelled"
                assert evidence["raw_evidence"] == [] and evidence["terminal_status"] is None
                with pytest.raises(DurableStreamingTurnError) as fenced:
                    runner.run("chat", "Continue", model="local-test")
                assert fenced.value.code == "needs_reconciliation"
                assert runner.recover("chat") == [turn]
                assert store.messages("chat") == []
        finally:
            server.shutdown()
            thread.join(timeout=3)
            assert not thread.is_alive()
            if errors:
                raise errors[0]
    assert not errors, errors
    assert requests == [("/stop/v1/responses", {"model": "local-test", "stream": True,
                                              "input": [{"role": "user", "content": "Start"}]})]


def test_cancel_between_events_in_one_chunk_prevents_another_reader_pull(file_chunks):
    token = CancellationToken()
    source = file_chunks([b'data: {"delta":"first"}\n\ndata: {}\n\n', b"unrequested"])
    events = iter_sse(source, cancellation=token)
    assert next(events) == {"delta": "first"}
    token.request("stop between events")
    with pytest.raises(CancellationRequested, match="stop between events"):
        next(events)
    assert source.reader.next_calls == 1
    assert not source.reader.file.closed
    assert next(source.reader) == b"unrequested"


def test_cancel_between_bounded_segments_stops_decoding_large_valid_chunk(monkeypatch):
    decoded_sizes = []
    real_decoder = streaming.codecs.getincrementaldecoder("utf-8")

    class ObservedDecoder(real_decoder):
        def decode(self, value, final=False):
            decoded_sizes.append(len(value))
            return super().decode(value, final=final)

    class SegmentToken(CancellationToken):
        def checkpoint(self):
            # Request deterministically at the first checkpoint after decoding
            # starts, rather than relying on a thread or a particular call count.
            if decoded_sizes and not self.requested:
                self.request("stop between segments")
            super().checkpoint()

    wire = b'data: {"delta":"' + b"x" * (128 * 1024) + b'"}\n\n'
    assert list(iter_sse([wire])) == [{"delta": "x" * (128 * 1024)}]
    monkeypatch.setattr(streaming.codecs, "getincrementaldecoder", lambda _: ObservedDecoder)
    token = SegmentToken()
    with pytest.raises(CancellationRequested, match="stop between segments"):
        next(iter_sse([wire], cancellation=token))
    assert len(decoded_sizes) == 1
    assert 0 < decoded_sizes[0] <= 4096
    assert not token.snapshot().stopped


def test_cancel_during_json_decode_prevents_event_delivery(monkeypatch):
    token = CancellationToken()
    real_loads = streaming.json.loads

    def loads(*args, **kwargs):
        result = real_loads(*args, **kwargs)
        token.request("stop during JSON")
        return result

    monkeypatch.setattr(streaming.json, "loads", loads)
    events = iter_sse([b'data: {"delta":"not delivered"}\n\n'], cancellation=token)
    with pytest.raises(CancellationRequested, match="stop during JSON"):
        next(events)


def test_cancel_during_reader_acquisition_prevents_first_pull_and_closes_reader(file_chunks):
    token = CancellationToken()
    source = file_chunks([b"data: {}\n\n"])

    class CancellingSource(_ChunkSource):
        def __iter__(self):
            reader = super().__iter__()
            token.request("stop after acquisition")
            return reader

    source = CancellingSource(source.reader)
    with pytest.raises(CancellationRequested, match="stop after acquisition"):
        next(iter_sse(source, close_chunks=True, cancellation=token))
    assert source.iter_calls == source.reader.close_calls == 1
    assert source.reader.next_calls == source.close_calls == 0
    assert source.reader.file.closed


def test_cancel_during_done_decoding_prevents_successful_exhaustion(monkeypatch):
    token = CancellationToken()
    real_decoder = streaming.codecs.getincrementaldecoder("utf-8")

    class CancellingDecoder(real_decoder):
        def decode(self, value, final=False):
            result = super().decode(value, final=final)
            # The data line segment includes its prefix; this standalone LF
            # is the blank delimiter that accepts DONE in the same segment.
            if value == b"\n":
                token.request("stop at DONE")
            return result

    monkeypatch.setattr(streaming.codecs, "getincrementaldecoder", lambda _: CancellingDecoder)
    with pytest.raises(CancellationRequested, match="stop at DONE"):
        next(iter_sse([b"data: [DONE]\n\n"], cancellation=token))


def test_cancel_during_eof_pull_prevents_successful_exhaustion(file_chunks):
    token = CancellationToken()
    source = file_chunks([b'data: {"delta":"delivered"}\n\n'])

    def chunks():
        yield next(source.reader)
        token.request("stop at EOF")

    events = iter_sse(chunks(), cancellation=token)
    assert next(events) == {"delta": "delivered"}
    with pytest.raises(CancellationRequested, match="stop at EOF"):
        next(events)


def test_cancellation_remains_primary_when_synchronous_cleanup_fails(file_chunks):
    token = CancellationToken()
    source = file_chunks([b"\n\n"], on_pull=lambda _: token.request("stop"))
    cleanup_failure = OSError("cleanup failed")

    def close():
        source.reader.close_calls += 1
        raise cleanup_failure

    source.reader.close = close
    events = iter_sse(source, close_chunks=True, cancellation=token)
    with pytest.raises(CancellationRequested, match="stop") as caught:
        next(events)
    assert caught.value.__cause__ is cleanup_failure
    assert not source.reader.file.closed
    events.close()
    assert list(events) == []
    assert source.reader.close_calls == 1


def test_cancel_during_cleanup_prevents_success_without_repeating_close(file_chunks):
    token = CancellationToken()
    source = file_chunks([b"data: [DONE]\n\n"])
    reader_close = source.reader.close

    def close():
        reader_close()
        token.request("stop during cleanup")

    source.reader.close = close
    events = iter_sse(source, close_chunks=True, cancellation=token)
    with pytest.raises(CancellationRequested, match="stop during cleanup"):
        next(events)
    assert source.reader.file.closed
    assert source.reader.close_calls == 1
    events.close()
    assert source.reader.close_calls == 1


def test_cancellation_rejects_deferred_cleanup_without_executing_or_retrying(file_chunks):
    invoked = []

    def deferred():
        invoked.append("deferred body")
        yield

    for recognizably_deferred in (False, True):
        token = CancellationToken()
        source = file_chunks([b"\n\n"], on_pull=lambda _: token.request("stop"))
        result = deferred()

        def close():
            source.reader.close_calls += 1
            return result

        source.reader.close = deferred if recognizably_deferred else close
        events = iter_sse(source, close_chunks=True, cancellation=token)
        with pytest.raises(CancellationRequested, match="stop") as caught:
            next(events)
        assert isinstance(caught.value.__cause__, TypeError)
        assert str(caught.value.__cause__) == "SSE chunk reader close must complete synchronously"
        assert inspect.getgeneratorstate(result) == inspect.GEN_CREATED
        assert not source.reader.file.closed
        events.close()
        assert source.reader.close_calls == (0 if recognizably_deferred else 1)
        result.close()
    assert invoked == []


@pytest.mark.parametrize("cancellation", [None, CancellationToken()])
def test_active_cancellation_preserves_protocol_values_and_done(cancellation):
    wire = (
        b'\xef\xbb\xbf: heartbeat\r\n\r\n'
        b'data: {"delta":"caf\xc3\xa9 e\xcc\x81 \xf0\x9f\x8c\x8d"}\r\r'
        b'data: {\ndata: "type":"custom","value":[1,true,null]}\n\n'
        b'data: [DONE]\r\n\r\n\xff'
    )
    expected = [
        {"delta": "caf\u00e9 e\u0301 \U0001f30d"},
        {"type": "custom", "value": [1, True, None]},
    ]
    for split in range(len(wire) + 1):
        assert list(iter_sse((wire[:split], wire[split:]), cancellation=cancellation)) == expected
    events = iter_sse([b'data: {"delta":"kept"}\n\ndata: {bad}\n\n'], cancellation=cancellation)
    assert next(events) == {"delta": "kept"}
    with pytest.raises(ValueError, match="valid JSON"):
        next(events)
    assert list(iter_sse([b": heartbeat\n\n", b""], cancellation=cancellation)) == []


def test_owned_reader_releases_real_file_at_eof(file_chunks):
    source = file_chunks([b'data: {"delta":"caf\xc3\xa9 \xf0\x9f\x8c\x8d"}\n\n'])
    reader = source.reader  # Keep the reader and handle alive independently of the parser.

    assert list(iter_sse(source, close_chunks=True)) == [{"delta": "caf\u00e9 \U0001f30d"}]

    assert reader.file.closed
    assert reader.close_calls == 1
    assert source.iter_calls == 1
    assert reader.iter_calls == source.close_calls == 0


def test_ownership_configuration_is_strict_immediate_and_keyword_only(file_chunks):
    source = file_chunks([b"data: {}\n\n"])
    for invalid in (None, 0, 1, "true", [], object()):
        with pytest.raises(TypeError) as caught:
            iter_sse(source, close_chunks=invalid)
        assert str(caught.value) == "close_chunks must be a bool"
    with pytest.raises(TypeError):
        iter_sse(source, True)
    assert source.iter_calls == source.reader.next_calls == source.reader.close_calls == 0
    assert not source.reader.file.closed


def test_unstarted_parsers_never_acquire_or_release_a_reader(file_chunks):
    for owned in (False, True):
        source = file_chunks([b"data: {}\n\n"])
        events = iter_sse(source, close_chunks=owned)
        assert source.iter_calls == source.reader.next_calls == source.reader.close_calls == 0
        events.close()
        assert source.iter_calls == source.reader.next_calls == source.reader.close_calls == 0
        assert not source.reader.file.closed


def test_owned_done_closes_acquired_reader_without_pulling_throwing_tail(file_chunks):
    source = file_chunks([
        b'data: {"delta":"e\xcc\x81"}\n\n',
        b'data: {"delta":"\xf0\x9f\x8c\x8d"}\n\ndata: [DONE]\n\n\xff',
    ], AssertionError("must not read after DONE"))
    reader = source.reader

    assert list(iter_sse(source, close_chunks=True)) == [{"delta": "e\u0301"}, {"delta": "\U0001f30d"}]
    assert reader.file.closed
    assert reader.next_calls == 2
    assert reader.close_calls == source.iter_calls == 1
    assert reader.iter_calls == source.close_calls == 0


@pytest.mark.parametrize("tail, error_type, diagnostic", [
    (b"data: \xff\n\n", ValueError, "UTF-8"),
    (b"data: {broken}\n\n", ValueError, "valid JSON"),
    (b":" + b"x" * MAX_FRAME_BYTES, SSEFrameTooLargeError, "exceeds"),
    (b'data: {"delta":"unfinished"}', IncompleteSSEFrameError, "unterminated"),
], ids=["invalid-utf8", "invalid-json", "over-limit", "incomplete"])
def test_owned_failure_closes_file_after_delivering_earlier_event_once(
    file_chunks, tail, error_type, diagnostic,
):
    chunks = [b'data: {"delta":"caf\xc3\xa9"}\n\n' + tail]
    if error_type is not IncompleteSSEFrameError:
        chunks.append(b"never read")
    source = file_chunks(chunks)
    reader = source.reader
    events = iter_sse(source, close_chunks=True)

    assert next(events) == {"delta": "caf\u00e9"}
    assert not reader.file.closed
    with pytest.raises(error_type, match=diagnostic):
        next(events)
    assert reader.file.closed
    assert reader.close_calls == source.iter_calls == 1
    assert reader.iter_calls == source.close_calls == 0
    assert reader.next_calls == (2 if error_type is IncompleteSSEFrameError else 1)
    assert list(events) == []
    events.close()
    assert reader.close_calls == 1


def test_owned_input_failure_closes_file_and_preserves_original_exception(file_chunks):
    failure = OSError("reader disconnected")
    source = file_chunks([b'data: {"sequence":1}\n\n'], failure)
    events = iter_sse(source, close_chunks=True)
    assert next(events) == {"sequence": 1}
    with pytest.raises(OSError) as caught:
        next(events)
    assert caught.value is failure
    assert source.reader.file.closed
    assert source.reader.close_calls == source.iter_calls == 1
    assert source.close_calls == 0


def test_owned_consumer_close_releases_file_without_advancing_reader(file_chunks):
    source = file_chunks([b'data: {"sequence":1}\n\n', b"unread"])
    reader = source.reader
    events = iter_sse(source, close_chunks=True)
    assert next(events) == {"sequence": 1}
    assert not reader.file.closed

    events.close()
    events.close()
    assert reader.file.closed
    assert reader.close_calls == reader.next_calls == source.iter_calls == 1
    assert source.close_calls == 0


def test_owned_reader_that_is_its_own_iterable_is_acquired_once(file_chunks):
    reader = file_chunks([b"data: {}\n\n"]).reader
    assert list(iter_sse(reader, close_chunks=True)) == [{}]
    assert reader.iter_calls == reader.close_calls == 1
    assert reader.file.closed


def test_borrowed_readers_remain_open_and_caller_can_consume_remaining_chunks(file_chunks):
    for options in ({}, {"close_chunks": False}):
        for ending in ("done", "close", "failure", "eof"):
            first = {
                "done": b"data: [DONE]\n\n",
                "close": b"data: {}\n\n",
                "failure": b"data: {bad}\n\n",
                "eof": b"data: {}\n\n",
            }[ending]
            source = file_chunks([first] + ([] if ending == "eof" else [b"caller tail"]))
            reader = source.reader
            events = iter_sse(source, **options)
            if ending == "close":
                assert next(events) == {}
            elif ending == "failure":
                with pytest.raises(ValueError, match="valid JSON"):
                    next(events)
            else:
                assert list(events) == ([{}] if ending == "eof" else [])
            events.close()
            assert not reader.file.closed
            assert reader.close_calls == source.close_calls == 0
            if ending != "eof":
                assert next(reader) == b"caller tail"


def test_owned_iterator_without_close_is_supported():
    assert list(iter_sse([b"data: {}\n\n"], close_chunks=True)) == [{}]


def test_cleanup_error_is_visible_on_eof_done_and_consumer_close(file_chunks):
    for ending in ("eof", "done", "close"):
        source = file_chunks([b"data: {}\n\n"] + ([b"data: [DONE]\n\n"] if ending == "done" else []))
        failure = OSError("release failed")

        def close():
            source.reader.close_calls += 1
            raise failure

        source.reader.close = close
        events = iter_sse(source, close_chunks=True)
        assert next(events) == {}
        with pytest.raises(OSError) as caught:
            if ending == "close":
                events.close()
            else:
                next(events)
        assert caught.value is failure
        events.close()
        assert source.reader.close_calls == 1


def test_cleanup_failure_is_chained_under_primary_parser_or_input_error(file_chunks):
    for input_failure in (None, OSError("input failed")):
        source = file_chunks([b"data: {bad}\n\n"] if input_failure is None else [], input_failure)
        cleanup_failure = OSError("cleanup failed")

        def close():
            source.reader.close_calls += 1
            raise cleanup_failure

        source.reader.close = close
        events = iter_sse(source, close_chunks=True)
        with pytest.raises(ValueError if input_failure is None else OSError) as caught:
            next(events)
        if input_failure is None:
            assert str(caught.value) == "SSE data event is not valid JSON"
        else:
            assert caught.value is input_failure
        assert caught.value.__cause__ is cleanup_failure
        events.close()
        assert source.reader.close_calls == 1


def test_recognizably_deferred_close_is_rejected_without_running_its_body(file_chunks):
    invoked = []

    async def coroutine_close():
        invoked.append("coroutine")

    def generator_close():
        invoked.append("generator")
        yield

    async def async_generator_close():
        invoked.append("async generator")
        yield

    class DeferredClose:
        async def __call__(self):
            invoked.append("callable")

    class BoundClose:
        async def close(self):
            invoked.append("bound")

    for close in (coroutine_close, generator_close, async_generator_close,
                  DeferredClose(), partial(coroutine_close), BoundClose().close):
        source = file_chunks([])
        source.reader.close = close
        with pytest.raises(TypeError, match="close must complete synchronously"):
            list(iter_sse(source, close_chunks=True))
        assert not source.reader.file.closed
    assert invoked == []


def test_returned_deferred_cleanup_is_rejected_and_fresh_coroutine_disposed(file_chunks, recwarn):
    invoked = []

    async def coroutine():
        invoked.append("coroutine")

    def generator():
        invoked.append("generator")
        yield

    async def async_generator():
        invoked.append("async generator")
        yield

    class Awaitable:
        def __await__(self):
            invoked.append("awaitable")
            yield

    results = [coroutine(), generator(), async_generator(), Awaitable()]
    for result in results:
        source = file_chunks([])

        def close():
            source.reader.close_calls += 1
            return result

        source.reader.close = close
        events = iter_sse(source, close_chunks=True)
        with pytest.raises(TypeError, match="close must complete synchronously"):
            next(events)
        events.close()
        assert source.reader.close_calls == 1
        assert not source.reader.file.closed
    assert invoked == []
    assert inspect.getcoroutinestate(results[0]) == inspect.CORO_CLOSED
    assert inspect.getgeneratorstate(results[1]) == inspect.GEN_CREATED
    assert not [warning for warning in recwarn if issubclass(warning.category, RuntimeWarning)]


def test_incremental_utf8_survives_splits_inside_multibyte_characters():
    chunks = (
        b'data: {"type":"response.output_text.delta","delta":"caf\xc3',
        b'\xa9 \xe2\x98',
        b'\x95"}\r',
        b'\n\r',
        b'\n',
    )

    assert list(iter_sse(chunks)) == [
        {"type": "response.output_text.delta", "delta": "café ☕"},
    ]


def test_comments_fields_multiline_data_and_crlf_and_lf_preserve_event_order():
    chunks = (
        b": keepalive\r\nevent: response.created\r\ndata: {\r\n",
        b'data: "type":"response.created"}\r\n\r\n',
        b'data: {"type":"response.function_call_arguments.delta","delta":"{\\"x\\":1}"}\n\n',
        b'data: {"type":"response.custom.telemetry","sequence_number":3,"opaque":{"n":0}}\n\n',
        b'data: {"type":"response.completed","response":{"usage":{"input_tokens":8,"output_tokens":2}}}\n\n',
    )

    assert list(iter_sse(chunks)) == [
        {"type": "response.created"},
        {"type": "response.function_call_arguments.delta", "delta": '{"x":1}'},
        {"type": "response.custom.telemetry", "sequence_number": 3, "opaque": {"n": 0}},
        {"type": "response.completed", "response": {"usage": {
            "input_tokens": 8, "output_tokens": 2,
        }}},
    ]


def test_provider_error_event_is_returned_as_an_event_without_rewriting_payload():
    error = {
        "type": "error",
        "code": "rate_limit_exceeded",
        "message": "Try again later",
        "param": None,
        "sequence_number": 42,
    }
    encoded = (
        b'data: {"type":"error","code":"rate_limit_exceeded",'
        b'"message":"Try again later","param":null,"sequence_number":42}\n\n'
    )

    assert list(iter_sse((encoded,))) == [error]


def test_large_valid_frame_is_delivered_without_a_small_line_limit():
    text_bytes = b"x" * (128 * 1024)
    wire_event = b'data: {"type":"response.output_text.delta","delta":"' + text_bytes + b'"}\n\n'

    events = list(iter_sse((wire_event[:17000], wire_event[17000:])))

    assert len(events) == 1
    assert events[0]["type"] == "response.output_text.delta"
    assert len(events[0]["delta"]) == 128 * 1024
    assert events[0]["delta"].encode("utf-8") == text_bytes


def test_frame_larger_than_the_documented_limit_fails_explicitly():
    oversized = b"data: " + (b"x" * MAX_FRAME_BYTES) + b"\n\n"

    with pytest.raises(SSEFrameTooLargeError, match="exceeds"):
        list(iter_sse((oversized,)))


def test_frame_exactly_at_the_documented_limit_is_accepted():
    prefix = b'data: {"type":"response.custom","padding":"'
    suffix = b'"}\n\n'
    padding_length = MAX_FRAME_BYTES - len(prefix) - len(suffix)
    frame = prefix + (b"p" * padding_length) + suffix

    events = list(iter_sse((frame,)))

    assert len(frame) == MAX_FRAME_BYTES
    assert events == [{"type": "response.custom", "padding": "p" * padding_length}]


def test_done_terminates_iteration_without_reading_later_chunks():
    later_chunks = []

    def chunks():
        yield b'data: {"type":"response.created"}\n\n'
        yield b"data: [DONE]\n\n"
        later_chunks.append(True)
        yield b'data: {"type":"response.completed"}\n\n'

    assert list(iter_sse(chunks())) == [{"type": "response.created"}]
    assert later_chunks == []


def test_complete_eof_after_event_delimiter_is_valid_and_incomplete_tails_fail():
    assert list(iter_sse((b'data: {"type":"response.created"}\n\n',))) == [
        {"type": "response.created"},
    ]
    for tail in (
        b'data: {"type":"response.created"}',
        b'data: {"type":"response.created"}\n',
        b": unfinished comment",
    ):
        with pytest.raises(IncompleteSSEFrameError, match="unterminated"):
            list(iter_sse((tail,)))


def test_malformed_utf8_json_and_non_object_payloads_are_rejected():
    with pytest.raises(ValueError, match="UTF-8"):
        list(iter_sse((b"data: \xff\n\n",)))
    with pytest.raises(ValueError, match="valid JSON"):
        list(iter_sse((b"data: {nope}\n\n",)))
    with pytest.raises(ValueError, match="JSON object"):
        list(iter_sse((b"data: [1,2]\n\n",)))


def test_utf8_bom_is_ignored_and_non_bytes_chunks_are_rejected():
    assert list(iter_sse((b'\xef\xbb\xbfdata: {"type":"response.created"}\n\n',))) == [
        {"type": "response.created"},
    ]
    with pytest.raises(TypeError, match="must be bytes"):
        list(iter_sse(("data: {}\n\n",)))


@pytest.mark.parametrize("ending", [b"\n\n", b"\r\n\r\n", b"\r\r"])
def test_valid_events_precede_later_utf8_failure_regardless_of_chunk_split(ending):
    wire = b'data: {"type":"response.created"}' + ending + b"data: \xff\n\n"

    for split in range(len(wire) + 1):
        events = iter_sse((wire[:split], b"", wire[split:]))
        assert next(events) == {"type": "response.created"}, split
        with pytest.raises(ValueError, match="UTF-8"):
            next(events)


@pytest.mark.parametrize("ending", [b"\n\n", b"\r\n\r\n", b"\r\r"])
def test_done_ignores_malformed_bytes_in_the_same_chunk(ending):
    wire = b"data: [DONE]" + ending + b"\xffdata: {not JSON}\n\n"

    for split in range(len(wire) + 1):
        assert list(iter_sse((wire[:split], wire[split:]))) == [], split


def test_every_byte_boundary_preserves_nested_values_and_transport_order():
    wire = (
        b'\xef\xbb\xbf: heartbeat\r\nevent: ignored\r\nid: 7\r\nretry: 50\r\n'
        b'data:{\r\ndata: "type":"response.output_text.delta",\r\n'
        b'data: "delta":"\xf0\x9f\x8c\x8d e\xcc\x81\\n", "opaque":[null,false,0,{"key":"  value  "}]}\r\n\r\n'
        b'data: {"type":"response.function_call_arguments.delta","delta":"{\\"x\\":1}"}\n\n'
        b'data: {"type":"response.completed","response":{"usage":{"output_tokens":2}}}\n\n'
        b'data: {"type":"error","code":"bad_request","message":"no","param":null}\r\r'
        b'data: [DONE]\n\n'
    )
    expected = [
        {"type": "response.output_text.delta", "delta": "\U0001f30d e\u0301\n",
         "opaque": [None, False, 0, {"key": "  value  "}]},
        {"type": "response.function_call_arguments.delta", "delta": '{"x":1}'},
        {"type": "response.completed", "response": {"usage": {"output_tokens": 2}}},
        {"type": "error", "code": "bad_request", "message": "no", "param": None},
    ]

    for split in range(len(wire) + 1):
        assert list(iter_sse((wire[:split], wire[split:]))) == expected, split
    assert list(iter_sse(bytes([byte]) for byte in wire)) == expected


@pytest.mark.parametrize("ending", [b"\n\n", b"\r\r", b"\r\n\r"])
def test_complete_event_is_available_before_requesting_another_chunk(ending):
    requested = []

    def chunks():
        requested.append(1)
        yield b'data: {"delta":"first"}' + ending
        requested.append(2)
        yield b'data: {"delta":"second"}\n\n'

    events = iter_sse(chunks())
    assert requested == []
    assert next(events) == {"delta": "first"}
    assert requested == [1]
    assert next(events) == {"delta": "second"}
    assert requested == [1, 2]
    with pytest.raises(StopIteration):
        next(events)


@pytest.mark.parametrize("budget", ["frame", "stream"])
def test_cr_at_byte_limit_waits_for_exactly_one_deciding_pull(file_chunks, budget):
    frame = b"data: {}\r\r"
    if budget == "frame":
        frame = b":" + b"x" * (MAX_FRAME_BYTES - len(frame) - 2) + b"\r" + frame
        limit, error = None, SSEFrameTooLargeError
    else:
        limit, error = len(frame), streaming.SSEStreamTooLargeError

    for tail in ([], [b"\n"], [b"d"]):
        source = file_chunks([frame, *tail])
        events = iter_sse(source, max_stream_bytes=limit, close_chunks=True)
        if tail == [b"\n"]:
            with pytest.raises(error):
                next(events)
        else:
            assert next(events) == {}
            events.close()
        assert source.reader.next_calls == 2
        assert source.reader.close_calls == 1


def test_optional_lf_after_delivery_still_counts_toward_stream_budget(file_chunks):
    first, second = b"data: {}\r\r", b'data: {"next":true}\n\n'
    source = file_chunks([first, b"\n", second], failure=AssertionError("read past overflow"))
    events = iter_sse(source, max_stream_bytes=len(first + second))
    assert next(events) == {} and source.reader.next_calls == 1
    with pytest.raises(streaming.SSEStreamTooLargeError):
        next(events)
    assert source.reader.next_calls == 3


def _installed_python(target, directory, *arguments):
    return subprocess.run(
        [sys.executable, "-B", "-P", "-S", "-W", "error", *arguments],
        cwd=directory, capture_output=True, encoding="utf-8", timeout=20,
        env={**os.environ, "PYTHONPATH": str(target), "CHAT_KEY": "synthetic-loopback-only"},
    )


def test_installed_sse_delivers_before_throwing_tail(installed_cli, tmp_path):
    _, target = installed_cli
    result = _installed_python(target, tmp_path, "-c", r'''
from plaino.streaming import iter_sse

for parts in ([b'data: {"index":1}\r\r'], [b'data: {"index":1}\r', b'\r']):
    pulls = []
    def chunks():
        for part in [*parts, b'\n', b'data: {"text":"\xc3', b'\xa9"}\r\r', b'data: [DONE]\r\r']:
            pulls.append(part)
            yield part
        raise AssertionError("read past terminator")

    events = iter_sse(chunks())
    assert next(events) == {"index": 1} and pulls == parts
    assert next(events) == {"text": "\u00e9"} and len(pulls) == len(parts) + 3
    assert list(events) == [] and len(pulls) == len(parts) + 4
''')
    assert result.returncode == 0, result.stderr


_READER_BRIDGE = '''
import asyncio
from functools import partial
import inspect
import os
from pathlib import Path
import plaino.streaming
from plaino.streaming import iter_sse

assert Path(plaino.streaming.__file__).resolve().is_relative_to(Path(os.environ["PYTHONPATH"]).resolve())

class SynchronousClose(partial):
    def __call__(self):
        return asyncio.run(super().__call__())

class CloseBinding:
    async def release(self, bridge):
        result = partial.__call__(bridge)
        if inspect.isawaitable(result):
            await result

    def __get__(self, instance, owner):
        if instance is None:
            return self.release
        return lambda: asyncio.run(self.release(instance))

class BoundClose(partial):
    __call__ = CloseBinding()
'''


def test_installed_owned_reader_uses_effective_close(installed_cli, tmp_path):
    _, target = installed_cli
    result = _installed_python(target, tmp_path, "-c", _READER_BRIDGE + r'''
class Reader:
    def __init__(self):
        self.chunks = iter([b'event: response.completed\ndata: {}\n\n'])
        self.acquired = self.releases = 0

    def __iter__(self):
        self.acquired += 1
        return self

    def __next__(self):
        return next(self.chunks)

    def release_now(self):
        self.releases += 1

    async def release(self):
        self.release_now()

for forward in (True, False):
    for ending in ("close", "eof", "borrowed", "unstarted"):
        reader = Reader()
        bridge = SynchronousClose(reader.release)
        reader.close = (lambda: bridge()) if forward else bridge
        events = iter_sse(reader, close_chunks=ending != "borrowed", event_type_from_name=True)
        if ending != "unstarted":
            assert next(events) == {"type": "response.completed"}
            assert reader.releases == 0
        if ending == "eof":
            assert list(events) == [] and reader.releases == 1
        events.close()
        events.close()
        assert reader.acquired == int(ending != "unstarted")
        assert reader.releases == int(ending in ("close", "eof"))

for data, malformed in ((b'data: {}\n\n', False), (b'data: {bad}\n\n', True)):
    reader = Reader()
    reader.chunks = iter([data])
    reader.close = BoundClose(reader.release_now)
    try:
        assert list(iter_sse(reader, close_chunks=True)) == [{}]
        assert not malformed
    except ValueError as error:
        assert malformed and str(error) == "SSE data event is not valid JSON"
        assert error.__cause__ is None
    assert reader.releases == 1
''')
    assert (result.returncode, result.stderr) == (0, ""), result.stderr


_CREATED = {"type": "response.created", "response": {"id": "r-314", "status": "in_progress"}}
_COMPLETED = {"type": "response.completed", "response": completed("Python 3.14.", response_id="r-314")}


@contextmanager
def _reply_server(ending, *, partial_reply):
    wire = b"".join(b"data: " + json.dumps(event).encode() + ending * 2
                    for event in (_CREATED, _COMPLETED))
    posts, errors = [], []
    disconnected = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            self.connection.settimeout(8)
            posts.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(wire[:-len(ending)] if partial_reply else wire)
            self.wfile.flush()
            if not partial_reply:
                try:
                    assert self.rfile.read(1) == b""
                except (ConnectionResetError, ConnectionAbortedError):
                    pass
                disconnected.set()

    class Server(HTTPServer):
        def handle_error(self, request, client_address):
            errors.append(sys.exception())

    with Server(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", posts
        finally:
            server.shutdown()
            thread.join(timeout=3)
            assert not thread.is_alive()
            if errors:
                raise errors[0]
    assert partial_reply or disconnected.is_set()


def _assert_governed_request(root, endpoint, posts, proposal):
    source = {"scope": root.resolve().as_uri(), "key": "notes.txt",
              "revision": "sha256:" + sha256((root / "notes.txt").read_bytes()).hexdigest(),
              "role": "tool"}
    envelope = {"kind": "evidence", "source": source, "start": 0, "end": 12, "text": "Python 3.13."}
    expected = {"model": "fixture-model", "instructions": "Use Python 3.14.", "input": [
        {"role": "user", "content": [{"type": "input_text", "text": text}]}
        for text in (json.dumps(envelope, ensure_ascii=False, separators=(",", ":")), "Which version?")
    ]}
    assert posts == [(f"/{endpoint}/responses", {**expected, "stream": True})]
    assert proposal["request"] == {**expected, "stream": True}
    context = proposal["context"]
    assert context["request"] == expected
    assert context["binding"] == {"project_scope": "ci", "session_scope": "chat", "authority_revision": 2}
    assert context["origins"] == ["governing", "selected", "current_input"]
    rule, evidence, question = context["provenance"]
    assert rule["source"] == {"scope": "ci", "key": "python", "revision": "2", "role": "user"}
    assert (evidence["source"], evidence["start"], evidence["end"]) == (source, 0, 12)
    assert question["source"] == {"scope": "chat", "key": "current-input", "revision": "current", "role": "user"}


_GOVERNING_RULES = '''
from plaino.authority import propose
from plaino.context import Record, Source, select
from plaino.governing_state import GoverningStore

rules = GoverningStore("rules.sqlite")

def adopt_rule(revision, rule):
    authority = rules.load("ci")
    record = Record(Source("ci", "python", revision, "user"), rule)
    decision = Record(Source("ci", "decision", revision, "user"), "Adopt.")
    proposal = propose(authority, "python", select(record, start=0, end=len(rule)))
    rules.record_proposal(revision, proposal, original_record=record)
    rules.adopt("ci", revision, expected_revision=authority.revision, current_record=record,
                decision=select(decision, start=0, end=len(decision.text)))
'''


@contextmanager
def _governed_chat(installed_cli, root, endpoint, ending):
    _, target = installed_cli
    state = root / f"{endpoint}.sqlite"
    (root / "notes.txt").write_bytes(b"Python 3.13.\nNot selected.\n")
    setup = _installed_python(target, root, "-c", _GOVERNING_RULES + '''
adopt_rule("1", "Use Python 3.13.")
adopt_rule("2", "Use Python 3.14.")
''')
    assert setup.returncode == 0, setup.stderr
    cli = partial(_installed_python, target, root, "-m", "plaino.cli", "--state", state, "--durable-stream")
    with _reply_server(ending, partial_reply=endpoint == "partial") as (base, posts):
        send = partial(cli, "--base-url", f"{base}/{endpoint}", "--model", "fixture-model", "--timeout", "3",
                       "--api-key-env", "CHAT_KEY", "--governing-state", "rules.sqlite", "--project-scope", "ci",
                       "--evidence-root", root, "--evidence", "notes.txt:0:12")
        result = send("Which version?")
        before = saved_state_snapshot(state)
        status = cli("--state-status")
        assert (status.returncode, status.stderr) == (0, ""), status.stderr
        report = json.loads(status.stdout)
        assert report["session_id"] == "chat"
        turn, = report["turns"]
        yield result, state, turn, send
        assert saved_state_snapshot(state) == before
    with closing(sqlite3.connect(state)) as database:
        (turn_id, request), = database.execute("SELECT turn_id, request_json FROM turns WHERE session_id='chat'")
        assert turn["turn_id"] == turn_id
        _assert_governed_request(root, endpoint, posts, json.loads(request))


@pytest.mark.parametrize("endpoint,ending", [("lf", b"\n"), ("crlf", b"\r\n"), ("cr", b"\r")])
def test_installed_cli_publishes_open_cr_stream(installed_cli, tmp_path, endpoint, ending):
    with _governed_chat(installed_cli, tmp_path, endpoint, ending) as (result, state, turn, _):
        assert (result.returncode, result.stdout, result.stderr) == (0, "Python 3.14.\n", "")
        print(result.stdout, end="")
        assert turn["status"] == "published"
        assert [effect["status"] for effect in turn["effects"]] == ["observed", "observed"]
        with closing(sqlite3.connect(state)) as database:
            assert database.execute("SELECT count(*) FROM effects WHERE result_json IS NULL").fetchone() == (0,)
            assert database.execute("SELECT session_id FROM events WHERE kind='published'").fetchall() == [("chat",)]
            (response,), = database.execute("SELECT response_json FROM turns")
            (message,), = database.execute("SELECT content FROM messages WHERE session_id='chat'")
            publication = json.loads(response)
            assert json.loads(message) == publication
            assert publication["stream"]["response_id"] == "r-314"
            assert publication["stream"]["raw_evidence"] == [_CREATED, _COMPLETED]
            assert publication["messages"] == [{"role": "user", "content": "Which version?"},
                                               {"role": "assistant", "content": "Python 3.14."}]


def test_installed_cli_keeps_unterminated_cr_reply_fenced(installed_cli, tmp_path):
    with _governed_chat(installed_cli, tmp_path, "partial", b"\r") as (result, state, turn, send):
        assert (result.returncode, result.stdout) == (1, "")
        assert "stream failed" in result.stderr and "Python 3.14." not in result.stderr
        assert turn["status"] == "needs_reconciliation"
        with closing(sqlite3.connect(state)) as database:
            assert database.execute("SELECT count(*) FROM messages").fetchone() == (0,)
            assert database.execute("SELECT count(*) FROM events WHERE kind='published'").fetchone() == (0,)
            assert database.execute("SELECT response_json FROM turns").fetchall() == [(None,)]
            effects = database.execute("SELECT effect_id, tool_call_json, result_json FROM effects").fetchall()
        unknown = {key: json.loads(call)["type"] for key, call, value in effects if value is None}
        assert sorted(unknown.values()) == ["model_request", "stream_publication"]
        assert {item["effect_id"] for item in turn["effects"] if item["status"] == "unknown"} == set(unknown)
        evidence, = [json.loads(call) for _, call, value in effects if value is not None]
        assert evidence["type"] == "stream_evidence"
        assert evidence["arguments"]["observation"]["raw_evidence"] == [_CREATED]
        blocked = send("Next?")
        assert (blocked.returncode, blocked.stdout) == (1, "")
        assert "retained outcomes require inspection; no work sent." in blocked.stderr
        assert json.loads(blocked.stderr.splitlines()[-1])["turns"] == [turn]
        print(blocked.stderr, file=sys.stderr, end="")


_READER_CHAT = _READER_BRIDGE + _GOVERNING_RULES + '''
from contextlib import closing, ExitStack
from http.client import HTTPConnection
import json
import sys
from urllib.parse import urlsplit
from plaino.context_budget import OptionalEvidence
from plaino.conversation_context import (
    ConversationBinding, prepare_conversation_context, select_recent_exchanges,
)
from plaino.responses import ResponsesClient
from plaino.session import prepare_conversation_history
from plaino.store import TurnStore
from plaino.streaming_store import DurableStreamingTurnError, DurableStreamingTurnRunner

base, mode, limit, tail_size = sys.argv[1:]

class NamedClient:
    def stream(self, payload):
        connection = resources.enter_context(closing(HTTPConnection(urlsplit(base).netloc, timeout=5)))
        connection.request("POST", "/named/v1/responses", json.dumps(payload),
                           {"Content-Type": "application/json", "Accept": "text/event-stream"})
        self.response = resources.enter_context(connection.getresponse())
        assert self.response.status == 200
        self.releases = 0
        if mode in ("descriptor", "forwarded"):
            bridge = BoundClose(self.release)
            self.close = (lambda: bridge()) if mode == "forwarded" else bridge
        else:
            self.close = (partial if mode == "deferred" else SynchronousClose)(self.release)
        return iter_sse(self, close_chunks=True, event_type_from_name=True, max_stream_bytes=int(limit))

    def __iter__(self):
        return self

    def __next__(self):
        return next(self.response)

    async def release(self):
        self.releases += 1
        assert not self.response.isclosed()
        self.response.close()

seed = mode == "typed"
if not rules.load("ci").revision:
    adopt_rule("1", "Use Python 3.13.")
if not seed and mode != "retry":
    adopt_rule("2", "Use Python 3.14.")
authority = rules.load("ci")
question = Record(Source("chat", "current-input", "current", "user"), "Before?" if seed else "Now?")
note = Record(Source("ci", "notes.txt", "r1", "tool"), "Python 3.13. Not selected.")
new_session = not Path("chat.sqlite").exists()
with TurnStore("chat.sqlite") as store, ExitStack() as resources:
    if new_session:
        store.create_session("chat")
    history = prepare_conversation_history(store.messages("chat"))
    recent = select_recent_exchanges(history, session_scope="chat", max_exchanges=1,
                                     max_messages=2, max_bytes=256)
    prepared = prepare_conversation_context(
        ConversationBinding("ci", "chat", authority.revision), authority=authority,
        current_input=select(question, start=0, end=len(question.text)), recent=recent.recent,
        selected=() if seed else (OptionalEvidence(select(note, start=0, end=12)),),
        model="fixture-model", max_items=5, max_bytes=256, max_request_bytes=4096,
    )
    client = ResponsesClient(base + "/typed/v1", timeout=5) if seed else NamedClient()
    runner = DurableStreamingTurnRunner(client, store)
    try:
        result = runner.run("chat", question.text, model="fixture-model",
                            prepared_context=prepared, authority=authority)
    except DurableStreamingTurnError as error:
        if mode == "retry":
            assert error.code == "needs_reconciliation"
            print(error.code)
        else:
            assert mode == "deferred" and error.code == "stream_unknown"
            assert error.stream_result.error == "stream_close_failure"
            assert client.releases == 0 and not client.response.isclosed()
            assert client.response.length == int(tail_size)
    else:
        assert mode in ("typed", "sync", "descriptor", "forwarded")
        if not seed:
            assert client.releases == 1 and client.response.closed and client.response.isclosed()
            assert client.response.length == int(tail_size)
        print(result.publication["messages"][1]["content"])
'''


def _check_reader_chat(installed_cli, root, provider, prior, mode):
    _, target = installed_cli
    assert not root.resolve().is_relative_to(Path(__file__).resolve().parents[1])
    base, posts, replies = provider
    state = root / "chat.sqlite"
    terminal = completed("Python 3.14.", response_id="r-new")
    events = [{"type": "response.created", "response": {"id": "r-new", "status": "in_progress"}},
              {"type": "response.completed", "response": terminal}]
    wire = b"".join(f'event: {event["type"]}\ndata: '.encode()
                    + json.dumps({"response": event["response"]}).encode() + b"\n\n" for event in events)
    tail = b"unread after the terminal\n"
    attempts = []

    def reply(handler, body, named=False):
        if named:
            with closing(sqlite3.connect(state)) as database:
                attempts.extend(database.execute(
                    "SELECT turn_id, effect_id, tool_call_json FROM effects WHERE result_json IS NULL"))
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)

    def host(action):
        result = _installed_python(target, root, "-c", _READER_CHAT, base.removesuffix("/v1"),
                                   action, str(len(wire)), str(len(tail)))
        assert (result.returncode, result.stderr) == (0, ""), result.stderr
        return result.stdout

    history = []
    if prior:
        old = {"type": "response.completed", "response": completed("Python 3.13.", response_id="r-old")}
        replies.append(partial(reply, body=b"data: " + json.dumps(old).encode() + b"\n\n"))
        assert host("typed") == "Python 3.13.\n"
        assert posts[0]["body"]["instructions"] == "Use Python 3.13."
        history = [("user", "Before?"), ("assistant", "Python 3.13.")]
    replies.append(partial(reply, body=wire + tail, named=True))
    answer = host(mode)
    published = mode in ("sync", "descriptor", "forwarded")
    assert answer == ("Python 3.14.\n" if published else "")
    print(answer, end="")
    before = saved_state_snapshot(state)
    status = _installed_python(target, root, "-m", "plaino.cli", "--state", "chat.sqlite",
                               "--durable-stream", "--state-status")
    assert (status.returncode, status.stderr) == (0, ""), status.stderr
    print(status.stdout, end="")
    report = json.loads(status.stdout)
    assert report["session_id"] == "chat" and len(report["turns"]) == 1 + prior
    turn = report["turns"][-1]
    assert saved_state_snapshot(state) == before
    if not published:
        assert host("retry") == "needs_reconciliation\n"
        assert saved_state_snapshot(state) == before
    assert [post["path"] for post in posts] == ["/typed/v1/responses"] * prior + ["/named/v1/responses"]
    assert len(attempts) == 2 and {row[0] for row in attempts} == {turn["turn_id"]}
    original = {json.loads(call)["type"]: identity for _, identity, call in attempts}
    assert set(original) == {"model_request", "stream_publication"}
    with closing(sqlite3.connect(state)) as database:
        turns = database.execute("SELECT turn_id, request_json, response_json FROM turns "
                                 "WHERE session_id='chat' ORDER BY rowid").fetchall()
        assert len(turns) == prior + 1 and turns[-1][0] == turn["turn_id"]
        (proposal,), = database.execute("SELECT payload_json FROM events WHERE kind='proposal' AND turn_id=?",
                                       (turn["turn_id"],))
        assert json.loads(proposal) == json.loads(turns[-1][1])
        _assert_reader_proposal(json.loads(proposal), posts[-1]["body"], history)
        receipts = [json.loads(row[0]) for row in database.execute(
            "SELECT content FROM messages WHERE session_id='chat' ORDER BY message_id")]
        assert receipts == [json.loads(value) for _, _, value in turns if value is not None]
        assert len(receipts) == prior + published
        if prior:
            assert receipts[0]["messages"] == [{"role": role, "content": text} for role, text in history]
        assert (turns[-1][2] is not None) == published
        _assert_reader_outcome(database, turn, original, receipts, events, published)


def _assert_reader_proposal(proposal, body, history):
    source = {"scope": "ci", "key": "notes.txt", "revision": "r1", "role": "tool"}
    envelope = {"kind": "evidence", "source": source, "start": 0, "end": 12, "text": "Python 3.13."}
    inputs = [("user", json.dumps(envelope, separators=(",", ":"))), *history, ("user", "Now?")]
    expected = {"model": "fixture-model", "instructions": "Use Python 3.14.", "input": [
        {"role": role, "content": [{"type": "input_text", "text": text}]} for role, text in inputs]}
    assert proposal["request"] == body == {**expected, "stream": True}
    context = proposal["context"]
    assert context["request"] == expected
    assert context["binding"] == {"project_scope": "ci", "session_scope": "chat", "authority_revision": 2}
    assert context["origins"] == ["governing", "selected", *(["recent"] * len(history)), "current_input"]
    rule, evidence, *recent, question = context["provenance"]
    assert rule["source"] == {"scope": "ci", "key": "python", "revision": "2", "role": "user"}
    assert (evidence["source"], evidence["start"], evidence["end"]) == (source, 0, 12)
    assert [item["source"] for item in recent] == [
        {"scope": "chat", "key": f"message-{index}", "revision": "published", "role": role}
        for index, (role, _) in enumerate(history)]
    assert question["source"] == {"scope": "chat", "key": "current-input", "revision": "current", "role": "user"}


def _assert_reader_outcome(database, turn, original, receipts, events, published):
    unknown = {row[0] for row in database.execute("SELECT effect_id FROM effects WHERE result_json IS NULL")}
    assert unknown == {item["effect_id"] for item in turn["effects"] if item["status"] == "unknown"}
    assert database.execute("SELECT count(*) FROM events WHERE turn_id=? AND kind='published'",
                            (turn["turn_id"],)).fetchone() == (int(published),)
    if published:
        assert turn["status"] == "published" and not unknown
        assert {item["effect_id"] for item in turn["effects"]} == set(original.values())
        assert receipts[-1]["messages"] == [{"role": "user", "content": "Now?"},
                                            {"role": "assistant", "content": "Python 3.14."}]
        observation = receipts[-1]["stream"]
        assert observation["status"] == "completed"
    else:
        assert turn["status"] == "needs_reconciliation" and unknown == set(original.values())
        (identity, call), = database.execute("SELECT effect_id, tool_call_json FROM effects "
                                            "WHERE turn_id=? AND result_json IS NOT NULL", (turn["turn_id"],))
        diagnostic = json.loads(call)
        assert diagnostic["type"] == "stream_evidence"
        assert diagnostic["arguments"]["model_effect_id"] == original["model_request"]
        assert [(item["effect_id"], item["response_id"]) for item in turn["effects"]
                if "response_id" in item] == [(identity, "r-new")]
        observation = diagnostic["arguments"]["observation"]
        assert observation["status"] == "failed" and observation["cleanup_error"] == "stream_close_failure"
    assert observation["terminal_status"] == "completed" and observation["response_id"] == "r-new"
    assert observation["raw_evidence"] == events


@pytest.mark.parametrize("prior", [False, True], ids=["fresh", "reopened"])
def test_installed_chat_publishes_after_synchronous_reader_close(installed_cli, tmp_path, provider, prior):
    _check_reader_chat(installed_cli, tmp_path, provider, prior, "sync")


@pytest.mark.parametrize("mode", ["descriptor", "forwarded"])
def test_installed_chat_uses_instance_bound_reader_close(installed_cli, tmp_path, provider, mode):
    _check_reader_chat(installed_cli, tmp_path, provider, True, mode)


@pytest.mark.parametrize("prior", [False, True], ids=["fresh", "reopened"])
def test_installed_chat_keeps_deferred_reader_close_unresolved(installed_cli, tmp_path, provider, prior):
    _check_reader_chat(installed_cli, tmp_path, provider, prior, "deferred")


@pytest.mark.parametrize("tail", [
    b'data: {"delta":"unfinished"}',
    b'data: {"delta":"unfinished"}\n',
    b'data: [DONE]',
    b': unfinished comment',
    b'id: 1\n',
])
def test_incomplete_tail_is_reported_after_delivering_complete_events(tail):
    events = iter_sse((b'data: {"delta":"complete"}\n\n' + tail,))

    assert next(events) == {"delta": "complete"}
    with pytest.raises(IncompleteSSEFrameError, match="unterminated"):
        next(events)


def test_truncated_utf8_at_eof_is_not_silently_discarded():
    events = iter_sse((b'data: {"delta":"complete"}\n\ndata: "\xf0\x9f',))

    assert next(events) == {"delta": "complete"}
    with pytest.raises(ValueError, match="UTF-8"):
        next(events)


@pytest.mark.parametrize("constant", [b"NaN", b"Infinity", b"-Infinity"])
def test_nonstandard_json_constants_are_rejected(constant):
    with pytest.raises(ValueError, match="valid JSON"):
        list(iter_sse((b'data: {"usage":' + constant + b'}\n\n',)))


@pytest.mark.parametrize("payload", [
    b'{"type":"response.failed","type":"response.completed"}',
    b'{"type":"response.completed","response":{"status":"failed"},"response":{"status":"completed"}}',
    b'{"type":"response.completed","response":{"status":"failed","status":"completed"}}',
    b'{"type":"response.completed","response":{"usage":{"output_tokens":1,"output_tokens":2}}}',
    b'{"opaque":[{"nested":{"private-member":"private-first","private-member":"private-last"}}]}',
    br'{"type":"response.failed","\u0074ype":"response.completed"}',
    br'{"response":{"status":"failed","sta\u0074us":"completed"}}',
    br'{"opaque":{"\u00e9":1,"\u00E9":2}}',
    b'{"opaque":{"":null,"":null}}',
])
@pytest.mark.parametrize("ending", [b"\n\n", b"\r\n\r\n", b"\r\r"])
def test_duplicate_members_fail_after_earlier_events_at_every_byte_split(payload, ending):
    wire = (
        b'data: {"type":"response.created"}' + ending
        + b'data: {"type":"response.output_text.delta","delta":"caf\xc3\xa9"}' + ending
        + b'data: ' + payload + ending
        + b'data: {"type":"response.completed","response":{"status":"completed"}}' + ending
        + b'data: [DONE]' + ending
    )

    def check(chunks):
        events = iter_sse(chunks)
        assert next(events) == {"type": "response.created"}
        assert next(events) == {"type": "response.output_text.delta", "delta": "caf\u00e9"}
        with pytest.raises(ValueError) as caught:
            next(events)
        assert str(caught.value) == "SSE data event is not valid JSON"
        assert repr(caught.value) == "ValueError('SSE data event is not valid JSON')"
        with pytest.raises(StopIteration):
            next(events)

    for split in range(len(wire) + 1):
        check((wire[:split], b"", wire[split:]))
    check(bytes([byte]) for byte in wire)


def test_member_names_can_recur_in_separate_objects_and_json_strings():
    wire = (
        br'data: {"items":[{"status":"first"},{"status":"second"}],'
        br'"arguments":"{\"x\":1,\"x\":2}"}' + b"\n\n"
    )

    assert list(iter_sse((wire,))) == [{
        "items": [{"status": "first"}, {"status": "second"}],
        "arguments": '{"x":1,"x":2}',
    }]


def _assert_payload_free_error(error, diagnostic):
    assert str(error) == diagnostic
    assert repr(error) == f"ValueError({diagnostic!r})"
    pending = [error]
    seen = set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        rendered = str(current) + repr(current) + "".join(traceback.format_exception(current))
        for marker in ("private-key", "private-value", "private-response", "fake-sse-credential"):
            assert marker not in rendered
        # Inspect suppressed contexts too, rather than only the displayed cause.
        pending.extend(child for child in (current.__cause__, current.__context__)
                       if child is not None)


def _overdeep_json(container):
    # Hand-authored JSON avoids exhausting the encoder while making fixtures.
    # The C decoder's depth allowance need not equal sys.getrecursionlimit().
    depth = 10_000
    opening, closing = (b"[", b"]") if container == "array" else (b'{"child":', b"}")
    return (
        b'{"type":"response.custom.telemetry","private-key":"private-value",'
        b'"credential":"fake-sse-credential","opaque":'
        + opening * depth + b'"private-response"' + closing * depth + b'}'
    )


@pytest.mark.parametrize("container", ["array", "object"])
@pytest.mark.parametrize("ending", [b"\n\n", b"\r\n\r\n", b"\r\r"])
def test_decoder_depth_failure_preserves_delivery_and_stops_input(container, ending, capsys, caplog):
    # Run at the unchanged interpreter settings, outside pytest's call stack.
    probe = r'''
import json
import sys
import traceback

sys.path.insert(0, sys.argv[1])
from plaino.streaming import MAX_FRAME_BYTES, iter_sse

recursion_limit = sys.getrecursionlimit()
assert recursion_limit == int(sys.argv[3])
payload = sys.stdin.buffer.read()
ending = bytes.fromhex(sys.argv[2])
frame = b"data: " + payload + ending
assert len(frame) < MAX_FRAME_BYTES
try:
    json.loads(payload)
except RecursionError:
    pass
else:
    raise AssertionError("fixture did not exhaust the JSON decoder")

earlier = b'data: {"type":"response.output_text.delta","delta":"caf\xc3\xa9"}' + ending
before_failure = earlier + frame
wire = (before_failure
        + b'data: {"type":"response.completed","response":{"status":"completed"}}' + ending
        + b'data: [DONE]' + ending)
failure_boundary = len(before_failure) - (ending == b"\r\n\r\n")

def check(parts, expected_reads):
    requested = []

    def chunks():
        for index, part in enumerate(parts):
            requested.append(index)
            yield part
        raise AssertionError("read beyond the depth-rejected event")

    events = iter_sse(chunks())
    assert next(events) == {"type": "response.output_text.delta", "delta": "caf\u00e9"}
    try:
        next(events)
    except ValueError as error:
        assert type(error) is ValueError
        assert str(error) == "SSE data event is not valid JSON"
        assert repr(error) == "ValueError('SSE data event is not valid JSON')"
        assert error.__cause__ is None and error.__suppress_context__
        rendered = "".join(traceback.format_exception(error))
        assert "RecursionError" not in rendered
        for marker in ("private-key", "private-value", "private-response", "fake-sse-credential"):
            assert marker not in rendered
    else:
        raise AssertionError("depth-rejected event was yielded")
    assert requested == expected_reads
    assert list(events) == []  # No duplicate partial text, faulty event or terminal.

# Sample the short earlier event and both sides of the failing delimiter, not
# every split of the large payload. Include splits within its nested containers.
splits = {0, len(wire), len(earlier) + 6, len(earlier) + len(frame) // 2}
splits.update((1, len(earlier) // 2, earlier.index(b"\xc3") + 1))
splits.update(range(len(earlier) - len(ending) - 1, len(earlier) + 3))
splits.update(range(len(before_failure) - len(ending) - 1, len(before_failure) + 3))
for split in sorted(splits):
    check((wire[:split], b"", wire[split:]),
          [0] if split >= failure_boundary else [0, 1, 2])
# Separate transport chunks for prior text, failing evidence, and terminal.
check((wire[:len(earlier)], b"", wire[len(earlier):failure_boundary],
       wire[failure_boundary:]), [0, 1, 2])
assert sys.getrecursionlimit() == recursion_limit
'''
    result = subprocess.run(
        [sys.executable, "-I", "-c", probe,
         str(Path(__file__).resolve().parents[1] / "src"), ending.hex(),
         str(sys.getrecursionlimit())],
        input=_overdeep_json(container), capture_output=True, timeout=15,
    )

    assert result.returncode == 0, result.stdout.decode() + result.stderr.decode()
    assert result.stdout == result.stderr == b""
    assert capsys.readouterr() == ("", "")
    assert caplog.text == ""


@pytest.mark.parametrize("payload", [
    br'{"private-key-high":"private-value-high-\ud800"}',
    br'{"private-key-low":"private-value-low-\udfff"}',
    br'{"private-key-high-\udbff":"private-value-high-key"}',
    br'{"private-key-low-\udc00":"private-value-low-key"}',
    br'{"private-key-array":[null,["private-value-array-\ud800"]]}',
    br'{"private-key-object":{"nested":[{"private-key-nested":"private-value-nested-\udfff"}]}}',
    br'{"private-key-object":[{"private-key-nested-\ud800":"private-value-nested-key"}]}',
    br'{"private-key-adjacent":"private-value-high-high-\ud800\udbff"}',
    br'{"private-key-adjacent":"private-value-low-low-\udc00\udfff"}',
    br'{"private-key-adjacent":"private-value-low-high-\udfff\ud800"}',
    br'{"private-key-adjacent":"private-value-pair-high-\ud83d\ude00\ud800"}',
    br'{"private-key-adjacent":"private-value-low-pair-\udfff\ud83d\ude00"}',
    br'{"private-key-separated":"private-value-separated-\ud800x\udc00"}',
])
@pytest.mark.parametrize("ending", [b"\n\n", b"\r\n\r\n", b"\r\r"])
def test_lone_surrogates_fail_without_leaking_or_reading_on_at_every_byte_split(payload, ending):
    before_failure = (
        b'data: {"type":"response.output_text.delta","delta":"caf\xc3\xa9"}' + ending
        + b'data: ' + payload + ending
    )
    wire = (before_failure
            + b'data: {"type":"response.completed","response":{"status":"completed"}}' + ending
            + b'data: [DONE]' + ending)
    failure_boundary = len(before_failure) - (ending == b"\r\n\r\n")

    def check(parts, expected_reads):
        requested = []

        def chunks():
            for index, part in enumerate(parts):
                requested.append(index)
                yield part
            pytest.fail("requested more input after the invalid Unicode event")

        events = iter_sse(chunks())
        assert next(events) == {"type": "response.output_text.delta", "delta": "caf\u00e9"}
        with pytest.raises(ValueError) as caught:
            next(events)
        _assert_payload_free_error(caught.value, "SSE data event contains a lone surrogate")
        assert requested == expected_reads
        assert list(events) == []  # Neither the faulty event nor a terminal event escaped.

    for split in range(len(wire) + 1):
        check((wire[:split], b"", wire[split:]),
              [0] if split >= failure_boundary else [0, 1, 2])
    check([bytes([byte]) for byte in wire], list(range(failure_boundary)))


@pytest.mark.parametrize("container", ["array", "object"])
@pytest.mark.parametrize("leaf, invalid", [
    (b'"ok"', False),
    (br'{"private-key":"private-value-\ud800"}', True),
    (br'{"private-key-\udfff":"private-value"}', True),
])
def test_deep_decoded_events_preserve_scalars_or_raise_the_surrogate_error(container, leaf, invalid):
    # Isolate the default recursion limit from pytest's own call stack. These
    # inputs fit json.loads but expose a second recursive validation walk.
    probe = r'''
import json
import sys

sys.path.insert(0, sys.argv[1])
from plaino.streaming import MAX_FRAME_BYTES, iter_sse

depth = sys.getrecursionlimit() - 5
opening, closing = (b"[", b"]") if sys.argv[2] == "array" else (b'{"child":', b"}")
leaf = sys.argv[3].encode("ascii")
invalid = sys.argv[4] == "True"
payload = b'{"type":"response.custom.telemetry","opaque":' + opening * depth + leaf + closing * depth + b'}'
# An independent decoder establishes that this nesting is valid JSON at the
# unchanged recursion limit; no recursive equality/serialization is needed.
decoded = json.loads(payload)
value = decoded["opaque"]
for _ in range(depth):
    value = value[0] if sys.argv[2] == "array" else value["child"]
assert value == (json.loads(leaf) if invalid else "ok")
frame = b"data: " + payload + b"\n\n"
assert len(frame) < MAX_FRAME_BYTES
requested = []

def chunks():
    requested.append("earlier")
    yield b'data: {"type":"response.output_text.delta","delta":"Earlier text"}\n\n'
    requested.append("nested")
    yield frame
    requested.append("terminal")
    yield b'data: {"type":"response.completed"}\n\n'

events = iter_sse(chunks())
assert next(events) == {"type": "response.output_text.delta", "delta": "Earlier text"}
assert requested == ["earlier"]
if invalid:
    try:
        next(events)
    except ValueError as error:
        assert str(error) == "SSE data event contains a lone surrogate"
        assert error.__cause__ is None and error.__context__ is None
    else:
        raise AssertionError("invalid nested event was yielded")
    assert requested == ["earlier", "nested"]
    assert list(events) == []
else:
    event = next(events)
    assert event["type"] == "response.custom.telemetry"
    value = event["opaque"]
    for _ in range(depth):
        value = value[0] if sys.argv[2] == "array" else value["child"]
    assert value == "ok"
    assert requested == ["earlier", "nested"]
    assert list(events) == [{"type": "response.completed"}]
'''
    result = subprocess.run(
        [sys.executable, "-I", "-c", probe,
         str(Path(__file__).resolve().parents[1] / "src"), container,
         leaf.decode("ascii"), str(invalid)],
        capture_output=True, text=True, timeout=15,
    )

    assert result.returncode == 0, result.stdout + result.stderr


def test_scalar_strings_and_escaped_supplementary_pairs_remain_unchanged():
    wire = (
        br'data: {"\ud83c\udf0d":"\ud83d\ude00",'
        br'"bounds":["\ud800\udc00","\udbff\udfff"],'
        b'"ordinary":"caf\xc3\xa9 \xe2\x98\x95","combining":"e\xcc\x81",'
        br'"controls":"\b\f\n\r\t\u0000\u001f","":"",'
        br'"literal":"\\ud800 and \\udfff",'
        br'"arguments":"{\"private-key-args\":\"private-value-args-\\ud800\"}"}'
        + b"\n\n"
    )
    expected = {
        "\U0001f30d": "\U0001f600",
        "bounds": ["\U00010000", "\U0010ffff"],
        "ordinary": "caf\u00e9 \u2615", "combining": "e\u0301",
        "controls": "\b\f\n\r\t\x00\x1f", "": "",
        "literal": r"\ud800 and \udfff",
        "arguments": r'{"private-key-args":"private-value-args-\ud800"}',
    }

    for split in range(len(wire) + 1):
        events = list(iter_sse((wire[:split], wire[split:])))
        assert events == [expected], split
        assert json.loads(json.dumps(events[0], ensure_ascii=False).encode("utf-8")) == expected
    assert list(iter_sse(bytes([byte]) for byte in wire)) == [expected]


@pytest.mark.parametrize("terminal, diagnostic", [
    (b'{"type":"response.completed","response":{"id":"private-response",'
     b'"status":"failed","status":"completed","output":[]}}',
     "SSE data event is not valid JSON"),
    (br'{"type":"response.completed","response":{"id":"private-response",'
     br'"status":"completed","output":[],"private-key-value":"private-value-\ud800"}}',
     "SSE data event contains a lone surrogate"),
    (br'{"type":"response.completed","response":{"id":"private-response",'
     br'"status":"completed","output":[],"private-key-\udfff":"private-value-key"}}',
     "SSE data event contains a lone surrogate"),
    pytest.param(_overdeep_json("array"), "SSE data event is not valid JSON", id="overdeep-array"),
    pytest.param(_overdeep_json("object"), "SSE data event is not valid JSON", id="overdeep-object"),
])
def test_client_rejects_invalid_terminal_evidence_and_releases_http(terminal, diagnostic, capsys, caplog):
    wire = (
        b'data: {"type":"response.output_text.delta","delta":"Partial text"}\n\n'
        b'data: ' + terminal + b'\n\n'
    )
    requests, errors = [], []
    peer_closed = threading.Event()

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
                self.wfile.write(wire)
                self.wfile.flush()
                # Leave the response open: EOF must come from client cleanup.
                self.connection.settimeout(3)
                assert self.rfile.read(1) == b""
                peer_closed.set()
            except ConnectionResetError:
                peer_closed.set()
            except BaseException as error:
                errors.append(error)
            finally:
                self.close_connection = True

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        events = ResponsesClient(
            f"http://127.0.0.1:{server.server_port}", api_key="fake-sse-credential", timeout=3,
        ).stream(
            {"model": "explicit-test-model", "input": "Compare labels."}
        )
        try:
            assert next(events) == {"type": "response.output_text.delta", "delta": "Partial text"}
            with pytest.raises(ValueError) as caught:
                next(events)
            _assert_payload_free_error(caught.value, diagnostic)
            assert peer_closed.wait(3), "The failed stream must release its HTTP socket"
            assert list(events) == []
            assert requests == [("/responses", {
                "model": "explicit-test-model", "input": "Compare labels.", "stream": True,
            })]
        finally:
            events.close()
            server.shutdown()
            thread.join(timeout=3)
            assert not thread.is_alive()
    assert not errors, errors
    assert capsys.readouterr() == ("", "")
    assert caplog.text == ""


@pytest.mark.parametrize("number", [
    b"1e309", b"-1e309", b"1.7976931348623159e308",
    b"-1.7976931348623159e308",
])
@pytest.mark.parametrize("ending", [b"\n\n", b"\r\n\r\n", b"\r\r"])
def test_nested_float_overflow_fails_after_delivering_earlier_events(number, ending):
    wire = (
        b'data: {"type":"response.created"}' + ending
        + b'data: {"type":"response.custom.telemetry",'
        b'"opaque":{"measurements":[{"value":' + number + b'}]}}' + ending
    )

    for split in range(len(wire) + 1):
        events = iter_sse((wire[:split], wire[split:]))
        assert next(events) == {"type": "response.created"}, split
        with pytest.raises(ValueError, match="valid JSON"):
            next(events)


def test_finite_float_boundaries_preserve_values_and_support_strict_json():
    wire = (
        b'data: {"type":"response.custom.telemetry","opaque":{"measurements":['
        b'1.7976931348623157e308,-1.7976931348623157e308,'
        b'2.2250738585072014e-308,5e-324,-0.0,1.25]}}\n\n'
    )
    expected = {"type": "response.custom.telemetry", "opaque": {"measurements": [
        sys.float_info.max, -sys.float_info.max,
        sys.float_info.min, 5e-324, -0.0, 1.25,
    ]}}

    for chunks in ((wire,), (bytes([byte]) for byte in wire)):
        events = list(iter_sse(chunks))
        assert events == [expected]
        serialized = json.dumps(events[0], allow_nan=False)
        assert json.loads(serialized) == expected
        assert '-0.0' in serialized


def test_ignored_frames_and_empty_streams_yield_nothing():
    assert list(iter_sse(())) == []
    assert list(iter_sse((b"", b"\n\r\n: heartbeat\n\nevent: ping\nid: 2\n\n"))) == []


def test_bound_cumulative_sse_input_bytes(file_chunks):
    event = {"type": "response.output_text.delta", "item_id": "msg-1",
             "output_index": 0, "content_index": 0, "delta": "Hi"}
    delta = b"data: " + json.dumps(event).encode() + b"\n\n"
    comment = b": waiting\r\n\r\n"
    prefix = delta + comment * 2
    wire = prefix + comment * 100

    class Client:
        def stream(self, payload):
            return iter_sse(source, close_chunks=True, max_stream_bytes=len(prefix))

    for chunks, expected_pulls in [
        ([wire], 1),
        ([delta, comment, comment, b":", wire[len(prefix) + 1:]], 4),
    ]:
        source = file_chunks(chunks)
        reader = source.reader
        observed = []

        def preview_output(output):
            observed.append((output.event.text, output.event.complete, reader.next_calls, reader.file.closed))

        turn = StreamingTurn(Client(), {"input": "Say hello"}, on_output=preview_output)
        assert source.iter_calls == reader.next_calls == 0
        with pytest.raises(streaming.SSEStreamTooLargeError, match="max_stream_bytes"):
            turn.run(raise_errors=True)
        result = turn.result
        assert result.status == "failed" and result.terminal_status is None
        assert result.raw_evidence == (event,)
        assert observed == [("Hi", False, 1, False)]
        output, = result.output_events
        preview = output.event.text
        completed = output.event.complete
        assert preview == "Hi" and completed is False
        assert reader.next_calls == expected_pulls
        assert reader.file.closed and reader.close_calls == 1
        assert source.close_calls == 0
    print(f"preview={preview} completed={str(completed).lower()} owned_closes={reader.close_calls}")


def test_stream_byte_limit_includes_done_delimiter_but_excludes_trailing_bytes(file_chunks):
    completed = {"type": "response.completed", "response": {
        "id": "resp-1", "status": "completed", "output": [],
    }}
    prefix = b"\xef\xbb\xbfevent: message\r\n\r\ndata: " + json.dumps(completed).encode() + b"\n\n"
    for ending in (b"\r\n", b"\r", b"\n"):
        wire = prefix + b"data: [DONE]" + ending * 2
        source = file_chunks([wire + b"\xff", b"caller tail"])
        assert list(iter_sse(source, max_stream_bytes=len(wire))) == [completed]
        assert next(source.reader) == b"caller tail"
        events = iter_sse([wire[:-1], wire[-1:]], max_stream_bytes=len(wire) - 1)
        assert next(events) == completed
        with pytest.raises(streaming.SSEStreamTooLargeError):
            next(events)


def test_stream_byte_limit_counts_pending_utf8_before_another_pull(file_chunks):
    prefix = b"id: 5\n\n: \xf0"
    chunks = [prefix, b"\x9f", b"\x8c\x8d\n\n"]
    assert list(iter_sse(chunks, max_stream_bytes=len(b"".join(chunks)))) == []
    source = file_chunks(chunks)
    with pytest.raises(streaming.SSEStreamTooLargeError):
        next(iter_sse(source, max_stream_bytes=len(prefix)))
    assert source.reader.next_calls == 2 and source.reader.close_calls == 0
    assert next(source.reader) == b"\x8c\x8d\n\n"


def test_stream_limit_only_decodes_and_checks_frames_within_allowance():
    prefix = b": ready\n\n: pending"
    wire = prefix + b"\xffmore"
    with pytest.raises(streaming.SSEStreamTooLargeError):
        next(iter_sse([wire], max_stream_bytes=len(prefix)))
    with pytest.raises(ValueError, match="not valid UTF-8"):
        next(iter_sse([wire], max_stream_bytes=len(prefix) + 1))
    with pytest.raises(SSEFrameTooLargeError):
        next(iter_sse([b":" + b"x" * MAX_FRAME_BYTES], max_stream_bytes=MAX_FRAME_BYTES + 1))


def test_cancellation_during_pull_precedes_stream_byte_limit(file_chunks):
    token = CancellationToken()
    source = file_chunks([b": waiting\n\n"], on_pull=lambda pull: token.request("stop"))
    with pytest.raises(CancellationRequested, match="stop"):
        next(iter_sse(source, max_stream_bytes=1, cancellation=token, close_chunks=True))
    assert source.reader.file.closed and source.reader.close_calls == 1


def test_invalid_stream_byte_limit_rejected_before_acquisition(file_chunks):
    source = file_chunks([b"data: {}\n\n"])
    for invalid in (True, False, 1.0, "1"):
        with pytest.raises(TypeError, match="max_stream_bytes"):
            iter_sse(source, max_stream_bytes=invalid)
    for invalid in (0, -1):
        with pytest.raises(ValueError, match="max_stream_bytes"):
            iter_sse(source, max_stream_bytes=invalid)
    assert source.iter_calls == source.reader.next_calls == source.reader.close_calls == 0


def test_frame_limit_counts_utf8_comments_and_crlf_delimiters_and_resets():
    prefix = b': comment\r\ndata: {"padding":"'
    suffix = b'"}\r\n\r\n'
    padding_bytes = MAX_FRAME_BYTES - len(prefix) - len(suffix)
    padding = (b"\xc3\xa9" * (padding_bytes // 2)) + b"p" * (padding_bytes % 2)
    frame = prefix + padding + suffix

    assert len(frame) == MAX_FRAME_BYTES
    assert list(iter_sse((frame + frame,))) == [
        {"padding": "\u00e9" * (padding_bytes // 2) + "p" * (padding_bytes % 2)},
    ] * 2
    with pytest.raises(SSEFrameTooLargeError, match="exceeds"):
        list(iter_sse((prefix + b"p" + padding + suffix,)))


def test_oversized_comment_is_rejected_before_requesting_more_input():
    def chunks():
        yield b":" + b"x" * MAX_FRAME_BYTES
        pytest.fail("the parser read beyond an oversized frame")

    with pytest.raises(SSEFrameTooLargeError, match="exceeds"):
        list(iter_sse(chunks()))


@pytest.mark.parametrize("prefix", [
    b"\xc2", b"\xe2", b"\xe2\x98", b"\xf0", b"\xf0\x9f", b"\xf0\x9f\x8c",
])
def test_oversized_pending_utf8_fails_before_transport_error_after_earlier_event(prefix):
    requested = []

    def chunks():
        yield b'data: {"delta":"complete"}\r\n\r\n' + b":" + b"x" * (MAX_FRAME_BYTES - 1)
        requested.append("prefix")
        yield prefix
        requested.append("transport error")
        raise OSError("transport disconnected")

    events = iter_sse(chunks())
    assert next(events) == {"delta": "complete"}
    assert requested == []
    with pytest.raises(SSEFrameTooLargeError, match="exceeds"):
        next(events)
    assert requested == ["prefix"]


@pytest.mark.parametrize("character", [b"\xc2\xa2", b"\xe2\x98\x95", b"\xf0\x9f\x8c\x8d"])
def test_pending_utf8_within_limit_completes_exact_size_comment_frame(character):
    frame_start = b":" + b"x" * (MAX_FRAME_BYTES - 1 - len(character) - 4)
    chunks = [frame_start]
    chunks.extend(bytes([byte]) for byte in character)
    chunks.extend([b"\r", b"\n", b"\r", b"\n", b'data: {"delta":"next"}\n\n'])

    assert len(frame_start) + len(character) + 4 == MAX_FRAME_BYTES
    assert list(iter_sse(chunks)) == [{"delta": "next"}]


def test_import_and_parsing_do_not_attempt_network_access():
    probe = """
import sys

def deny_network(event, args):
    if event.startswith("socket."):
        raise AssertionError("unexpected network access")

sys.addaudithook(deny_network)
sys.path.insert(0, sys.argv[1])
from plaino.streaming import iter_sse
assert list(iter_sse([b'data: {}\\n\\n'])) == [{}]

class UnstartedSource:
    def __iter__(self):
        raise AssertionError("unexpected reader acquisition")

    def close(self):
        raise AssertionError("unexpected reader cleanup")

for owned in (False, True):
    events = iter_sse(UnstartedSource(), close_chunks=owned)
    events.close()
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", probe, str(Path(__file__).resolve().parents[1] / "src")],
        capture_output=True, text=True, timeout=15,
    )

    assert result.returncode == 0, result.stdout + result.stderr
