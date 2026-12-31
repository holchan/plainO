"""Numbered replay against durable rows and a loopback protocol fixture, not a live provider."""

from contextlib import closing
from copy import deepcopy
import json
import os
import sqlite3
import subprocess
import sys

import pytest

from plaino.cancellation import CancellationRequested, CancellationToken
from plaino.event_output import EventOutputLimits
from plaino.response_tail import read_response_tail
from plaino.store import TurnStore
from plaino.streaming import SSEStreamTooLargeError
from plaino.streaming_store import DurableStreamingTurnError, DurableStreamingTurnRunner
from plaino.streaming_turn import NumberedStreamingTurnLimits
from test_cli import installed_cli, saved_state_snapshot
from test_responses import frame, provider, reply
from test_session import prepared_drafts


CREATED = {"type": "response.created", "sequence_number": 0,
           "response": {"id": "resp_14", "status": "in_progress"}}
PREVIEW = {"type": "response.output_text.delta", "sequence_number": 1,
           "item_id": "msg_14", "output_index": 0, "content_index": 0, "delta": "Python "}
DELTA = {**PREVIEW, "sequence_number": 2, "delta": "3.14", "annotation": "caf\u00e9"}
COMPLETED = {"type": "response.completed", "sequence_number": 3, "response": {
    "id": "resp_14", "status": "completed", "output": [
        {"type": "message", "id": "msg_14", "role": "assistant", "status": "completed",
         "content": [{"type": "output_text", "text": "Python 3.14"}]}]}}
WIRE = frame(DELTA) + frame(COMPLETED)
NUMBERED_PREFIX = ({**CREATED, "sequence_number": 7}, {**PREVIEW, "sequence_number": 8})
NUMBERED_DELTA = {**DELTA, "sequence_number": 9}
NUMBERED_TERMINAL = {**COMPLETED, "sequence_number": 10,
                     "response": {**COMPLETED["response"], "previous_response_id": None}}
NUMBERED_WIRE = frame(NUMBERED_DELTA) + frame(NUMBERED_TERMINAL)
PAGE = dict(limit=1, max_effects=3, max_bytes=100_000)


@pytest.fixture
def interrupted(tmp_path):
    return interrupt(tmp_path)


def interrupt(tmp_path, session="release", response_id="resp_14", prompt="Version?", **kwargs):
    created = {**CREATED, "response": {**CREATED["response"], "id": response_id}}

    class Disconnected:
        def stream(self, payload):
            yield created
            yield PREVIEW

    state = tmp_path / ("interrupted.sqlite" if session == "release" else session + ".sqlite")
    with TurnStore(state) as store:
        store.create_session(session)
        with pytest.raises(DurableStreamingTurnError, match="stream_unknown") as stopped:
            DurableStreamingTurnRunner(Disconnected(), store).run(session, prompt, **kwargs)
        assert stopped.value.stream_result.raw_evidence == (created, PREVIEW)
    with TurnStore(state, read_only=True) as store:
        row, = store.recovery_page(session, **PAGE)["rows"]
    return row, dict(session_id=session, turn_id=stopped.value.turn_id,
                     effect_id=stopped.value.effect_id, limits=EventOutputLimits(),
                     max_stream_bytes=len(WIRE))


class Reader:
    def __init__(self, chunks):
        self.chunks = chunks
        self.closes = 0

    def __iter__(self):
        return iter(self.chunks)

    def close(self):
        self.closes += 1


def test_atomic_tail_exact_split_bytes_and_combined_limits(interrupted):
    row, options = interrupted
    original = deepcopy(row)
    reader = Reader([bytes([byte]) for byte in WIRE])
    calls = []

    def open_tail(response_id, *, starting_after):
        calls.append((response_id, starting_after))
        return reader

    result = read_response_tail(row, open_tail=open_tail, **options)
    assert calls == [("resp_14", 1)] and reader.closes == 1 and row == original
    assert result.complete and result.evidence_effect_id == row["effects"][2]["effect_id"]
    row.clear()
    delta, = result.events
    assert delta.event.text == "3.14" and json.loads(delta.event.raw) == DELTA
    assert result.terminal.event.text is None and json.loads(result.terminal.event.raw) == COMPLETED
    for occurrence, number in ((delta, 2), (result.terminal, 3)):
        source = occurrence.event.reference
        assert (source.origin, source.turn) == (options["effect_id"], options["turn_id"])
        assert (source.source, source.sequence) == (f"events/{number}", number)
    for tighter, error in (({"max_stream_bytes": len(WIRE) - 1}, SSEStreamTooLargeError),
                           ({"limits": EventOutputLimits(max_events=3)}, ValueError)):
        reader = Reader([WIRE])
        with pytest.raises(error):
            read_response_tail(original, open_tail=open_tail, **{**options, **tighter})
        assert reader.closes == 1


def forbidden(*args, **kwargs):
    pytest.fail("invalid recovery evidence opened transport")


def numbered_interruption(tmp_path, *, parent=None):
    created, preview = deepcopy(NUMBERED_PREFIX)
    created["response"]["previous_response_id"] = parent

    class Disconnected:
        def stream(self, payload):
            yield created
            yield preview

    state = tmp_path / "numbered.sqlite"
    limits = NumberedStreamingTurnLimits(7, max_events=2, max_output_events=2, max_output_chars=7)
    with TurnStore(state) as store:
        store.create_session("release")
        with pytest.raises(DurableStreamingTurnError, match="stream_unknown") as stopped:
            DurableStreamingTurnRunner(Disconnected(), store, limits=limits).run("release", "Version?")
        assert stopped.value.stream_result.raw_evidence == (created, preview)
    with TurnStore(state, read_only=True) as store:
        row, = store.recovery_page("release", **PAGE)["rows"]
    return row, dict(session_id="release", turn_id=stopped.value.turn_id,
                     effect_id=stopped.value.effect_id, limits=EventOutputLimits(max_events=4),
                     max_stream_bytes=len(NUMBERED_WIRE))


def test_saved_origin_and_limits_must_match_before_open(interrupted):
    row, options = interrupted
    saved = row["request"]["limits"]
    for invalid in (7, False, -1, 0.0, None, "0"):
        saved["first_sequence"] = invalid
        with pytest.raises(ValueError):
            read_response_tail(row, open_tail=forbidden, **options)
    saved["first_sequence"] = 0
    saved.pop("max_events")
    with pytest.raises(ValueError):
        read_response_tail(row, open_tail=forbidden, **options)


def test_foreign_parent_in_retained_creation_prevents_open(tmp_path):
    row, options = numbered_interruption(tmp_path, parent="foreign")
    with pytest.raises(ValueError, match="^response tail parent mismatch$"):
        read_response_tail(row, open_tail=forbidden, **options)


def test_recorded_budgets_apply_only_to_retained_prefix(tmp_path):
    row, options = numbered_interruption(tmp_path)
    saved = row["request"]["limits"]
    for key, bound in (("max_events", 1), ("max_output_events", 1), ("max_output_chars", 6),
                       ("max_event_chars", 80), ("max_raw_evidence_chars", 160),
                       ("max_depth", 1), ("max_nodes", 2)):
        row["request"]["limits"] = {**saved, key: bound}
        with pytest.raises(ValueError, match="budget"):
            read_response_tail(row, open_tail=forbidden, **options)
    row["request"]["limits"] = saved
    reader = Reader([NUMBERED_WIRE])
    tail = read_response_tail(row, open_tail=lambda *args, **kwargs: reader, **options)
    assert tail.complete and tail.starting_after == 8 and reader.closes == 1


def test_foreign_parent_precedes_terminal_output_validation(interrupted):
    row, options = interrupted
    foreign = deepcopy(COMPLETED)
    foreign["response"]["previous_response_id"] = "unrequested-9"
    del foreign["response"]["output"]
    reader = Reader([frame(DELTA), frame(foreign)])
    with pytest.raises(ValueError, match="^response tail parent mismatch$"):
        read_response_tail(row, open_tail=lambda *args, **kwargs: reader, **options)
    assert reader.closes == 1


@pytest.mark.parametrize("foreign", [False, True])
@pytest.mark.parametrize("distinct", [False, True])
def test_admission_error_survives_failed_cleanup(interrupted, foreign, distinct):
    row, options = interrupted
    terminal = deepcopy(COMPLETED)
    if foreign:
        terminal["response"]["previous_response_id"] = "unrequested-9"
    options["max_stream_bytes"] = len(frame(DELTA) + frame(terminal))
    releases = []

    class Chunks:
        def __init__(self):
            self.events = iter([frame(DELTA), frame(terminal)])

        def __iter__(self):
            return self

        def __next__(self):
            return next(self.events)

        def close(self):
            releases.append("chunks")
            raise ConnectionResetError("iterator close failed")

    class FailingReader(Chunks):
        def __iter__(self):
            return Chunks() if distinct else self

        def close(self):
            releases.append("reader")
            raise OSError("reader close failed")

    result = None
    message = "^response tail parent mismatch$" if foreign else "^reader close failed$"
    with pytest.raises(ValueError if foreign else OSError, match=message) as stopped:
        result = read_response_tail(row, open_tail=lambda *args, **kwargs: FailingReader(), **options)
    assert result is None and releases == (["chunks", "reader"] if distinct else ["reader"])
    cleanup = stopped.value.__cause__ if foreign else stopped.value
    assert type(cleanup) is OSError and str(cleanup) == "reader close failed"
    if distinct:
        assert isinstance(cleanup.__context__, ConnectionResetError)


def test_numbered_tail_limits_gaps_and_parent_close_reader(tmp_path):
    row, options = numbered_interruption(tmp_path)
    foreign = deepcopy(NUMBERED_TERMINAL)
    foreign["response"]["previous_response_id"] = False
    for body, tighter, error, message in (
        (frame(NUMBERED_TERMINAL), {}, ValueError, "sequence gap: expected 9"),
        (frame(NUMBERED_DELTA) + frame(foreign), {"max_stream_bytes": 4096}, ValueError,
         "^response tail parent mismatch$"),
        (NUMBERED_WIRE, {"limits": EventOutputLimits(max_events=3)}, ValueError, "event budget"),
        (NUMBERED_WIRE, {"max_stream_bytes": len(NUMBERED_WIRE) - 1}, SSEStreamTooLargeError, None),
    ):
        reader = Reader([body])
        with pytest.raises(error, match=message):
            read_response_tail(row, open_tail=lambda *args, **kwargs: reader, **{**options, **tighter})
        assert reader.closes == 1


def test_nonzero_prefix_needs_saved_origin_and_matching_occurrences(tmp_path):
    row, options = numbered_interruption(tmp_path)
    observation = row["effects"][2]["tool_call"]["arguments"]["observation"]
    created, preview = observation["raw_evidence"]
    created["type"] = "response.in_progress"
    with pytest.raises(ValueError, match="identity mismatch"):
        read_response_tail(row, open_tail=forbidden, **options)
    created["type"] = "response.created"
    del preview["sequence_number"]
    for change in ({}, {"sequence_number": 7}, {"sequence_number": 9}, {"sequence_number": 8.0}):
        preview.update(change)
        with pytest.raises(ValueError, match="sequence gap: expected 8"):
            read_response_tail(row, open_tail=forbidden, **options)
    preview["sequence_number"] = 8
    del row["request"]["limits"]["first_sequence"]
    with pytest.raises(ValueError, match="expected 0"):
        read_response_tail(row, open_tail=forbidden, **options)
    row["request"]["limits"]["first_sequence"] = 7
    observation["output_events"][1]["event"]["reference"]["sequence"] = 1
    with pytest.raises(ValueError, match="conflicting retained"):
        read_response_tail(row, open_tail=forbidden, **options)


def test_swapped_diagnostic_is_rejected_before_open(interrupted, tmp_path):
    row, options = interrupted
    other, _ = interrupt(tmp_path, "bravo", "resp_bravo")
    row["effects"][2]["tool_call"]["arguments"]["observation"] = (
        other["effects"][2]["tool_call"]["arguments"]["observation"])
    with pytest.raises(ValueError, match="foreign or conflicting"):
        read_response_tail(row, open_tail=forbidden, **options)


def test_request_requires_initial_user_text_and_admits_prepared_context(interrupted, tmp_path):
    row, options = interrupted
    tool = {"type": "function_call_output", "call_id": "call", "output": "OK"}
    for invalid in (tool, None, {"role": "assistant", "content": "answer"}, {"role": "user", "content": True}):
        row["request"]["request"]["input"] = [invalid]
        row["effects"][0]["tool_call"]["arguments"]["input"] = [invalid]
        with pytest.raises(ValueError):
            read_response_tail(row, open_tail=forbidden, **options)
    row["effects"][0]["tool_call"]["arguments"]["input"] = [{"role": "user", "content": 1}]
    with pytest.raises(ValueError):
        read_response_tail(row, open_tail=forbidden, **options)
    prepared, authority = prepared_drafts()
    row, options = interrupt(tmp_path, "support", "resp_14", "Where do drafts go?",
                             model="example-model", prepared_context=prepared, authority=authority)
    assert read_response_tail(row, open_tail=lambda *args, **kwargs: Reader([WIRE]), **options).complete
    changed = deepcopy(row)
    for request in (changed["request"]["request"], changed["request"]["context"]["request"],
                    changed["effects"][0]["tool_call"]["arguments"]):
        request["input"][-1]["content"][0]["type"] = "output_text"
    with pytest.raises(ValueError):
        read_response_tail(changed, open_tail=forbidden, **options)


def test_reject_foreign_or_inconsistent_page_before_transport(interrupted):
    row, options = interrupted

    for field in ("session_id", "turn_id", "effect_id"):
        with pytest.raises(ValueError):
            read_response_tail(row, open_tail=forbidden, **{**options, field: "elsewhere"})
    with pytest.raises(ValueError, match="event budget"):
        read_response_tail(row, open_tail=forbidden, **{**options, "limits": EventOutputLimits(max_events=1)})
    for change in (
        lambda current: current.update(response={}),
        lambda current: current.update(status="reconciled"),
        lambda current: current["effects"].append(current["effects"][2]),
        lambda current: current["effects"][0]["tool_call"]["arguments"].update(model="foreign"),
        lambda current: current["effects"][0]["tool_call"]["arguments"].update(stream=1),
        lambda current: current["effects"][1]["tool_call"]["arguments"].update(model_effect_id="other"),
        lambda current: current["effects"][2].update(result=None),
        lambda current: current["effects"][0].update(call_id="other:model:1"),
        lambda current: current["request"].update(max_tool_rounds=1),
        lambda current: current["request"]["request"].update(tools=[]),
    ):
        changed = deepcopy(row)
        change(changed)
        with pytest.raises(ValueError):
            read_response_tail(changed, open_tail=forbidden, **options)
    observation = row["effects"][2]["tool_call"]["arguments"]["observation"]
    outputs = observation["output_events"]
    foreign = deepcopy(outputs)
    foreign[0]["event"]["reference"]["turn"] = "bravo"
    for invalid in (foreign, outputs[:-1], outputs * 2, [outputs[0], {**outputs[1], "input_index": True}]):
        observation["output_events"] = invalid
        with pytest.raises(ValueError):
            read_response_tail(row, open_tail=forbidden, **options)
    observation["output_events"] = outputs
    for prefix in ([], [{"type": "response.created", "response": CREATED["response"]}],
                   [{**CREATED, "response": {}}], [{**CREATED, "sequence_number": False}],
                   [CREATED, {**PREVIEW, "sequence_number": None}], [CREATED, DELTA],
                   [CREATED, PREVIEW, DELTA, COMPLETED], [{**PREVIEW, "sequence_number": 0}]):
        observation["raw_evidence"] = prefix
        with pytest.raises(ValueError):
            read_response_tail(row, open_tail=forbidden, **options)


def test_incomplete_eof_done_and_observed_failure(interrupted):
    row, options = interrupted
    failed = {"type": "response.failed", "sequence_number": 3,
              "response": {"id": "resp_14", "status": "failed", "output": []}}
    for ending in (b"", b"data: [DONE]\n\n", frame(failed)):
        reader = Reader([frame(DELTA), ending])
        result = read_response_tail(row, open_tail=lambda *args, **kwargs: reader, **options)
        assert not result.complete and reader.closes == 1
        assert [event.event.text for event in result.events] == ["3.14"]
        if ending == frame(failed):
            assert json.loads(result.terminal.event.raw) == failed
        else:
            assert result.terminal is None


@pytest.mark.parametrize("details", [{"reason": "max_output_tokens"}, {}, False, 0, "", []])
def test_completed_with_incomplete_details_rejects_contradictory_recovery(interrupted, details):
    row, options = interrupted
    options = {**options, "max_stream_bytes": 10_000}
    original = deepcopy(row)
    terminal = deepcopy(COMPLETED)
    terminal["response"]["incomplete_details"] = details
    reader = Reader([frame(DELTA), frame(terminal)])
    with pytest.raises(ValueError, match="^completed response declares incomplete details$"):
        read_response_tail(row, open_tail=lambda *args, **kwargs: reader, **options)
    assert reader.closes == 1 and row == original


@pytest.mark.parametrize("details", [None, "missing"])
def test_completed_null_or_missing_details_remains_complete(interrupted, details):
    row, options = interrupted
    options = {**options, "max_stream_bytes": 10_000}
    terminal = deepcopy(COMPLETED)
    if details == "missing":
        terminal["response"].pop("incomplete_details", None)
    else:
        terminal["response"]["incomplete_details"] = None
    reader = Reader([frame(DELTA), frame(terminal)])
    result = read_response_tail(row, open_tail=lambda *args, **kwargs: reader, **options)
    assert result.complete and reader.closes == 1
    delta, = result.events
    assert result.response_id == "resp_14" and delta.event.text == "3.14"
    for occurrence, number in ((delta, 2), (result.terminal, 3)):
        source = occurrence.event.reference
        assert occurrence.response_id == result.response_id
        assert (source.turn, source.origin) == (options["turn_id"], options["effect_id"])
        assert (source.sequence, source.source) == (number, f"events/{number}")
    assert json.loads(result.terminal.event.raw) == terminal


def test_incomplete_terminal_with_reason_is_inspectable(interrupted):
    row, options = interrupted
    options = {**options, "max_stream_bytes": 10_000}
    incomplete = {"type": "response.incomplete", "sequence_number": 3, "response": {
        "id": "resp_14", "status": "incomplete",
        "incomplete_details": {"reason": "max_output_tokens"},
        "output": [{"type": "message", "id": "msg_14", "role": "assistant",
                    "status": "incomplete",
                    "content": [{"type": "output_text", "text": "Python 3.1"}]}]}}
    reader = Reader([frame(DELTA), frame(incomplete)])
    result = read_response_tail(row, open_tail=lambda *args, **kwargs: reader, **options)
    assert not result.complete and reader.closes == 1
    assert [event.event.text for event in result.events] == ["3.14"]
    assert result.terminal.event_type == "response.incomplete"
    assert json.loads(result.terminal.event.raw) == incomplete
    assert json.loads(result.terminal.event.raw)["response"]["incomplete_details"] == \
        {"reason": "max_output_tokens"}


def test_repeated_bad_identity_status_and_unsupported_output(interrupted):
    row, options = interrupted
    options["max_stream_bytes"] = 10_000
    for suffix in ([PREVIEW], [DELTA, DELTA], [{**DELTA, "sequence_number": 2.0}],
                   [{**DELTA, "response_id": "other"}], [{**DELTA, "item_id": "other"}],
                   [DELTA, COMPLETED, COMPLETED]):
        reader = Reader(map(frame, suffix))
        with pytest.raises(ValueError):
            read_response_tail(row, open_tail=lambda *args, **kwargs: reader, **options)
        assert reader.closes == 1
    for change in ({"id": "foreign"}, {"id": None}, {"status": "in_progress"},
                   {"output": [*COMPLETED["response"]["output"], {"type": "custom_tool_call", "id": "call"}]}):
        terminal = deepcopy(COMPLETED)
        terminal["response"].update(change)
        reader = Reader([frame(DELTA), frame(terminal)])
        with pytest.raises(ValueError):
            read_response_tail(row, open_tail=lambda *args, **kwargs: reader, **options)
        assert reader.closes == 1


@pytest.mark.parametrize("body,error", [(WIRE, None), (b"data: [DONE]\n\n", None),
                                        (frame(COMPLETED), ValueError), (b"cancel", CancellationRequested)],
                         ids=["terminal", "done", "gap", "cancel"])
def test_closes_distinct_acquired_iterator(interrupted, tmp_path, body, error):
    row, options = interrupted
    token = CancellationToken()
    path = tmp_path / "tail.sse"
    path.write_bytes(body)

    class FileReader(Reader):
        def __iter__(self):
            if body == b"cancel":
                token.request()
            return self.chunks

    with path.open("rb") as retained:
        reader = FileReader(retained)
        options.update(open_tail=lambda *args, **kwargs: reader, cancellation=token)
        if error:
            with pytest.raises(error):
                read_response_tail(row, **options)
        else:
            assert read_response_tail(row, **options).complete == (body == WIRE)
        assert reader.closes == 1 and retained.closed


def test_cancellation_and_late_transport_failure_close_without_completion(interrupted):
    row, options = interrupted
    token = CancellationToken()

    class Disconnected(Reader):
        def __iter__(self):
            return self

        def __next__(self):
            if self.chunks:
                return self.chunks.pop()
            raise OSError("lost connection")

    reader = Disconnected([WIRE])
    with pytest.raises(OSError, match="lost connection"):
        read_response_tail(row, open_tail=lambda *args, **kwargs: reader, **options)
    assert reader.closes == 1
    reader = Reader([WIRE])

    def cancelled_on_open(*args, **kwargs):
        token.request()
        return reader

    with pytest.raises(CancellationRequested):
        read_response_tail(row, open_tail=cancelled_on_open, cancellation=token, **options)
    assert reader.closes == 1
    with pytest.raises(CancellationRequested):
        read_response_tail(row, open_tail=lambda *args, **kwargs: pytest.fail("opened"),
                           cancellation=token, **options)


BOOTSTRAP = """
import sys
from pathlib import Path
target = Path(sys.argv.pop(1))
sys.path.insert(0, str(target))
import plaino.response_tail
assert Path(plaino.response_tail.__file__).resolve().is_relative_to(target.resolve())
from plaino.store import TurnStore
"""


NUMBERED_CHAT = BOOTSTRAP + """
from plaino.responses import ResponsesClient
from plaino.streaming_store import DurableStreamingTurnError, DurableStreamingTurnRunner
from plaino.streaming_turn import NumberedStreamingTurnLimits

def preview(output):
    if output.event_type == 'response.output_text.delta':
        print(output.event.text, end='', flush=True)

state, base = sys.argv[1:]
with TurnStore(state) as store:
    store.create_session('release')
    runner = DurableStreamingTurnRunner(ResponsesClient(base, timeout=5), store,
                                        limits=NumberedStreamingTurnLimits(first_sequence=7))
    try:
        runner.run('release', 'Version?', model='fixture-model', on_output=preview)
    except DurableStreamingTurnError as error:
        assert error.code == 'stream_unknown' and not error.evidence_write_failed
        print(error.code, file=sys.stderr)
        sys.exit(1)
"""


HOST = BOOTSTRAP + """
import http.client, io, json
from contextlib import closing
from urllib.parse import urlsplit
from plaino.event_output import EventOutputLimits
from plaino.response_tail import read_response_tail

state, base, expected_cursor = sys.argv[1:]
expected_cursor = int(expected_cursor)
with TurnStore(state, read_only=True) as store:
    row, = store.recovery_page('release', limit=1, max_effects=3, max_bytes=100_000)['rows']
model, publication, evidence = row['effects']
assert [item['status'] for item in row['effects']] == ['unknown', 'unknown', 'observed']

def open_tail(response_id, *, starting_after):
    assert (response_id, starting_after) == ('resp_14', expected_cursor)
    if not base:
        return io.BytesIO(sys.stdin.buffer.read())
    url = urlsplit(base)
    def chunks():
        with closing(http.client.HTTPConnection(url.hostname, url.port, timeout=5)) as connection:
            path = f'{url.path}/responses/{response_id}?stream=true&starting_after={starting_after}'
            connection.request('GET', path, headers={'Accept': 'text/event-stream'})
            with connection.getresponse() as reply:
                assert reply.status == 200 and reply.getheader('Content-Type') == 'text/event-stream'
                while chunk := reply.read(1):
                    yield chunk
    return chunks()

try:
    result = read_response_tail(row, session_id='release', turn_id=row['turn_id'],
                                effect_id=model['effect_id'], open_tail=open_tail,
                                limits=EventOutputLimits(max_events=4), max_stream_bytes=4096)
except ValueError as error:
    if str(error) not in ('response tail sequence gap: expected 2',
                          'response tail parent mismatch',
                          'completed response declares incomplete details'):
        raise
    print(error, file=sys.stderr)
    sys.exit(2)
assert result.complete and result.starting_after == expected_cursor
assert (result.session_id, result.turn_id, result.effect_id, result.response_id) == (
    'release', row['turn_id'], model['effect_id'], 'resp_14')
assert result.evidence_effect_id == evidence['effect_id']
delta, = result.events
assert delta.event_type == 'response.output_text.delta'
for index, event in enumerate((delta, result.terminal), 2):
    source = event.event.reference
    assert (source.turn, source.origin) == (row['turn_id'], model['effect_id'])
    assert (event.input_index, source.source) == (index, f'events/{index}')
    assert source.sequence == expected_cursor + index - 1
    assert event.response_id == result.response_id
print(json.dumps([result.response_id, delta.event.text, json.loads(delta.event.raw),
                  json.loads(result.terminal.event.raw)]))
"""


def installed_host(target, cwd, filename, endpoint, payload=b"", cursor=1):
    return subprocess.run([sys.executable, "-I", "-B", "-W", "error", "-c", HOST,
                           str(target), filename, endpoint, str(cursor)], cwd=cwd, input=payload,
                          capture_output=True, timeout=20)


def test_installed_atomic_read(interrupted, installed_cli, tmp_path):
    _, target = installed_cli
    observed = installed_host(target, tmp_path, "interrupted.sqlite", "", payload=WIRE)
    assert observed.returncode == 0 and not observed.stderr, observed.stderr
    assert json.loads(observed.stdout) == ["resp_14", "3.14", DELTA, COMPLETED]


def run_cli(target, cwd, filename, *arguments):
    return subprocess.run([
        sys.executable, "-B", "-s", "-P", "-W", "error", "-m", "plaino.cli",
        "--durable-stream", "--state", filename, "--session-id", "release", *arguments,
    ], cwd=cwd, capture_output=True, timeout=20,
        env={**os.environ, "PYTHONPATH": str(target), "OPENAI_API_KEY": "fixture-only"})


def recovery_status(target, cwd, filename, original_page):
    status = run_cli(target, cwd, filename, "--state-status")
    assert status.returncode == 0 and not status.stderr, status
    summary = json.loads(status.stdout)
    turn, = summary["turns"]
    original, = original_page["rows"]
    assert turn["turn_id"] == original["turn_id"] and turn["status"] == "needs_reconciliation"
    assert [effect["effect_id"] for effect in turn["effects"] if effect["status"] == "unknown"] == [
        effect["effect_id"] for effect in original["effects"][:2]]
    return summary


def exercise_disconnect(tmp_path, target, route, filename, suffix):
    def respond(handler):
        body = frame(CREATED) + frame(PREVIEW) if handler.command == "POST" else suffix
        reply(handler, body, media_type="text/event-stream")

    with provider(respond) as (base, requests):
        endpoint = f"{base}/{route}/v1"

        def chat(prompt):
            return run_cli(target, tmp_path, filename, "--model", "fixture-model",
                           "--base-url", endpoint, "--timeout", "5", prompt)

        first = chat("Version?")
        assert first.returncode == 1 and first.stdout.startswith(b"Python "), first
        assert b"displayed text is partial" in first.stderr
        assert first.stdout.splitlines() == [b"Python "]
        state = tmp_path / filename
        before = saved_state_snapshot(state)
        with TurnStore(state, read_only=True) as store:
            original_page = store.recovery_page("release", **PAGE)
        with closing(sqlite3.connect(state)) as database:
            assert database.execute("SELECT count(*) FROM messages").fetchone() == (0,)
            assert database.execute("SELECT response_json FROM turns").fetchall() == [(None,)]
            effects = database.execute("SELECT tool_call_json, result_json FROM effects ORDER BY rowid").fetchall()
        assert [json.loads(call)["type"] for call, _ in effects] == [
            "model_request", "stream_publication", "stream_evidence"]
        assert effects[0][1] is effects[1][1] is None
        assert json.loads(effects[2][1]) == {"type": "stream_evidence_recorded"}
        diagnostic = json.loads(effects[2][0])["arguments"]["observation"]
        assert diagnostic["raw_evidence"] == [CREATED, PREVIEW] and diagnostic["response_id"] == "resp_14"
        observed = installed_host(target, tmp_path, filename, endpoint)
        assert saved_state_snapshot(state) == before
        status = recovery_status(target, tmp_path, filename, original_page)
        blocked = chat("Do not resend")
        assert blocked.returncode == 1 and not blocked.stdout, blocked
        assert b"retained outcomes require inspection" in blocked.stderr
        assert json.loads(blocked.stderr.splitlines()[-1]) == status
        assert saved_state_snapshot(state) == before
        with TurnStore(state, read_only=True) as store:
            assert store.recovery_page("release", **PAGE) == original_page
    assert [(request["method"], request["path"]) for request in requests] == [
        ("POST", f"/{route}/v1/responses"),
        ("GET", f"/{route}/v1/responses/resp_14?stream=true&starting_after=1")]
    assert json.loads(requests[0]["body"]) == {"model": "fixture-model", "stream": True,
                                              "input": [{"role": "user", "content": "Version?"}]}
    assert requests[1]["body"] == b""
    return observed


def test_installed_read_tail_from_saved_nonzero_origin(tmp_path, installed_cli):
    _, target = installed_cli
    filename = "numbered-tail.sqlite"
    state = tmp_path / filename

    def respond(handler):
        body = b"".join(map(frame, NUMBERED_PREFIX)) if handler.command == "POST" else NUMBERED_WIRE
        reply(handler, body, media_type="text/event-stream")

    with provider(respond) as (base, requests):
        endpoint = base + "/v1"
        first = subprocess.run([sys.executable, "-I", "-B", "-W", "error", "-c", NUMBERED_CHAT,
                                str(target), filename, endpoint], cwd=tmp_path, capture_output=True, timeout=20)
        assert first.returncode == 1 and first.stdout == b"Python ", first
        assert first.stderr.splitlines() == [b"stream_unknown"], first
        before = saved_state_snapshot(state)
        with TurnStore(state, read_only=True) as store:
            original_page = store.recovery_page("release", **PAGE)
        row, = original_page["rows"]
        diagnostic = row["effects"][2]["tool_call"]["arguments"]["observation"]
        assert diagnostic["raw_evidence"] == list(NUMBERED_PREFIX) and diagnostic["response_id"] == "resp_14"
        cursor = diagnostic["raw_evidence"][-1]["sequence_number"]
        observed = installed_host(target, tmp_path, filename, endpoint, cursor=8)
        assert observed.returncode == 0 and not observed.stderr, observed.stderr
        assert saved_state_snapshot(state) == before
        status = recovery_status(target, tmp_path, filename, original_page)
        blocked = run_cli(target, tmp_path, filename, "--model", "fixture-model", "--base-url", endpoint,
                          "--timeout", "5", "Do not resend")
        assert blocked.returncode == 1 and not blocked.stdout, blocked
        assert b"retained outcomes require inspection" in blocked.stderr
        assert json.loads(blocked.stderr.splitlines()[-1]) == status
        assert saved_state_snapshot(state) == before
        with TurnStore(state, read_only=True) as store:
            assert store.recovery_page("release", **PAGE) == original_page
    assert [(request["method"], request["path"]) for request in requests] == [
        ("POST", "/v1/responses"), ("GET", "/v1/responses/resp_14?stream=true&starting_after=8")]
    assert json.loads(requests[0]["body"]) == {"model": "fixture-model", "stream": True,
                                              "input": [{"role": "user", "content": "Version?"}]}
    assert requests[1]["body"] == b""
    response_id, text, delta, terminal = json.loads(observed.stdout)
    assert (response_id, cursor, text, delta, terminal) == ("resp_14", 8, "3.14", NUMBERED_DELTA, NUMBERED_TERMINAL)
    answer = terminal["response"]["output"][0]["content"][0]["text"]
    with closing(sqlite3.connect(tmp_path / "numbered-tail.sqlite")) as database:
        assert database.execute("SELECT json_extract(request_json, '$.limits.first_sequence') "
                                "FROM turns WHERE session_id='release'").fetchall() == [(7,)]
        assert database.execute("SELECT count(*) FROM effects WHERE result_json IS NULL").fetchone() == (2,)
        assert database.execute("SELECT count(*) FROM events WHERE kind='published'").fetchone() == (0,)
        assert database.execute("SELECT count(*) FROM messages").fetchone() == (0,)
    print(f"{response_id}: {answer} (after {cursor}; events {delta['sequence_number']}-{terminal['sequence_number']}); "
          "needs_reconciliation")


def test_installed_reject_foreign_parent_in_numbered_tail(tmp_path, installed_cli):
    foreign = deepcopy(COMPLETED)
    foreign["response"]["previous_response_id"] = "unrequested-9"
    observed = exercise_disconnect(tmp_path, installed_cli[1], "foreign", "foreign-tail.sqlite",
                                   frame(DELTA) + frame(foreign))
    assert observed.returncode == 2 and not observed.stdout, observed
    assert observed.stderr.splitlines() == [b"response tail parent mismatch"]
    with closing(sqlite3.connect(tmp_path / "foreign-tail.sqlite")) as database:
        assert database.execute("SELECT count(*) FROM effects WHERE result_json IS NULL").fetchone() == (2,)
        assert database.execute("SELECT count(*) FROM events WHERE kind='published'").fetchone() == (0,)
        assert database.execute("SELECT count(*) FROM messages").fetchone() == (0,)
    print(observed.stderr.decode().strip(), file=sys.stderr)


def test_read_only_tail_after_cli_disconnect(tmp_path, installed_cli):
    observed = exercise_disconnect(tmp_path, installed_cli[1], "resume", "tail.sqlite", WIRE)
    assert observed.returncode == 0 and not observed.stderr, observed.stderr
    response_id, text, delta, terminal = json.loads(observed.stdout)
    assert (response_id, text, delta, terminal) == ("resp_14", "3.14", DELTA, COMPLETED)
    print(f"{response_id}: {text} (events {delta['sequence_number']}-{terminal['sequence_number']})")


def test_gap_cannot_complete_an_interrupted_answer(tmp_path, installed_cli):
    observed = exercise_disconnect(tmp_path, installed_cli[1], "gap", "gap.sqlite", frame(COMPLETED))
    assert observed.returncode == 2 and not observed.stdout, observed
    assert b"sequence gap: expected 2" in observed.stderr
    print(observed.stderr.decode().strip())


def test_installed_rejects_contradictory_numbered_tail(tmp_path, installed_cli):
    cutoff = deepcopy(COMPLETED)
    cutoff["response"]["incomplete_details"] = {"reason": "max_output_tokens"}
    observed = exercise_disconnect(tmp_path, installed_cli[1], "cutoff", "cutoff.sqlite",
                                   frame(DELTA) + frame(cutoff))
    assert observed.returncode == 2 and not observed.stdout, observed
    assert observed.stderr.splitlines() == [b"completed response declares incomplete details"]
    print(observed.stderr.decode().strip(), file=sys.stderr)
    with closing(sqlite3.connect(tmp_path / "cutoff.sqlite")) as database:
        assert database.execute(
            "SELECT count(*) FROM effects WHERE result_json IS NULL").fetchone() == (2,)
        assert database.execute(
            "SELECT count(*) FROM events WHERE kind='published'").fetchone() == (0,)
        assert database.execute("SELECT count(*) FROM messages").fetchone() == (0,)
