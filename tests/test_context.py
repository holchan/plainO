from contextlib import closing
from dataclasses import FrozenInstanceError, asdict, replace
import hashlib
import inspect
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import traceback

import pytest

from plaino import Passage, Record, Source, assemble, select
from plaino import context
from plaino.authority import Authority, adopt, propose
from plaino.cancellation import CancellationRequested, CancellationToken
from plaino.context import select_line_window
from plaino.context_budget import OptionalEvidence
from plaino.context_request import prepare_context_request
from plaino.conversation_context import ConversationBinding, prepare_conversation_context
from plaino.evidence_store import EvidenceStore
from plaino.session import TurnRunner
from test_cli import KEY, adopt_cli_rule, installed_cli, provider, sse_reply, sse_wire, stream_events


def record(text, *, scope="chat", key="input", revision="1", role="user"):
    return Record(Source(scope, key, revision, role), text)


def whole(original):
    return select(original, start=0, end=len(original.text))


def test_byte_overflow_closes_retained_selected_generator_before_raising():
    project = "project"
    old = whole(record("old evidence", scope="archive", role="assistant"))
    released = []
    pulls = []

    def passages():
        try:
            pulls.append("old")
            yield old
            pytest.fail("pulled again after byte rejection")
        finally:
            released.append("released")

    reader = passages()
    published = []
    with pytest.raises(ValueError) as caught:
        published.append(assemble(project, selected=reader, max_items=1, max_bytes=1))
    assert type(caught.value) is ValueError
    assert str(caught.value) == "context exceeds max_bytes; select less text"
    assert published == []
    assert pulls == ["old"]
    assert released == ["released"], (released, reader.gi_frame)
    assert reader.gi_frame is None


class PassageGroup:
    """A wrapper whose acquired reader owns a real temporary file handle."""

    def __init__(self, path, values, events, *, cleanup=None):
        path.write_bytes(b"reader resource")
        self.path = path
        self.values = values
        self.events = events
        self.cleanup = cleanup
        self.reader = None

    def __iter__(self):
        assert self.reader is None, "group acquired twice"
        self.events.append((self.path.name, "acquire"))
        self.reader = PassageReader(self)
        return self.reader

    def close(self):
        pytest.fail("closed the wrapper instead of its acquired iterator")


class PassageReader:
    def __init__(self, group):
        self.group = group
        self.handle = group.path.open("rb")
        self.values = iter(group.values)
        self.close_count = 0

    def __iter__(self):
        pytest.fail("reacquired the exact reader returned by iter(group)")

    def __next__(self):
        self.group.events.append((self.group.path.name, "next"))
        value = next(self.values)
        if isinstance(value, BaseException):
            raise value
        return value

    def close(self):
        self.close_count += 1
        self.group.events.append((self.group.path.name, "close"))
        self.handle.close()
        if self.group.cleanup is not None:
            return self.group.cleanup()


def test_cancellation_argument_is_validated_before_input_acquisition():
    class Unopened:
        def __iter__(self):
            pytest.fail("cancellation admission acquired a group")

    groups = dict(instructions=Unopened(), selected=Unopened(), messages=Unopened())
    for invalid in (False, "cancel", object()):
        with pytest.raises(TypeError, match="^cancellation must be a CancellationToken or None$"):
            assemble("chat", **groups, max_items=0, max_bytes=0, cancellation=invalid)
    token = CancellationToken(turn_id="  assembly-\U0001f642  ")
    token.request("  host stopped e\u0301  ")
    before = token.snapshot()
    with pytest.raises(CancellationRequested) as caught:
        assemble("chat", **groups, max_items=0, max_bytes=0, cancellation=token)
    assert caught.value.reason == "  host stopped e\u0301  "
    assert str(caught.value) == "  host stopped e\u0301  "
    assert caught.value.turn_id == "  assembly-\U0001f642  "
    assert token.snapshot() == before
    # Original values and pure selection need no token, even after a request.
    original = record("[unmodified]", key="original\ud800")
    assert select(original, start=1, end=11) == Passage(original.source, 1, 11, "unmodified")


@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_cancelled_real_file_pull_releases_exact_reader_without_tail_or_later_group(
    tmp_path, cleanup_fails,
):
    token = CancellationToken(turn_id="file-assembly")
    original = record("first quote", scope="archive", role="assistant")
    passage = whole(original)
    earlier = assemble("chat", selected=[passage], max_items=1, max_bytes=11)
    before = [asdict(original), [asdict(item) for item in earlier]]
    cleanup_error = OSError("cleanup sentinel")
    active_at_close = []

    def cleanup():
        active_at_close.append(sys.exception())
        if cleanup_fails:
            raise cleanup_error

    events = []
    group = PassageGroup(tmp_path / "selected", (), events, cleanup=cleanup)
    group.path.write_bytes(b"first quote\nunread quote\n")

    def from_file():
        assert group.reader.handle.readline() == b"first quote\n"
        token.request("stop after first quote")
        yield passage
        pytest.fail("pulled file evidence again after cancellation")

    group.values = from_file()
    later = PassageGroup(tmp_path / "messages", [], events)
    published = []
    with pytest.raises(CancellationRequested) as caught:
        published.append(assemble("chat", selected=group, messages=later, max_items=2,
                                  max_bytes=100, cancellation=token))
    assert caught.value is active_at_close[0]
    assert caught.value.reason == "stop after first quote"
    assert caught.value.turn_id == "file-assembly"
    assert caught.value.__cause__ is (cleanup_error if cleanup_fails else None)
    assert group.reader.handle.closed and group.reader.close_count == 1
    assert events == [("selected", "acquire"), ("selected", "next"), ("selected", "close")]
    assert later.reader is None and published == []
    assert [asdict(original), [asdict(item) for item in earlier]] == before
    assert token.snapshot().to_mapping() == {
        "turn_id": "file-assembly", "requested": True, "reason": "stop after first quote",
        "stopped": False, "external_outcome_unknown": False, "closed": False,
    }


@pytest.mark.parametrize("boundary", ["acquisition", "exhaustion", "cleanup", "failing cleanup"])
def test_empty_group_cancellation_at_reader_boundaries_blocks_later_acquisition(tmp_path, boundary):
    token = CancellationToken()
    cleanup_error = OSError("cleanup sentinel")
    events = []

    class BoundaryGroup(PassageGroup):
        def __iter__(self):
            reader = super().__iter__()
            if boundary == "acquisition":
                token.request("stop at acquisition")
            return reader

    def empty_values():
        if boundary == "exhaustion":
            token.request("stop at exhaustion")
        return
        yield  # An empty iterator that requests cancellation in next().

    def cleanup():
        if boundary in ("cleanup", "failing cleanup"):
            token.request("stop at " + boundary)
        if boundary == "failing cleanup":
            raise cleanup_error

    first = BoundaryGroup(tmp_path / "instructions", empty_values(), events, cleanup=cleanup)
    later = PassageGroup(tmp_path / "selected", [], events)
    published = []
    with pytest.raises(CancellationRequested) as caught:
        published.append(assemble("chat", instructions=first, selected=later, max_items=0,
                                  max_bytes=0, cancellation=token))
    assert caught.value.reason == "stop at " + boundary
    assert caught.value.__cause__ is (cleanup_error if boundary == "failing cleanup" else None)
    expected = [("instructions", "acquire")]
    if boundary != "acquisition":
        expected.append(("instructions", "next"))
    assert events == expected + [("instructions", "close")]
    assert first.reader.handle.closed and first.reader.close_count == 1
    assert later.reader is None and published == []
    assert not token.snapshot().stopped and not token.snapshot().closed


@pytest.mark.parametrize("field", ["source label", "body"])
def test_large_unicode_validation_stops_between_chunks_without_processing_next_chunk(
    tmp_path, monkeypatch, field,
):
    token = CancellationToken(turn_id="chunk-assembly")
    slices, encodings = [], []

    class ObservedChunk(str):
        def encode(self, *args, **kwargs):
            encodings.append(str(self))
            return super().encode(*args, **kwargs)

    class ObservedText(str):
        def __getitem__(self, key):
            value = super().__getitem__(key)
            if isinstance(key, slice):
                slices.append((key.start, key.stop))
                return ObservedChunk(value)
            return value

    text = ObservedText("\U0001f642e\u0301" * 10_000)
    source = Source("archive", text if field == "source label" else "key", "1", "assistant")
    passage = Passage(source, 0, len(text) if field == "body" else 0,
                      text if field == "body" else "")
    before = asdict(passage)
    events = []
    group = PassageGroup(tmp_path / "selected", [passage, AssertionError("pulled tail")], events)
    later = PassageGroup(tmp_path / "messages", [], events)
    checkpoint = context._checkpoint
    observations = []

    def stop_between_chunks(cancellation):
        if slices and cancellation is token:
            observations.append((slices[:], encodings[:]))
            token.request("stop bounded " + field)
        checkpoint(cancellation)

    monkeypatch.setattr(context, "_checkpoint", stop_between_chunks)
    published = []
    with pytest.raises(CancellationRequested) as caught:
        published.append(assemble("chat", selected=group, messages=later, max_items=2,
                                  max_bytes=100_000, cancellation=token))
    assert caught.value.reason == "stop bounded " + field
    assert caught.value.turn_id == "chunk-assembly"
    assert slices == [(0, 4096)]
    assert encodings == ([str(text)[:4096]] if field == "body" else [])
    assert len(observations) == 1
    assert group.reader.handle.closed and group.reader.close_count == 1
    assert events == [("selected", "acquire"), ("selected", "next"), ("selected", "close")]
    assert later.reader is None and published == []
    assert asdict(passage) == before
    assert not token.snapshot().stopped and not token.snapshot().closed


def test_final_checkpoint_blocks_publication_after_all_readers_close(tmp_path, monkeypatch):
    token = CancellationToken()
    events = []
    groups = {name: PassageGroup(tmp_path / name, [], events)
              for name in ("instructions", "selected", "messages")}
    checkpoint = context._checkpoint
    after_cleanup = 0

    def stop_before_return(cancellation):
        nonlocal after_cleanup
        if all(group.reader is not None and group.reader.handle.closed for group in groups.values()):
            after_cleanup += 1
            if after_cleanup == 2:  # First is after cleanup; second precedes return.
                token.request("stop before returning tuple")
        checkpoint(cancellation)

    monkeypatch.setattr(context, "_checkpoint", stop_before_return)
    published = []
    with pytest.raises(CancellationRequested, match="^stop before returning tuple$"):
        published.append(assemble("chat", **groups, max_items=0, max_bytes=0, cancellation=token))
    assert after_cleanup == 2 and published == []
    assert all(group.reader.close_count == 1 for group in groups.values())


def test_active_optional_cancellation_preserves_exact_scoped_context_and_request():
    current = record("[Use Python 3.14]", key="rule", revision="2", role="author")
    archived = record("[Use Python 3.13]", scope="archive", key="rule", revision="1", role="assistant")
    question = record("[Why \U0001f642e\u0301?]", key="question")
    originals = [asdict(value) for value in (current, archived, question)]
    passages = [select(value, start=1, end=end)
                for value, end in ((current, 16), (archived, 16), (question, 9))]
    groups = dict(instructions=[passages[0]], selected=[passages[1]], messages=[passages[2]])
    token = CancellationToken(turn_id="active")
    before = token.snapshot()
    variants = []
    for optional in ({}, {"cancellation": None}, {"cancellation": token}):
        items = assemble("chat", **groups, max_items=3, max_bytes=42, **optional)
        variants.append(items)
        assert [(item.kind, item.passage.text) for item in items] == [
            ("instruction", "Use Python 3.14"), ("evidence", "Use Python 3.13"),
            ("message", "Why \U0001f642e\u0301?"),
        ]
        assert all(item.passage is passage for item, passage in zip(items, passages, strict=True))
        assert [(item.passage.start, item.passage.end, item.passage.source.role) for item in items] == [
            (1, 16, "author"), (1, 16, "assistant"), (1, 9, "user"),
        ]
        for limits, diagnostic in ((dict(max_items=2, max_bytes=42), "max_items"),
                                   (dict(max_items=3, max_bytes=41), "max_bytes")):
            with pytest.raises(ValueError, match=diagnostic):
                assemble("chat", **groups, **limits, **optional)
        prepared = prepare_context_request("chat", items, model="example-model",
                                           max_items=3, max_bytes=10_000)
        assert prepared.payload["instructions"] == "Use Python 3.14"
        evidence, message = prepared.payload["input"]
        assert evidence["role"] == "user"
        assert json.loads(evidence["content"][0]["text"]) == {
            "kind": "evidence", "source": {"scope": "archive", "key": "rule",
                                          "revision": "1", "role": "assistant"},
            "start": 1, "end": 16, "text": "Use Python 3.13",
        }
        assert message == {"role": "user", "content": [{"type": "input_text", "text": "Why \U0001f642e\u0301?"}]}
        assert [(entry.kind, entry.source, entry.start, entry.end) for entry in prepared.provenance] == [
            (kind, passage.source, passage.start, passage.end)
            for kind, passage in zip(("instruction", "evidence", "message"), passages, strict=True)
        ]
    assert variants[0] == variants[1] == variants[2]
    assert [asdict(value) for value in (current, archived, question)] == originals
    assert token.snapshot() == before


def test_each_group_releases_before_next_acquisition_and_preserves_scoped_evidence(tmp_path):
    current = record("[Use Python 3.14]", key="rule", revision="2", role="author")
    old = record("[Use Python 3.13]", scope="archive", key="rule", revision="1", role="assistant")
    question = record("[Why \U0001f642e\u0301?]", key="question", role="user")
    instruction = select(current, start=1, end=16)
    evidence = select(old, start=1, end=16)
    empty = select(old, start=16, end=16)
    message = select(question, start=1, end=9)
    originals = [asdict(value) for value in (current, old, question)]
    events = []
    groups = {
        "instructions": PassageGroup(tmp_path / "instructions", [instruction], events),
        "selected": PassageGroup(tmp_path / "selected", [evidence, empty], events),
        "messages": PassageGroup(tmp_path / "messages", [message], events),
    }
    items = assemble("chat", **groups, max_items=4, max_bytes=42)
    assert [(item.kind, item.passage.text) for item in items] == [
        ("instruction", "Use Python 3.14"), ("evidence", "Use Python 3.13"),
        ("evidence", ""), ("message", "Why \U0001f642e\u0301?"),
    ]
    for item, passage, source, offsets in zip(
        items, (instruction, evidence, empty, message),
        (current.source, old.source, old.source, question.source),
        ((1, 16), (1, 16), (16, 16), (1, 9)), strict=True,
    ):
        assert item.passage is passage
        assert passage.source is source
        assert (passage.start, passage.end) == offsets
    assert events == [
        ("instructions", "acquire"), ("instructions", "next"),
        ("instructions", "next"), ("instructions", "close"),
        ("selected", "acquire"), ("selected", "next"), ("selected", "next"),
        ("selected", "next"), ("selected", "close"),
        ("messages", "acquire"), ("messages", "next"),
        ("messages", "next"), ("messages", "close"),
    ]
    assert all(group.reader.handle.closed and group.reader.close_count == 1
               for group in groups.values())
    assert [asdict(value) for value in (current, old, question)] == originals
    # Separate byte and item bounds, including the empty historical occurrence.
    for limits, category in [({"max_items": 4, "max_bytes": 41}, "max_bytes"),
                             ({"max_items": 3, "max_bytes": 42}, "max_items")]:
        with pytest.raises(ValueError, match=category):
            assemble("chat", instructions=[instruction], selected=[evidence, empty],
                     messages=[message], **limits)
    assert [item.passage.text for item in items] == [
        "Use Python 3.14", "Use Python 3.13", "", "Why \U0001f642e\u0301?",
    ]


@pytest.mark.parametrize("target,bad,limits,diagnostic", [
    ("instructions", whole(record("x", scope="foreign")),
     {"max_items": 1, "max_bytes": 10}, "instruction scope must match the context scope"),
    ("selected", whole(record("\u00e9", scope="archive")),
     {"max_items": 1, "max_bytes": 1}, "context exceeds max_bytes; select less text"),
    ("messages", whole(record("")),
     {"max_items": 0, "max_bytes": 0}, "context exceeds max_items; select fewer passages"),
])
def test_rejection_releases_reached_reader_without_tail_or_later_group(
    tmp_path, target, bad, limits, diagnostic,
):
    original_before = asdict(bad)
    prior = assemble("chat", selected=[bad], max_items=1, max_bytes=10)
    prior_before = [asdict(item) for item in prior]
    events = []
    groups = {}
    reached = False
    for name in ("instructions", "selected", "messages"):
        values = [bad, AssertionError("pulled rejected reader tail")] if name == target else []
        groups[name] = PassageGroup(tmp_path / name, values, events)
        if reached:
            groups[name].values = [AssertionError("acquired a later group")]
        reached |= name == target
    published = []
    with pytest.raises(ValueError) as caught:
        published.append(assemble("chat", **groups, **limits))
    assert str(caught.value) == diagnostic
    assert published == []
    for name, group in groups.items():
        if group.reader is not None:
            assert group.reader.close_count == 1
            assert group.reader.handle.closed
        if name == target:
            assert events[-2:] == [(name, "next"), (name, "close")]
            break
    later = list(groups).index(target) + 1
    assert all(group.reader is None for group in list(groups.values())[later:])
    assert asdict(bad) == original_before
    assert [asdict(item) for item in prior] == prior_before
    # A new explicit acquisition works immediately, while caught/readers stay live.
    fresh = PassageGroup(tmp_path / target, [bad], [])
    assert assemble("chat", selected=fresh, max_items=1, max_bytes=10) == prior
    assert fresh.reader.handle.closed and fresh.reader.close_count == 1


def test_invalid_top_level_arguments_do_not_acquire_any_reader():
    class Unopened:
        def __iter__(self):
            pytest.fail("invalid top-level argument acquired a reader")

    for scope, limits in [("", {"max_items": 1, "max_bytes": 1}),
                          (None, {"max_items": 1, "max_bytes": 1}),
                          ("chat", {"max_items": -1, "max_bytes": 1}),
                          ("chat", {"max_items": 1, "max_bytes": True})]:
        with pytest.raises(ValueError):
            assemble(scope, instructions=Unopened(), selected=Unopened(),
                     messages=Unopened(), **limits)


@pytest.mark.parametrize("primary", [RuntimeError("iteration failed"), KeyboardInterrupt()])
def test_iteration_failure_identity_survives_failing_cleanup(tmp_path, primary):
    cleanup_error = OSError("cleanup failed")

    def cleanup():
        raise cleanup_error

    events = []
    group = PassageGroup(tmp_path / "selected", [primary], events, cleanup=cleanup)
    published = []
    with pytest.raises(type(primary)) as caught:
        published.append(assemble("chat", selected=group, max_items=1, max_bytes=1))
    assert caught.value is primary
    assert caught.value.__cause__ is cleanup_error
    assert published == []
    assert group.reader.close_count == 1 and group.reader.handle.closed
    assert events == [("selected", "acquire"), ("selected", "next"), ("selected", "close")]


def test_admission_failure_identity_survives_failing_cleanup(tmp_path):
    cleanup_error = OSError("release failed")
    observed = []

    def cleanup():
        observed.append(sys.exception())
        raise cleanup_error

    group = PassageGroup(tmp_path / "selected", [whole(record("old evidence", scope="archive"))],
                         [], cleanup=cleanup)
    with pytest.raises(ValueError) as caught:
        assemble("chat", selected=group, max_items=1, max_bytes=1)
    assert str(caught.value) == "context exceeds max_bytes; select less text"
    assert observed == [caught.value]
    assert observed[0] is caught.value
    assert caught.value.__cause__ is cleanup_error
    assert group.reader.close_count == 1 and group.reader.handle.closed


def test_cleanup_only_failure_blocks_later_acquisition_and_publication(tmp_path):
    cleanup_error = OSError("cleanup failed")

    def cleanup():
        raise cleanup_error

    events = []
    first = PassageGroup(tmp_path / "instructions", [], events, cleanup=cleanup)
    later = PassageGroup(tmp_path / "messages", [], events)
    published = []
    with pytest.raises(OSError) as caught:
        published.append(assemble("chat", instructions=first, messages=later,
                                  max_items=0, max_bytes=0))
    assert caught.value is cleanup_error
    assert first.reader.handle.closed and first.reader.close_count == 1
    assert later.reader is None
    assert published == []


@pytest.mark.parametrize("kind", ["coroutine", "generator", "async-generator", "awaitable",
                                 "suspended-coroutine", "suspended-generator"])
def test_deferred_cleanup_is_rejected_without_driving_caller_owned_work(tmp_path, kind):
    driven = []

    class Awaitable:
        def __await__(self):
            driven.append("awaited")
            yield

        def close(self):
            driven.append("custom close")

    async def coroutine():
        try:
            driven.append("coroutine body")
            await Awaitable()
        finally:
            driven.append("coroutine finally")

    def generator():
        try:
            driven.append("generator body")
            yield
        finally:
            driven.append("generator finally")

    async def async_generator():
        driven.append("async generator body")
        yield

    if kind in ("coroutine", "suspended-coroutine"):
        returned = coroutine()
    elif kind in ("generator", "suspended-generator"):
        returned = generator()
    elif kind == "async-generator":
        returned = async_generator()
    else:
        returned = Awaitable()
    if kind == "suspended-coroutine":
        returned.send(None)
    elif kind == "suspended-generator":
        next(returned)
    before = driven[:]
    group = PassageGroup(tmp_path / "selected", [], [], cleanup=lambda: returned)
    try:
        published = []
        with pytest.raises(TypeError) as caught:
            published.append(assemble("chat", selected=group, max_items=0, max_bytes=0))
        assert str(caught.value) == "context iterator cleanup must be synchronous"
        assert group.reader.close_count == 1 and group.reader.handle.closed
        assert published == [] and driven == before
        if kind == "coroutine":
            assert inspect.getcoroutinestate(returned) == inspect.CORO_CLOSED
        elif kind == "generator":
            assert inspect.getgeneratorstate(returned) == inspect.GEN_CLOSED
        elif kind == "suspended-coroutine":
            assert inspect.getcoroutinestate(returned) == inspect.CORO_SUSPENDED
        elif kind == "suspended-generator":
            assert inspect.getgeneratorstate(returned) == inspect.GEN_SUSPENDED
        elif kind == "async-generator":
            assert returned.ag_frame is not None
    finally:
        # The caller retains deferred work and explicitly disposes its own objects.
        if inspect.iscoroutine(returned) or inspect.isgenerator(returned):
            returned.close()
        elif inspect.isasyncgen(returned):
            import asyncio
            asyncio.run(returned.aclose())


@pytest.mark.parametrize("max_bytes", [2_000_000, 8_000_000, 7_999_999])
def test_large_supplementary_body_accounting_uses_bounded_scratch_in_isolated_process(max_bytes):
    probe = r'''
import json
import sys
import tracemalloc

sys.path.insert(0, sys.argv[1])
from plaino import Record, Source, assemble, select

limit = int(sys.argv[2])
body = "\U0001f642" * 2_000_000
source = Source("archive", "large", "r1", "document")
original = Record(source, body)
passage = select(original, start=0, end=2_000_000)
inputs = (passage,)
returned = None
error = None
tracemalloc.start()
try:
    returned = assemble("chat", selected=inputs, max_items=1, max_bytes=limit)
except ValueError as exc:
    assert type(exc) is ValueError
    error = str(exc)
finally:
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

assert original.source is passage.source is source
assert original.text is passage.text is body
assert body == "\U0001f642" * 2_000_000
assert (passage.start, passage.end) == (0, 2_000_000)
assert source == Source("archive", "large", "r1", "document")
if limit == 8_000_000:
    assert error is None
    assert type(returned) is tuple and len(returned) == 1
    assert returned[0].kind == "evidence" and returned[0].passage is passage
else:
    assert error == "context exceeds max_bytes; select less text"
    assert returned is None
print(json.dumps({"peak": peak, "returned": returned is not None, "error": error}))
'''
    process = subprocess.run(
        [sys.executable, "-I", "-c", probe, str(Path(__file__).resolve().parents[1] / "src"),
         str(max_bytes)], capture_output=True, text=True, timeout=60,
    )
    assert process.returncode == 0, process.stdout + process.stderr
    report = json.loads(process.stdout)
    assert report["returned"] is (max_bytes == 8_000_000)
    assert report["error"] == (None if max_bytes == 8_000_000 else
                               "context exceeds max_bytes; select less text")
    assert report["peak"] < 512 * 1024, report


@pytest.mark.parametrize("group,kind", [
    ("instructions", "instruction"), ("selected", "evidence"), ("messages", "message"),
])
@pytest.mark.parametrize("text,repeats,total", [
    ("", 2, 0), ("ASCII", 1, 5), ("\u00e9", 1, 2), ("\u4e2d", 1, 3),
    ("\U0001f642", 1, 4), ("e\u0301", 1, 3), ("\x00\n\t\r\x1f\x7f", 1, 6),
    ("\u00e9\u4e2d\U0001f642e\u0301", 3, 36), ("\u00e9" * 8193, 1, 16386),
], ids=["empty-repeated", "ascii", "two-byte", "three-byte", "four-byte", "combining",
        "controls", "mixed-repeated", "multiple-chunks"])
def test_literal_utf8_totals_preserve_each_required_occurrence(group, kind, text, repeats, total):
    original = record(text, scope="archive" if group == "selected" else "chat")
    passage = whole(original)
    groups = {group: [passage] * repeats}
    items = assemble("chat", **groups, max_items=repeats, max_bytes=total)
    assert type(items) is tuple
    assert [(item.kind, item.passage) for item in items] == [(kind, passage)] * repeats
    assert all(item.passage is passage for item in items)
    if total:
        published = []
        with pytest.raises(ValueError, match="^context exceeds max_bytes; select less text$"):
            published.append(assemble("chat", **groups, max_items=repeats, max_bytes=total - 1))
        assert published == []
    assert original.text == passage.text == text
    assert [(item.kind, item.passage.text) for item in items] == [(kind, text)] * repeats


@pytest.mark.parametrize("group", ["instructions", "selected", "messages"])
@pytest.mark.parametrize("tail,error_range,obvious_overflow", [
    ("\ud800z", (12287, 12288), False),
    ("\udfffz", (12287, 12288), False),
    ("\ud83d\ude42z", (12287, 12289), False),
    ("\ud800" * 9000 + "z", (12287, 21287), False),
    ("valid", None, False),
    ("\ud800z", None, True),
], ids=["high", "low", "adjacent-code-units", "surrogate-run", "byte-overflow", "character-precheck"])
def test_body_rejection_stops_consumption_and_preserves_originals_and_previous_context(
    group, tail, error_range, obvious_overflow,
):
    # This valid prefix already exceeds the byte allowance before the invalid tail.
    body = "\U0001f642" * 12287 + tail
    original = record("outside|" + body + "|outside")
    bad = select(original, start=8, end=8 + len(body))
    prefix_original = record("ok")
    prefix = whole(prefix_original)
    originals_before = [asdict(original), asdict(prefix_original)]
    previous = assemble("chat", messages=[prefix], max_items=1, max_bytes=2)
    previous_before = [asdict(item) for item in previous]
    visited = []

    def failing_group():
        visited.append("prefix")
        yield prefix
        visited.append("bad")
        yield bad
        pytest.fail("requested a later item after body rejection")

    class Unopened:
        def __iter__(self):
            pytest.fail("opened a later group after body rejection")

    groups = {}
    reached_target = False
    for name in ("instructions", "selected", "messages"):
        if name == group:
            groups[name] = failing_group()
            reached_target = True
        else:
            groups[name] = Unopened() if reached_target else [prefix]
    earlier_items = ("instructions", "selected", "messages").index(group) + 1
    limit = 2 * earlier_items + len(body) - int(obvious_overflow)
    published = []
    with pytest.raises(UnicodeEncodeError if error_range else ValueError) as caught:
        published.append(assemble("chat", **groups, max_items=10, max_bytes=limit))
    if error_range:
        error = caught.value
        assert error.object is bad.text
        assert (error.start, error.end) == error_range
        assert (error.encoding, error.reason) == ("utf-8", "surrogates not allowed")
    else:
        assert type(caught.value) is ValueError
        assert str(caught.value) == "context exceeds max_bytes; select less text"
    assert published == []
    assert visited == ["prefix", "bad"]
    assert [asdict(original), asdict(prefix_original)] == originals_before
    assert [asdict(item) for item in previous] == previous_before
    recovery = select(original, start=0, end=7)
    subsequent = assemble("chat", messages=[prefix, recovery], max_items=2, max_bytes=9)
    assert [(item.kind, item.passage.text) for item in subsequent] == [
        ("message", "ok"), ("message", "outside"),
    ]


def test_item_type_metadata_and_local_scope_rejections_precede_body_accounting():
    invalid_original = record("\ud800", scope="foreign", key="\ud800")
    invalid = whole(invalid_original)
    cases = [
        (invalid, 0, ValueError, "context exceeds max_items; select fewer passages"),
        (invalid_original, 1, TypeError, "context inputs must contain Passage values"),
        (invalid, 1, ValueError, "source key must contain only Unicode scalar values"),
        (whole(record("\ud800", scope="foreign")), 1, ValueError,
         "instruction scope must match the context scope"),
    ]
    for value, max_items, error, message in cases:
        with pytest.raises(error) as caught:
            assemble("chat", instructions=[value], max_items=max_items, max_bytes=0)
        assert type(caught.value) is error
        assert str(caught.value) == message


def test_current_correction_does_not_promote_rejected_brainstorm_or_rewrite_evidence():
    brainstorm = record("Maybe publish every draft.", key="brainstorm", role="assistant")
    former_rule = record("Publish drafts.", key="policy", revision="1")
    correction = record("Keep drafts private.", key="policy", revision="2")
    question = record("Where do drafts go?", key="question")
    originals = (brainstorm, former_rule, correction, question)
    previous = assemble("chat", instructions=[whole(former_rule)], max_items=1, max_bytes=64)

    current = assemble(
        "chat", instructions=[whole(correction)], messages=[whole(question)],
        max_items=2, max_bytes=64,
    )

    assert [(item.kind, item.passage.text) for item in current] == [
        ("instruction", "Keep drafts private."), ("message", "Where do drafts go?")
    ]
    assert current[0].passage.source == Source("chat", "policy", "2", "user")
    assert previous[0].passage.text == "Publish drafts."
    assert [original.text for original in originals] == [
        "Maybe publish every draft.", "Publish drafts.",
        "Keep drafts private.", "Where do drafts go?",
    ]


def test_explicit_old_passage_retains_revision_offsets_scope_and_origin_role():
    old = record("private preface|Chosen old passage.|private tail", scope="archive",
                 key="notes.txt", revision="saved-3", role="assistant")
    newer = record("Changed later.", scope="archive", key="notes.txt", revision="saved-4")
    selected = select(old, start=16, end=35)
    context = assemble("chat", selected=[selected], max_items=1, max_bytes=19)

    assert asdict(context[0]) == {
        "kind": "evidence",
        "passage": {
            "source": {"scope": "archive", "key": "notes.txt", "revision": "saved-3", "role": "assistant"},
            "start": 16, "end": 35, "text": "Chosen old passage.",
        },
    }
    assert newer.text == "Changed later."


def test_overlapping_archive_quotes_in_turn(tmp_path):
    path = tmp_path / "archive.sqlite"
    pin = Source("past", "answer", "r7", "assistant")
    archive = EvidenceStore(path, allowed_scopes=("past",))
    assert archive.archive((Record(pin, "old Python 3.13 private"),)) == 1
    reopened = EvidenceStore(path, allowed_scopes=("past",))
    quotes = (reopened.select(pin, start=11, end=15), reopened.select(pin, start=4, end=12))
    assert [quote.text for quote in quotes] == ["3.13", "Python 3"]
    assert sum(len(quote.text.encode("utf-8")) for quote in quotes) == 12

    rule = record("Use Python 3.14", scope="project", key="runtime")
    initial = Authority("project")
    authority = adopt(initial, propose(initial, "runtime", whole(rule)),
                      decision=whole(record("Adopt.", scope="project", key="decision")),
                      current_record=rule)
    requests = []

    class Provider:
        def create(self, payload):
            requests.append(json.dumps(payload))
            return {"id": "reply", "status": "completed", "output": [
                {"type": "message", "role": "assistant",
                 "content": [{"type": "output_text", "text": "3.14"}]},
            ]}

    runner = TurnRunner(Provider())

    def submit(passages, *, max_inputs=2, max_input_bytes=12, max_result_bytes=11):
        combined = context.combine_overlapping_passages(
            passages, max_inputs=max_inputs, max_input_bytes=max_input_bytes,
            max_result_bytes=max_result_bytes,
        )
        assert combined == (Passage(pin, 4, 15, "Python 3.13"),)
        assert len(combined[0].text.encode("utf-8")) == 11
        prepared = prepare_conversation_context(
            ConversationBinding("project", "chat", authority.revision), authority=authority,
            current_input=whole(record("Which version?")), model="example-model",
            selected=(OptionalEvidence(combined[0]),),
            max_items=3, max_bytes=40, max_request_bytes=10_000,
        )
        assert prepared.origins == ("governing", "selected", "current_input")
        assert prepared.plan.text_bytes == 40
        provenance = prepared.request.provenance[1]
        assert (provenance.source, provenance.start, provenance.end) == (pin, 4, 15)
        return runner.run("chat", "Which version?", model="example-model",
                          prepared_context=prepared, authority=authority)

    with pytest.raises(ValueError, match="max_inputs"):
        submit(quotes, max_inputs=1)
    with pytest.raises(ValueError, match="max_input_bytes"):
        submit(quotes, max_input_bytes=11)
    with pytest.raises(ValueError, match="max_result_bytes"):
        submit(quotes, max_result_bytes=10)
    with pytest.raises(ValueError, match="overlapping passages"):
        submit((Passage(pin, 11, 15, "2.13"), quotes[1]))
    assert requests == []
    result = submit(quotes)
    assert result.messages == ({"role": "user", "content": "Which version?"},
                               {"role": "assistant", "content": "3.14"})
    captured, = requests
    assert "private" not in captured and captured.count("Python 3.13") == 1
    payload = json.loads(captured)
    envelope = ('{"kind":"evidence","source":{"scope":"past","key":"answer",'
                '"revision":"r7","role":"assistant"},"start":4,"end":15,"text":"Python 3.13"}')
    assert payload == {
        "model": "example-model", "instructions": "Use Python 3.14",
        "input": [
            {"role": "user", "content": [{"type": "input_text", "text": envelope}]},
            {"role": "user", "content": [{"type": "input_text", "text": "Which version?"}]},
        ],
    }
    evidence = json.loads(payload["input"][0]["content"][0]["text"])
    print(f"quote={evidence['text']} range={evidence['start']}..{evidence['end']} "
          f"rule={payload['instructions']}")


def test_combine_overlapping_passages_preserves_ranges_order_and_gaps():
    original = record("a\U0001f642bcdefghi", scope="archive", key="notes",
                      revision="r1", role="assistant")
    selections = (
        select(original, start=8, end=9),
        select(original, start=5, end=7),
        select(original, start=1, end=4),
        select(original, start=3, end=6),
        select(original, start=1, end=4),
        select(original, start=2, end=3),
    )
    combined = context.combine_overlapping_passages(
        selections, max_inputs=6, max_input_bytes=19, max_result_bytes=10,
    )
    assert combined == (select(original, start=8, end=9),
                        select(original, start=1, end=7))
    assert [passage.text for passage in combined] == ["h", "\U0001f642bcdef"]
    assert [(passage.start, passage.end, passage.source.role) for passage in combined] == [
        (8, 9, "assistant"), (1, 7, "assistant"),
    ]
    with pytest.raises(ValueError, match="max_input_bytes"):
        context.combine_overlapping_passages(
            selections, max_inputs=6, max_input_bytes=18, max_result_bytes=10,
        )
    with pytest.raises(ValueError, match="max_result_bytes"):
        context.combine_overlapping_passages(
            selections, max_inputs=6, max_input_bytes=19, max_result_bytes=9,
        )
    with pytest.raises(ValueError, match="max_inputs"):
        context.combine_overlapping_passages(
            selections, max_inputs=5, max_input_bytes=19, max_result_bytes=10,
        )

    other_revision = select(record(original.text, scope="archive", key="notes",
                                    revision="r2", role="assistant"), start=1, end=5)
    other_role = select(record(original.text, scope="archive", key="notes",
                                revision="r1", role="user"), start=1, end=5)
    empty = select(original, start=3, end=3)
    separated = context.combine_overlapping_passages(
        (selections[2], empty, other_revision, other_role),
        max_inputs=4, max_input_bytes=21, max_result_bytes=21,
    )
    assert separated == (selections[2], empty, other_revision, other_role)

    repeated = assemble("archive", selected=(selections[2], selections[2]),
                        max_items=2, max_bytes=12)
    assert [item.passage for item in repeated] == [selections[2], selections[2]]
    with pytest.raises(ValueError, match="max_bytes"):
        assemble("archive", selected=(selections[2], selections[2]),
                 max_items=2, max_bytes=11)


def test_combining_keeps_touching_ranges_empty_selections_and_first_contributor_order():
    source = Source("past", "answer", "r7", "assistant")
    inside = Passage(source, 5, 6, "b")
    empty = Passage(source, 5, 5, "")
    touching = Passage(source, 7, 9, "de")
    outer = Passage(source, 4, 7, "abc")
    other_key = Passage(Source("past", "other", "r7", "assistant"), 4, 7, "xyz")
    other_scope = Passage(Source("elsewhere", "answer", "r7", "assistant"), 4, 7, "xyz")
    combined = context.combine_overlapping_passages(
        (inside, empty, touching, other_key, outer, empty, other_scope),
        max_inputs=7, max_input_bytes=12, max_result_bytes=11,
    )
    assert combined == (outer, empty, touching, other_key, empty, other_scope)
    with pytest.raises(ValueError, match="overlapping passages"):
        context.combine_overlapping_passages(
            (Passage(source, 5, 6, "B"), outer),
            max_inputs=2, max_input_bytes=4, max_result_bytes=3,
        )


def test_combining_requires_a_bounded_tuple_of_passages():
    limits = dict(max_inputs=0, max_input_bytes=0, max_result_bytes=0)
    assert context.combine_overlapping_passages((), **limits) == ()
    with pytest.raises(TypeError, match="tuple"):
        context.combine_overlapping_passages([], **limits)
    for name in limits:
        with pytest.raises(ValueError, match=name):
            context.combine_overlapping_passages((), **{**limits, name: False})
    with pytest.raises(TypeError, match="Passage"):
        context.combine_overlapping_passages(
            (record(""),), max_inputs=1, max_input_bytes=0, max_result_bytes=0,
        )


@pytest.mark.parametrize("field", ["scope", "key", "revision", "role"])
def test_combining_uses_literal_source_labels_in_serialized_evidence(field):
    class HostLabel(str):
        def __eq__(self, other):
            return self.casefold() == other.casefold()

        def __hash__(self):
            return hash(self.casefold())

        def __str__(self):
            raise AssertionError("host display conversion must not be used")

    lower = dict(scope="notes", key="report", revision="r1", role="assistant")
    upper = {**lower, field: lower[field].upper()}
    first = Record(Source(**{name: HostLabel(value) for name, value in upper.items()}), "ABCxy")
    second = Record(Source(**{name: HostLabel(value) for name, value in lower.items()}), "zzCDE")
    combined = context.combine_overlapping_passages(
        (select(first, start=0, end=3), select(second, start=2, end=5)),
        max_inputs=2, max_input_bytes=6, max_result_bytes=6,
    )
    items = assemble("chat", selected=combined, max_items=2, max_bytes=6)
    request = prepare_context_request("chat", items, model="m", max_items=2, max_bytes=1000)
    assert [json.loads(message["content"][0]["text"]) for message in request.payload["input"]] == [
        {"kind": "evidence", "source": upper, "start": 0, "end": 3, "text": "ABC"},
        {"kind": "evidence", "source": lower, "start": 2, "end": 5, "text": "CDE"},
    ]
    exact = select(Record(Source(**upper), "ABCxy"), start=2, end=5)
    union, = context.combine_overlapping_passages(
        (combined[0], exact), max_inputs=2, max_input_bytes=6, max_result_bytes=5,
    )
    assert (union.start, union.end, union.text) == (0, 5, "ABCxy")


def test_combining_counts_and_consumes_actual_host_tuple_entries():
    class SelectionBatch(tuple):
        def __len__(self):
            return 0

        def __iter__(self):
            return iter(())

    empty = whole(record(""))
    batch = SelectionBatch((empty, empty))
    assert len(batch) == 0 and list(batch) == []
    for count in (0, 1):
        with pytest.raises(ValueError, match="max_inputs"):
            context.combine_overlapping_passages(
                batch, max_inputs=count, max_input_bytes=0, max_result_bytes=0,
            )
    assert context.combine_overlapping_passages(
        batch, max_inputs=2, max_input_bytes=0, max_result_bytes=0,
    ) == (empty, empty)


def test_reference_identity_is_not_read_or_expanded(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("Actual file contents must stay outside the context.", encoding="utf-8")
    reference = record(str(path), role="file-reference")
    context = assemble("chat", messages=[whole(reference)], max_items=1, max_bytes=4096)
    assert context[0].passage.text == str(path)
    assert context[0].passage.source.role == "file-reference"


def test_independent_batches_have_no_implicit_history_or_instructions():
    first = assemble(
        "batch-1", instructions=[whole(record("Use French.", scope="batch-1"))],
        messages=[whole(record("First question.", scope="batch-1"))], max_items=2, max_bytes=100,
    )
    second = assemble(
        "batch-2", messages=[whole(record("Second question.", scope="batch-2"))],
        max_items=1, max_bytes=16,
    )
    assert [(item.kind, item.passage.text) for item in second] == [("message", "Second question.")]
    assert [item.passage.text for item in first] == ["Use French.", "First question."]
    assert assemble("batch-1", max_items=0, max_bytes=0) == ()


@pytest.mark.parametrize("group", ["instructions", "messages"])
def test_foreign_scope_cannot_supply_governing_inputs_or_local_messages(group):
    foreign = whole(record("foreign", scope="other"))
    with pytest.raises(ValueError, match="scope must match"):
        assemble("chat", **{group: [foreign]}, max_items=1, max_bytes=100)


def test_order_and_arbitrary_origin_roles_survive_without_provider_mapping():
    context = assemble(
        "chat",
        instructions=[whole(record("Rule B", role="user")), whole(record("Rule A", role="author"))],
        selected=[whole(record("Quote", scope="other", role="document"))],
        messages=[whole(record("Earlier", role="assistant")), whole(record("Now", role="user"))],
        max_items=5, max_bytes=100,
    )
    assert [(item.kind, item.passage.source.role, item.passage.text) for item in context] == [
        ("instruction", "user", "Rule B"), ("instruction", "author", "Rule A"),
        ("evidence", "document", "Quote"), ("message", "assistant", "Earlier"),
        ("message", "user", "Now"),
    ]


def test_line_window_counts_complete_multibyte_lines_without_normalizing():
    original = record("old\nA\u00e9\r\n\U0001f642B\rC\u2028D\nnext", scope="past", role="assistant")
    anchor = Passage(original.source, 5, 9, "\u00e9\r\n\U0001f642")
    limits = dict(expected_sha256=hashlib.sha256(original.text.encode()).hexdigest(), before=0, after=1)
    quote = select_line_window(original, anchor, **limits, max_bytes=17)
    assert quote == Passage(original.source, 4, 15, "A\u00e9\r\n\U0001f642B\rC\u2028D\n")
    with pytest.raises(ValueError, match="max_bytes"):
        select_line_window(original, anchor, **limits, max_bytes=16)


def test_line_window_uses_exact_occurrence_and_half_open_terminators():
    original = record("hit\r\n\rhit\r\ntail")
    pin = hashlib.sha256(original.text.encode()).hexdigest()

    def window(start, end, before=0, after=0):
        return select_line_window(
            original, select(original, start=start, end=end), expected_sha256=pin,
            before=before, after=after, max_bytes=15,
        )

    second = Passage(original.source, 6, 11, "hit\r\n")
    assert window(6, 9) == window(6, 11) == window(9, 10) == window(10, 11) == second
    assert window(6, 9, before=1) == Passage(original.source, 5, 11, "\rhit\r\n")
    assert window(6, 9, before=10**30, after=10**30) == whole(original)
    assert window(0, 1, before=2) == Passage(original.source, 0, 5, "hit\r\n")
    assert window(14, 15, after=2) == Passage(original.source, 11, 15, "tail")
    terminated = record("one\n\n")
    assert select_line_window(
        terminated, select(terminated, start=4, end=5), before=0, after=1, max_bytes=1,
        expected_sha256=hashlib.sha256(b"one\n\n").hexdigest(),
    ) == Passage(terminated.source, 4, 5, "\n")


def test_line_window_verifies_source_range_and_entire_original_before_quoting():
    original = record("prefix\nhit\ncondition\n" + "x" * 5000)
    anchor = select(original, start=7, end=10)
    pin = hashlib.sha256(original.text.encode()).hexdigest()
    limits = dict(before=0, after=1, max_bytes=14)
    for field in ("scope", "key", "revision", "role"):
        wrong = replace(anchor, source=replace(original.source, **{field: "other"}))
        with pytest.raises(ValueError, match="anchor"):
            select_line_window(original, wrong, expected_sha256=pin, **limits)
    for wrong in (replace(anchor, text="HIT"), replace(anchor, start=6, end=9),
                  replace(anchor, start=6000, end=6003), select(original, start=7, end=7)):
        with pytest.raises(ValueError, match="anchor"):
            select_line_window(original, wrong, expected_sha256=pin, **limits)
    for changed in ("Prefix" + original.text[6:], original.text[:-1] + "y"):
        with pytest.raises(ValueError, match="expected_sha256"):
            select_line_window(replace(original, text=changed), anchor, expected_sha256=pin, **limits)
    for bad_pin in (None, pin.upper(), pin[:-1], "g" * 64, pin + "\n"):
        with pytest.raises(ValueError, match="expected_sha256"):
            select_line_window(original, anchor, expected_sha256=bad_pin, **limits)
    for field, value in (("before", -1), ("after", True), ("after", 1.0), ("max_bytes", float("inf"))):
        with pytest.raises(ValueError, match=field):
            select_line_window(original, anchor, expected_sha256=pin, **{**limits, field: value})


def test_line_window_rejects_a_large_interior_line_without_copying_it():
    probe = r'''
import hashlib
import sys
import tracemalloc

sys.path.insert(0, sys.argv[1])
from plaino.context import Record, Source, select, select_line_window

original = Record(Source("past", "large", "1", "user"), "left\n" + "\U0001f642" * 1_000_000 + "\nright")
pin = hashlib.sha256(original.text.encode()).hexdigest()
anchor = select(original, start=5, end=6)
tracemalloc.start()
try:
    select_line_window(original, anchor, expected_sha256=pin, before=0, after=0, max_bytes=4_000_000)
except ValueError as error:
    assert "max_bytes" in str(error)
else:
    raise AssertionError("accepted a line without room for its terminator")
print(tracemalloc.get_traced_memory()[1])
'''
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-W", "error", "-c", probe, str(Path(context.__file__).parents[1])],
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert int(result.stdout) < 256 * 1024


def test_installed_anchored_lines_in_governed_cli(tmp_path, installed_cli, provider):
    destination, target = installed_cli
    bootstrap = f"import sys; sys.path.insert(0, {str(target)!r})\n"

    def installed(script, *args, status=0):
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-W", "error", "-c", bootstrap + script, *args],
            cwd=destination, env={**os.environ, "CHAT_KEY": KEY}, timeout=30,
            capture_output=True, encoding="utf-8",
        )
        assert result.returncode == status, result.stdout + result.stderr
        assert result.stderr == ""
        return result.stdout

    archive = tmp_path / "past.sqlite"
    state = tmp_path / "quotes.sqlite"
    governing = tmp_path / "rules.sqlite"
    adopt_cli_rule(governing, "Use Python 3.14")
    original = "Draft only.\r\nUse Python 3.13\r\nUntil Friday.\r\nOther work."
    digest = hashlib.sha256(original.encode()).hexdigest()
    installed('''
from plaino.context import Record, Source
from plaino.evidence_store import EvidenceStore

record = Record(Source("past", "note", "1", "user"), sys.argv[2])
store = EvidenceStore(sys.argv[1], allowed_scopes=("past",))
assert store.archive((record,)) == 1
''', archive, original)
    submit = '''
from dataclasses import asdict
import json
import runpy
from plaino.context import select_line_window
from plaino.evidence_store import EvidenceStore
from plaino.retrieval import LiteralIndex, RetrievalLimits, RetrievalQuery, retrieve

archive, digest, budget = sys.argv[1:4]
store = EvidenceStore(archive, allowed_scopes=("past",))
original, = store.records("past", max_records=1, max_archive_bytes=4096)
limits = RetrievalLimits(1, 4096, 5, 5, 4)
query = RetrievalQuery("3.13", ("past",), "pinned", limits, (original.source,), ("user",))
index = LiteralIndex(unit="occurrence")
index.rebuild((original,), limits=limits)
hit, = retrieve((original,), query, index).hits
assert hit.sha256 == digest
assert (hit.passage.start, hit.passage.end, hit.passage.text) == (24, 28, "3.13")
try:
    quote = select_line_window(original, hit.passage, expected_sha256=digest,
                               before=0, after=1, max_bytes=int(budget))
except ValueError as error:
    print(error)
    sys.exit(2)
pin = {**asdict(quote.source), "start": quote.start, "end": quote.end}
sys.argv[1:4] = ["--evidence-archive", archive, "--evidence-scope", "past",
                 "--archive-evidence", json.dumps(pin)]
runpy.run_module("plaino.cli", run_name="__main__")
'''
    base_url, posts, replies = provider
    prompt = "What qualified the old target?"
    chat = ["--state", state, "--session-id", "today", "--durable-stream", "--governing-state", governing,
            "--project-scope", "catalogue", "--base-url", base_url, "--model", "fixture",
            "--api-key-env", "CHAT_KEY", "--max-evidence-bytes", "32", prompt]
    assert "max_bytes" in installed(submit, archive, digest, "31", *chat, status=2)
    assert posts == [] and not state.exists()
    replies.append(sse_reply(sse_wire(stream_events("Until Friday."))))
    answer = installed(submit, archive, digest, "32", *chat)
    assert answer == "Until Friday.\n"
    print(answer, end="")
    post, = posts
    assert post["path"] == "/v1/responses"
    request = post["body"]
    assert request["instructions"] == "Use Python 3.14" and request["stream"] is True
    evidence, question = request["input"]
    envelope = evidence["content"][0]["text"]
    source = {"scope": "past", "key": "note", "revision": "1", "role": "user"}
    assert evidence == {"role": "user", "content": [{"type": "input_text", "text": envelope}]}
    assert json.loads(envelope) == {
        "kind": "evidence", "source": source, "start": 13, "end": 45,
        "text": "Use Python 3.13\r\nUntil Friday.\r\n",
    }
    assert question == {"role": "user", "content": [{"type": "input_text", "text": prompt}]}
    with closing(sqlite3.connect(state.as_uri() + "?mode=ro", uri=True)) as database:
        row, = database.execute("SELECT session_id, request_json FROM turns").fetchall()
        assert row[0] == "today"
        saved = json.loads(row[1])
        assert saved["request"] == request
        assert saved["context"]["request"] == {key: value for key, value in request.items() if key != "stream"}
        assert saved["context"]["origins"] == ["governing", "selected", "current_input"]
        assert saved["context"]["provenance"][1] == {
            "item_index": 1, "kind": "evidence", "source": source, "start": 13, "end": 45,
            "request_path": ["input", 0, "content", 0, "text"], "request_start": 0, "request_end": len(envelope),
        }
        assert database.execute("SELECT count(*) FROM events WHERE kind = 'published'").fetchone() == (1,)


def test_unicode_offsets_and_exact_utf8_budget_preserve_codepoints():
    original = record("Aé🙂e\u0301Z")
    passage = select(original, start=1, end=5)
    assert passage.text == "é🙂e\u0301"
    context = assemble("chat", selected=[passage], max_items=1, max_bytes=9)
    assert context[0].passage.text == "é🙂e\u0301"
    with pytest.raises(ValueError, match="max_bytes"):
        assemble("chat", selected=[passage], max_items=1, max_bytes=8)


@pytest.mark.parametrize("start,end", [(-1, 2), (2, 1), (0, 4), (4, 4), (True, 2), (0, 1.5)])
def test_invalid_ranges_are_rejected_instead_of_clamped(start, end):
    with pytest.raises(ValueError):
        select(record("abc"), start=start, end=end)


def test_empty_selection_is_explicit_and_still_counts_as_one_item():
    passage = select(record("abc"), start=3, end=3)
    assert passage.text == ""
    assert assemble("chat", selected=[passage], max_items=1, max_bytes=0)[0].passage.text == ""
    with pytest.raises(ValueError, match="max_items"):
        assemble("chat", selected=[passage], max_items=0, max_bytes=0)


def test_budget_is_total_across_all_groups_and_never_truncates_required_inputs():
    rule = whole(record("abc"))
    evidence = whole(record("de"))
    question = whole(record("f"))
    inputs = {"instructions": [rule], "selected": [evidence], "messages": [question]}
    assert [item.passage.text for item in assemble("chat", **inputs, max_items=3, max_bytes=6)] == ["abc", "de", "f"]
    with pytest.raises(ValueError, match="max_bytes"):
        assemble("chat", **inputs, max_items=3, max_bytes=5)
    with pytest.raises(ValueError, match="max_items"):
        assemble("chat", **inputs, max_items=2, max_bytes=6)
    assert (rule.text, evidence.text, question.text) == ("abc", "de", "f")


def test_item_bound_stops_an_unbounded_input_after_one_excess_item():
    visited = []

    def passages():
        while True:
            visited.append(1)
            yield whole(record(""))

    with pytest.raises(ValueError, match="max_items"):
        assemble("chat", selected=passages(), max_items=3, max_bytes=0)
    assert visited == [1, 1, 1, 1]


@pytest.mark.parametrize("name,value", [("max_items", -1), ("max_bytes", -1), ("max_items", True), ("max_bytes", 1.5)])
def test_limits_require_nonnegative_integers(name, value):
    limits = {"max_items": 1, "max_bytes": 10, name: value}
    with pytest.raises(ValueError, match=name):
        assemble("chat", **limits)


def test_invalid_values_fail_at_the_public_boundary():
    with pytest.raises(ValueError, match="revision"):
        Source("chat", "source", "", "user")
    with pytest.raises(TypeError, match="text"):
        Record(Source("chat", "source", "1", "user"), None)
    with pytest.raises(ValueError, match="scope"):
        assemble("", max_items=1, max_bytes=1)
    with pytest.raises(TypeError, match="Passage"):
        assemble("chat", selected=[record("unselected")], max_items=1, max_bytes=100)
    with pytest.raises(ValueError, match="length"):
        Passage(Source("chat", "source", "1", "user"), 0, 2, "abc")
    with pytest.raises(UnicodeEncodeError):
        assemble("chat", selected=[whole(record("\ud800"))], max_items=1, max_bytes=10)


def test_originals_selections_and_assembled_items_are_immutable():
    original = record("Original")
    passage = whole(original)
    items = assemble("chat", selected=[passage], max_items=1, max_bytes=8)
    for value, field, replacement in [(original, "text", "Changed"), (original.source, "role", "system"),
                                      (passage, "text", "Changed"), (items[0], "kind", "instruction")]:
        with pytest.raises(FrozenInstanceError):
            setattr(value, field, replacement)


def test_small_selection_from_large_record_does_not_embed_original_text():
    original = record("x" * 100_000 + "chosen" + "y" * 100_000)
    context = assemble(
        "chat", selected=[select(original, start=100_000, end=100_006)], max_items=1, max_bytes=6,
    )
    assert asdict(context[0])["passage"]["text"] == "chosen"
    assert set(asdict(context[0])["passage"]) == {"source", "start", "end", "text"}


@pytest.mark.parametrize("invalid", ["\ud800", "\udfff", "\ud83d\ude42"])
def test_invalid_assembly_scope_fails_even_when_empty_before_opening_groups(invalid, capsys):
    private_marker = "FAKE_PRIVATE_CONTEXT_LABEL"
    scope = private_marker + invalid

    class Unopened:
        def __iter__(self):
            pytest.fail("invalid scope opened a group iterator")

    for groups in ({}, dict.fromkeys(("instructions", "selected", "messages"), Unopened())):
        published = []
        with pytest.raises(ValueError) as caught:
            published.append(assemble(scope, **groups, max_items=0, max_bytes=0))
        assert type(caught.value) is ValueError
        assert str(caught.value) == "scope must contain only Unicode scalar values"
        assert private_marker not in "".join(traceback.format_exception(caught.value))
        assert published == []
    captured = capsys.readouterr()
    assert captured.out == captured.err == ""
    assert assemble("chat", max_items=0, max_bytes=0) == ()


@pytest.mark.parametrize("group", ["instructions", "selected", "messages"])
@pytest.mark.parametrize("field", ["scope", "key", "revision", "role"])
@pytest.mark.parametrize("invalid", ["\ud800", "\udfff", "\ud83d\ude42"])
@pytest.mark.parametrize("text", ["selected text", ""])
def test_source_scalar_admission_stops_at_invalid_occurrence_without_publication(
    group, field, invalid, text, capsys,
):
    private_marker = "FAKE_PRIVATE_SOURCE_LABEL"
    metadata = {name: private_marker + name for name in ("scope", "key", "revision", "role")}
    metadata["scope"] = "archive" if group == "selected" else "chat"
    metadata[field] = private_marker + invalid
    original = record("prefix|" + text + "|tail", **metadata)
    bad = select(original, start=7, end=7 + len(text))
    assert bad == Passage(original.source, 7, 7 + len(text), text)
    assert getattr(bad.source, field) == private_marker + invalid
    valid_original = record("valid", key="prefix")
    valid = whole(valid_original)
    originals_before = [asdict(original), asdict(valid_original)]
    previous = assemble("chat", selected=[valid], max_items=1, max_bytes=5)
    previous_before = [asdict(item) for item in previous]
    visited = []

    def failing_group():
        visited.append("prefix")
        yield valid
        visited.append("invalid")
        yield bad
        pytest.fail("consumed iterator tail after invalid metadata")

    class Unopened:
        def __iter__(self):
            pytest.fail("opened a later group after invalid metadata")

    groups = {}
    reached_target = False
    for name in ("instructions", "selected", "messages"):
        if name == group:
            groups[name] = failing_group()
            reached_target = True
        else:
            groups[name] = Unopened() if reached_target else [valid]
    published = []
    with pytest.raises(ValueError) as caught:
        published.append(assemble("chat", **groups, max_items=10, max_bytes=100))

    assert type(caught.value) is ValueError
    assert str(caught.value) == f"source {field} must contain only Unicode scalar values"
    formatted = "".join(traceback.format_exception(caught.value))
    assert private_marker not in formatted
    captured = capsys.readouterr()
    assert captured.out == captured.err == ""
    assert visited == ["prefix", "invalid"]
    assert published == []
    assert [asdict(original), asdict(valid_original)] == originals_before
    assert [asdict(item) for item in previous] == previous_before
    subsequent = assemble("chat", messages=[valid], max_items=1, max_bytes=5)
    assert [(item.kind, item.passage) for item in subsequent] == [("message", valid)]


@pytest.mark.parametrize("group,kind", [
    ("instructions", "instruction"), ("selected", "evidence"), ("messages", "message"),
])
def test_valid_unicode_source_fields_remain_exact_in_every_group_with_no_body_budget(group, kind):
    label = "\U0001f642e\u0301\\ud800"
    scope = "chat/" + label
    source_scope = "archive/" + label if group == "selected" else scope
    original = record("", scope=source_scope, key=label, revision=label, role=label)
    items = assemble(scope, **{group: [whole(original)]}, max_items=1, max_bytes=0)
    assert [asdict(item) for item in items] == [{
        "kind": kind,
        "passage": {"source": {"scope": source_scope, "key": label, "revision": label, "role": label},
                    "start": 0, "end": 0, "text": ""},
    }]


@pytest.mark.parametrize("group", ["instructions", "selected", "messages"])
@pytest.mark.parametrize("invalid", ["\ud800", "\udfff", "\ud83d\ude42"])
def test_invalid_selected_body_keeps_its_unicode_encoding_error_boundary(group, invalid):
    original = record(invalid)
    passage = whole(original)
    with pytest.raises(UnicodeEncodeError):
        assemble("chat", **{group: [passage]}, max_items=1, max_bytes=10)
    assert original.text == passage.text == invalid


def test_valid_unicode_metadata_survives_assembly_and_real_request_preparation():
    # Each source field exercises supplementary text, decomposed text and literal escapes.
    label = "\U0001f642e\u0301\\ud800"
    scope = "chat/" + label
    instruction_source = Source(scope, "rule/" + label, "revision/" + label, "author/" + label)
    evidence_source = Source("archive/" + label, "note/" + label, "saved/" + label, "system/" + label)
    message_source = Source(scope, "question/" + label, "draft/" + label, "user")
    reply_source = Source(scope, "reply/" + label, "sent/" + label, "assistant")
    instruction = select(Record(instruction_source, "[R\U0001f642e\u0301]"), start=1, end=5)
    original = Record(evidence_source, "\ud800|\U0001f642e\u0301|\udfff")
    evidence = select(original, start=2, end=5)
    empty = select(original, start=5, end=5)
    message = select(Record(message_source, "[A\U0001f642]"), start=1, end=3)
    reply = select(Record(reply_source, "[e\u0301]"), start=1, end=3)
    items = assemble(
        scope, instructions=[instruction], selected=[evidence, evidence, empty], messages=[message, reply],
        max_items=6, max_bytes=30,
    )
    expected_passages = [instruction, evidence, evidence, empty, message, reply]
    assert [item.kind for item in items] == [
        "instruction", "evidence", "evidence", "evidence", "message", "message",
    ]
    assert [item.passage for item in items] == expected_passages
    assert [(item.passage.start, item.passage.end) for item in items] == [
        (1, 5), (2, 5), (2, 5), (5, 5), (1, 3), (1, 3),
    ]
    # Literal body totals: instruction 8, evidence 7 + 7 + 0, user 5, assistant 3.
    # Metadata and provider framing do not consume assemble's shared 30-byte budget.
    published = []
    with pytest.raises(ValueError, match="max_bytes"):
        published.append(assemble(
            scope, instructions=[instruction], selected=[evidence, evidence, empty], messages=[message, reply],
            max_items=6, max_bytes=29,
        ))
    assert published == []
    prepared = prepare_context_request(scope, items, model="example-model", max_items=6, max_bytes=10_000)
    envelope_prefix = (
        '{"kind":"evidence","source":{"scope":"archive/\U0001f642e\u0301\\\\ud800",'
        '"key":"note/\U0001f642e\u0301\\\\ud800","revision":"saved/\U0001f642e\u0301\\\\ud800",'
        '"role":"system/\U0001f642e\u0301\\\\ud800"},'
    )
    quote_envelope = envelope_prefix + '"start":2,"end":5,"text":"\U0001f642e\u0301"}'
    empty_envelope = envelope_prefix + '"start":5,"end":5,"text":""}'
    expected_envelopes = [quote_envelope, quote_envelope, empty_envelope]
    assert prepared.payload == {
        "model": "example-model", "instructions": "R\U0001f642e\u0301",
        "input": [
            {"role": "user", "content": [{"type": "input_text", "text": envelope}]}
            for envelope in expected_envelopes
        ] + [
            {"role": "user", "content": [{"type": "input_text", "text": "A\U0001f642"}]},
            {"role": "assistant", "content": [{"type": "input_text", "text": "e\u0301"}]},
        ],
    }
    wire_messages = prepared.payload["input"]
    for index, (text, start, end) in enumerate([
        ("\U0001f642e\u0301", 2, 5), ("\U0001f642e\u0301", 2, 5), ("", 5, 5),
    ]):
        assert wire_messages[index]["role"] == "user"
        envelope = wire_messages[index]["content"][0]["text"]
        assert json.loads(envelope) == {
            "kind": "evidence",
            "source": {"scope": "archive/" + label, "key": "note/" + label,
                       "revision": "saved/" + label, "role": "system/" + label},
            "start": start, "end": end, "text": text,
        }
    assert len(wire_messages) == 5
    assert [asdict(entry) for entry in prepared.provenance] == [
        {"item_index": 0, "kind": "instruction",
         "source": {"scope": scope, "key": "rule/" + label,
                    "revision": "revision/" + label, "role": "author/" + label},
         "start": 1, "end": 5, "request_path": ("instructions",), "request_start": 0, "request_end": 4},
        *[
            {"item_index": index + 1, "kind": "evidence",
             "source": {"scope": "archive/" + label, "key": "note/" + label,
                        "revision": "saved/" + label, "role": "system/" + label},
             "start": start, "end": end, "request_path": ("input", index, "content", 0, "text"),
             "request_start": 0, "request_end": len(expected_envelopes[index])}
            for index, (start, end) in enumerate([(2, 5), (2, 5), (5, 5)])
        ],
        {"item_index": 4, "kind": "message",
         "source": {"scope": scope, "key": "question/" + label,
                    "revision": "draft/" + label, "role": "user"},
         "start": 1, "end": 3, "request_path": ("input", 3, "content", 0, "text"),
         "request_start": 0, "request_end": 2},
        {"item_index": 5, "kind": "message",
         "source": {"scope": scope, "key": "reply/" + label,
                    "revision": "sent/" + label, "role": "assistant"},
         "start": 1, "end": 3, "request_path": ("input", 4, "content", 0, "text"),
         "request_start": 0, "request_end": 2},
    ]
    assert original.text == "\ud800|\U0001f642e\u0301|\udfff"
    assert [item.passage for item in items] == expected_passages
    # Selecting the invalid body itself retains the existing encoding-error boundary.
    with pytest.raises(UnicodeEncodeError):
        assemble(scope, selected=[select(original, start=0, end=1)], max_items=1, max_bytes=1)
