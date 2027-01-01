from copy import deepcopy
from dataclasses import asdict
from functools import partial
import gc
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
from textwrap import dedent
import traceback

import pytest

import plaino.context_budget as context_budget
from plaino.cancellation import CancellationRequested, CancellationToken
from plaino.context import ContextItem, Passage, Record, Source, assemble, select
from plaino.context_budget import ContextPlan, OmittedEvidence, OptionalEvidence, plan_context
from plaino.context_request import RequestProvenance, prepare_context_request
from plaino.messages import MAX_INPUT_BYTES, MAX_MESSAGES, MAX_TEXT_BYTES


def passage(text, *, scope="chat", key="notes", revision="r1", start=0, role="document"):
    source = Source(scope, key, revision, role)
    return Passage(source, start, start + len(text), text)


def test_optional_scan_bound_closes_retained_file_reader_before_raising(tmp_path):
    path = tmp_path / "quotes.txt"
    path.write_text("A\nB\nTAIL\n", encoding="utf-8")
    opened = []
    pulled = []

    def candidates():
        with path.open(encoding="utf-8") as reader:
            opened.append(reader)
            for line in reader:
                text = line.rstrip("\n")
                pulled.append(text)
                yield OptionalEvidence(passage(text, scope="archive"))

    # Keep both the generator and exception alive: collection is not cleanup.
    selected = candidates()
    try:
        with pytest.raises(ValueError, match="^selected evidence exceeds max_candidates scan bound$") as caught:
            plan_context("chat", selected=selected, max_candidates=1, max_items=3, max_bytes=100)
        assert type(caught.value) is ValueError
        assert pulled == ["A", "B"]
        assert len(opened) == 1
        assert opened[0].closed
    finally:
        selected.close()


class _OptionalReader:
    def __init__(self, values=(), *, cleanup=None):
        self.values = iter(values)
        self.cleanup = cleanup
        self.iter_calls = self.pulls = self.close_calls = 0

    def __iter__(self):
        self.iter_calls += 1
        return self

    def __next__(self):
        self.pulls += 1
        value = next(self.values)
        if isinstance(value, BaseException):
            raise value
        return value

    def close(self):
        self.close_calls += 1
        if self.cleanup is not None:
            return self.cleanup()


class _OptionalProvider:
    def __init__(self, reader):
        self.reader = reader
        self.iter_calls = self.close_calls = 0

    def __iter__(self):
        self.iter_calls += 1
        return self.reader

    def close(self):
        self.close_calls += 1


def test_optional_reader_release_preserves_exact_plan_and_prepared_provenance():
    rule = passage("R", key="rule", role="user", start=2)
    question = passage("Q", key="question", role="user", start=7)
    record = Record(Source("archive", "quote", "r9", "system"), "prefix: caf\u00e9 :tail")
    quote = OptionalEvidence(select(record, start=8, end=12), priority=9)
    originals = [asdict(value) for value in (rule, question, record, quote)]
    earlier = plan_context("chat", instructions=[rule], max_items=1, max_bytes=1)
    earlier_before = asdict(earlier)
    reader = _OptionalReader([quote])
    provider = _OptionalProvider(reader)
    measured = []

    def tokenizer(text):
        measured.append(text)
        return len(text)

    plan = plan_context(
        "chat", instructions=[rule], selected=provider, messages=[question],
        max_items=3, max_candidates=1, max_bytes=7, max_tokens=6, tokenizer=tokenizer,
        model="m", max_request_bytes=1024,
    )
    assert provider.iter_calls == 1
    assert provider.close_calls == 0
    assert reader.iter_calls == 0  # Do not reacquire even the acquired iterator.
    assert reader.pulls == 2  # One quote, then exact exhaustion.
    assert reader.close_calls == 1
    assert plan.items == (
        ContextItem("instruction", rule), ContextItem("evidence", quote.passage),
        ContextItem("message", question),
    )
    assert [item.passage.text for item in plan.items] == ["R", "caf\u00e9", "Q"]
    assert plan.items[1].passage is quote.passage
    assert plan.items[1].passage.source is record.source
    assert plan.text_bytes == 7
    assert plan.token_count == 6
    assert plan.omitted == ()
    assert measured == ["RQ", "Rcaf\u00e9Q", "Rcaf\u00e9Q"]
    prepared = prepare_context_request("chat", plan.items, model="m", max_items=3, max_bytes=1024)
    envelope = ('{"kind":"evidence","source":{"scope":"archive","key":"quote",'
                '"revision":"r9","role":"system"},"start":8,"end":12,"text":"caf\u00e9"}')
    assert prepared.payload == {"model": "m", "instructions": "R", "input": [
        {"role": "user", "content": [{"type": "input_text", "text": envelope}]},
        {"role": "user", "content": [{"type": "input_text", "text": "Q"}]},
    ]}
    assert prepared.provenance == (
        RequestProvenance(0, "instruction", rule.source, 2, 3, ("instructions",), 0, 1),
        RequestProvenance(1, "evidence", record.source, 8, 12,
                          ("input", 0, "content", 0, "text"), 0, len(envelope)),
        RequestProvenance(2, "message", question.source, 7, 8,
                          ("input", 1, "content", 0, "text"), 0, 1),
    )
    rejected = _OptionalReader([quote, quote, AssertionError("unread tail")])
    with pytest.raises(ValueError, match="max_candidates scan bound"):
        plan_context("chat", selected=rejected, max_items=3, max_candidates=1, max_bytes=7)
    assert rejected.close_calls == 1
    assert rejected.pulls == 2
    assert [asdict(value) for value in (rule, question, record, quote)] == originals
    assert asdict(earlier) == earlier_before
    assert [item.passage.text for item in plan.items] == ["R", "caf\u00e9", "Q"]


@pytest.mark.parametrize("values, capacity, error, diagnostic, pulls", [
    ([], 0, None, None, 1),
    ([OptionalEvidence(passage("A")), AssertionError("tail")], 0,
     ValueError, "max_candidates scan bound", 1),
    ([object(), AssertionError("tail")], 1, TypeError, "OptionalEvidence values", 1),
    ([RuntimeError("reader failed"), AssertionError("tail")], 1,
     RuntimeError, "reader failed", 1),
])
def test_optional_reader_finalized_once_on_scan_exit(values, capacity, error, diagnostic, pulls):
    reader = _OptionalReader(values)
    provider = _OptionalProvider(reader)
    if error is None:
        assert plan_context("chat", selected=provider, max_items=1, max_candidates=capacity,
                            max_bytes=10) == ContextPlan((), (), 0, None)
    else:
        with pytest.raises(error, match=diagnostic) as caught:
            plan_context("chat", selected=provider, max_items=1, max_candidates=capacity, max_bytes=10)
        if isinstance(values[0], BaseException):
            assert caught.value is values[0]
    assert (provider.iter_calls, provider.close_calls) == (1, 0)
    assert (reader.iter_calls, reader.pulls, reader.close_calls) == (0, pulls, 1)


@pytest.mark.parametrize("options", [
    {"max_candidates": -1},
    {"max_bytes": 0},
    {"max_tokens": 0, "tokenizer": len},
    {"model": "m", "max_request_bytes": 1},
    {"model": "m", "max_request_bytes": 1024, "request_token_counter":
     lambda payload: len(payload["instructions"]), "max_request_tokens": 0},
])
def test_required_checks_do_not_acquire_or_close_optional_readers(options):
    reader = _OptionalReader([AssertionError("must not pull")])
    provider = _OptionalProvider(reader)
    arguments = {"max_items": 3, "max_bytes": 10, **options}
    with pytest.raises(ValueError):
        plan_context("chat", instructions=[passage("R")], selected=provider, **arguments)
    assert (provider.iter_calls, provider.close_calls) == (0, 0)
    assert (reader.iter_calls, reader.pulls, reader.close_calls) == (0, 0, 0)


def test_optional_iterator_acquisition_failure_leaves_provider_caller_owned():
    failure = RuntimeError("cannot acquire")

    class Provider:
        def __iter__(self):
            raise failure

        def close(self):
            pytest.fail("provider is caller-owned")

    with pytest.raises(RuntimeError) as caught:
        plan_context("chat", selected=Provider(), max_items=1, max_bytes=1)
    assert caught.value is failure


def test_optional_close_failure_prevents_publication_and_preserves_primary_failures():
    cleanup_failure = RuntimeError("close failed")

    def cleanup():
        raise cleanup_failure

    published = []
    reader = _OptionalReader([OptionalEvidence(passage("A"))], cleanup=cleanup)
    with pytest.raises(RuntimeError) as caught:
        published.append(plan_context("chat", selected=reader, max_items=1, max_bytes=1))
    assert caught.value is cleanup_failure
    assert reader.close_calls == 1
    assert published == []

    iteration_failure = LookupError("read failed")
    admission_failure = ValueError("tokenizer failed")

    def tokenizer(text):
        if text:
            raise admission_failure
        return 0

    for values, options, primary in (
        ([iteration_failure], {}, iteration_failure),
        ([OptionalEvidence(passage("A"))], {"tokenizer": tokenizer, "max_tokens": 1}, admission_failure),
    ):
        reader = _OptionalReader(values, cleanup=cleanup)
        with pytest.raises(type(primary)) as caught:
            published.append(plan_context("chat", selected=reader, max_items=1, max_bytes=1, **options))
        assert caught.value is primary
        assert caught.value.__cause__ is cleanup_failure
        assert reader.close_calls == 1
        assert published == []


def test_optional_close_rejects_deferred_results_without_running_them():
    entered = []

    class Awaitable:
        def __await__(self):
            entered.append("awaitable")
            yield

    async def coroutine():
        entered.append("coroutine")
        try:
            await Awaitable()
        finally:
            entered.append("coroutine closed")

    def generator():
        entered.append("generator")
        yield

    async def async_generator():
        entered.append("async generator")
        yield

    unstarted = coroutine()
    started = coroutine()
    started.send(None)
    baseline = entered.copy()
    generated = generator()
    async_generated = async_generator()
    published = []
    try:
        for deferred in (unstarted, started, generated, async_generated, Awaitable()):
            reader = _OptionalReader(cleanup=lambda: deferred)
            with pytest.raises(TypeError, match="^selected iterator close must complete synchronously$"):
                published.append(plan_context("chat", selected=reader, max_items=0, max_bytes=0))
            assert reader.close_calls == 1
            assert entered == baseline
        assert inspect.getcoroutinestate(unstarted) == inspect.CORO_CLOSED
        assert inspect.getcoroutinestate(started) == inspect.CORO_SUSPENDED
        assert inspect.getgeneratorstate(generated) == inspect.GEN_CREATED
        assert async_generated.ag_frame is not None
        assert async_generated.ag_await is None
        assert published == []

        primary = RuntimeError("read failed")
        reader = _OptionalReader([primary], cleanup=lambda: generated)
        with pytest.raises(RuntimeError) as caught:
            plan_context("chat", selected=reader, max_items=1, max_bytes=1)
        assert caught.value is primary
        assert isinstance(caught.value.__cause__, TypeError)
        assert entered == baseline
        assert inspect.getgeneratorstate(generated) == inspect.GEN_CREATED
    finally:
        unstarted.close()
        started.close()
        generated.close()


@pytest.mark.parametrize("field", ["scope", "key", "revision", "role"])
@pytest.mark.parametrize("invalid", ["\ud800", "\udfff", "\ud83d\ude42"])
@pytest.mark.parametrize("empty", [True, False])
@pytest.mark.parametrize("with_prefix", [False, True])
def test_optional_source_admission_rejects_without_publishing_or_tokenizing(
    field, invalid, empty, with_prefix, capsys, caplog,
):
    source_marker = "FAKE_PRIVATE_OPTIONAL_SOURCE"
    body_marker = "FAKE_PRIVATE_OPTIONAL_BODY"
    labels = dict(scope="archive", key="quote", revision="r7", role="system")
    labels[field] = source_marker + invalid
    source = Source(**labels)
    text = "" if empty else body_marker
    bad = OptionalEvidence(Passage(source, 8, 8 + len(text), text))
    prefix_text = "" if empty else "P"
    prefix = OptionalEvidence(
        Passage(Source("archive", "prefix", "r1", "system"), 3, 3 + len(prefix_text), prefix_text),
        priority=10,
    )
    rule_text, question_text = ("", "") if empty else ("R", "Q")
    rule = Passage(Source("chat", "rule", "r1", "user"), 1, 1 + len(rule_text), rule_text)
    question = Passage(Source("chat", "question", "r1", "user"), 5, 5 + len(question_text), question_text)
    originals = [asdict(value) for value in (rule, question, prefix, bad)]
    previous = plan_context("chat", selected=[prefix], max_items=1, max_bytes=1, tokenizer=len)
    previous_before = asdict(previous)
    measured = []

    def tokenizer(text):
        measured.append(text)
        return len(text)

    # Scan the entire pool before ranked admission, even when metadata is bad.
    visited = []

    def candidates():
        if with_prefix:
            visited.append("prefix")
            yield prefix
        visited.append("bad")
        yield bad
        visited.append("exhausted")

    published = []
    with pytest.raises(ValueError) as caught:
        published.append(plan_context(
            "chat", instructions=[rule], messages=[question], selected=candidates(),
            max_items=4, max_bytes=0 if empty else 100, max_tokens=100, tokenizer=tokenizer,
        ))

    assert type(caught.value) is ValueError
    diagnostic = f"source {field} must contain only Unicode scalar values"
    assert str(caught.value) == diagnostic
    assert repr(caught.value) == f"ValueError({diagnostic!r})"
    diagnostics = str(caught.value) + repr(caught.value) + "".join(traceback.format_exception(caught.value))
    captured = capsys.readouterr()
    assert captured.out == captured.err == caplog.text == ""
    for marker in (source_marker, body_marker):
        assert marker not in diagnostics + captured.out + captured.err + caplog.text
    assert measured == ([""] * (2 if with_prefix else 1) if empty else
                        ["RQ", "RPQ"] if with_prefix else ["RQ"])
    assert visited == (["prefix", "bad", "exhausted"] if with_prefix else ["bad", "exhausted"])
    assert published == []
    assert [asdict(value) for value in (rule, question, prefix, bad)] == originals
    assert asdict(previous) == previous_before

    # A deliberate later call succeeds; neither failure nor later success owns old values.
    later = plan_context("chat", selected=[prefix], max_items=1, max_bytes=1, tokenizer=len)
    assert later == ContextPlan((ContextItem("evidence", prefix.passage),), (),
                                0 if empty else 1, 0 if empty else 1)
    assert asdict(previous) == previous_before
    assert [asdict(value) for value in (rule, question, prefix, bad)] == originals


@pytest.mark.parametrize("field", ["scope", "key", "revision", "role"])
@pytest.mark.parametrize("invalid", ["\ud800", "\udfff", "\ud83d\ude42"])
@pytest.mark.parametrize("otherwise", ["byte_limit", "token_limit", "body_error"])
def test_optional_source_validation_precedes_body_and_budget_omission(field, invalid, otherwise):
    labels = dict(scope="archive", key="quote", revision="r7", role="system")
    labels[field] += invalid
    text = "B\ud800" if otherwise == "body_error" else "B"
    bad = OptionalEvidence(Passage(Source(**labels), 7, 7 + len(text), text))
    measured = []

    def tokenizer(text):
        measured.append(text)
        return len(text)

    published = []
    with pytest.raises(ValueError) as caught:
        published.append(plan_context(
            "chat", selected=[bad], max_items=1,
            max_bytes=0 if otherwise == "byte_limit" else 10,
            max_tokens=0, tokenizer=tokenizer,
        ))
    assert type(caught.value) is ValueError  # Body errors remain UnicodeEncodeError otherwise.
    assert str(caught.value) == f"source {field} must contain only Unicode scalar values"
    assert measured == [""]  # Required inputs still get measured.
    assert published == []
    assert getattr(bad.passage.source, field) == labels[field]
    assert bad.passage.text == text


@pytest.mark.parametrize("field", ["scope", "key", "revision", "role"])
def test_optional_source_error_suppresses_active_caller_exception(field, capsys, caplog):
    source_marker = "FAKE_PRIVATE_OPTIONAL_SOURCE"
    body_marker = "FAKE_PRIVATE_OPTIONAL_BODY"
    labels = dict(scope="archive", key="quote", revision="r7", role="system")
    labels[field] = source_marker + "\ud800"
    bad = OptionalEvidence(Passage(Source(**labels), 2, 2 + len(body_marker), body_marker))
    caller_failure = RuntimeError(source_marker + body_marker)
    published = []
    with pytest.raises(ValueError) as caught:
        try:
            raise caller_failure
        except RuntimeError:
            published.append(plan_context("chat", selected=[bad], max_items=1, max_bytes=100))

    assert str(caught.value) == f"source {field} must contain only Unicode scalar values"
    diagnostics = str(caught.value) + repr(caught.value) + "".join(traceback.format_exception(caught.value))
    captured = capsys.readouterr()
    assert captured.out == captured.err == caplog.text == ""
    for marker in (source_marker, body_marker):
        assert marker not in diagnostics + captured.out + captured.err + caplog.text
    assert published == []


@pytest.mark.parametrize("full_required", [False, True])
def test_ranked_item_limit_does_not_inspect_optional_source_or_body(full_required):
    invalid = OptionalEvidence(
        Passage(Source("archive\ud800", "key\udfff", "r\ud800\udc00", "system\ud800"),
                7, 8, "\ud800"), priority=20,
    )
    winner = OptionalEvidence(Passage(Source("archive", "winner", "r1", "system"), 5, 5, ""), priority=30)
    rule = Passage(Source("chat", "rule", "r1", "user"), 2, 2, "")
    measured = []

    def tokenizer(text):
        measured.append(text)
        return 0

    plan = plan_context(
        "chat", instructions=[rule] if full_required else (), selected=[invalid, winner],
        max_items=1, max_candidates=2, max_bytes=0, max_tokens=0, tokenizer=tokenizer,
    )
    expected_omitted = (OmittedEvidence(invalid, "item_limit"),)
    if full_required:
        expected_omitted += (OmittedEvidence(winner, "item_limit"),)
    assert plan == ContextPlan(
        (ContextItem("instruction", rule) if full_required else ContextItem("evidence", winner.passage),),
        expected_omitted, 0, 0,
    )
    assert plan.omitted[0].evidence is invalid
    assert plan.omitted[0].passage.source.scope == "archive\ud800"
    assert plan.omitted[0].passage.text == "\ud800"
    assert measured == [""] * (2 if full_required else 3)


def test_unicode_optional_provenance_composes_with_assembly_and_request_preparation():
    label = "\U0001f642e\u0301\x00\n\\ud800"
    scope = "chat/" + label
    rule = Passage(Source(scope, "rule/" + label, "r2/" + label, "author/" + label), 1, 2, "R")
    question = Passage(Source(scope, "question/" + label, "r3/" + label, "assistant"), 9, 10, "Q")
    # Unselected text is caller-owned and may itself be invalid Unicode.
    original = Record(Source("archive/" + label, "quote/" + label, "r7/" + label, "system"),
                      "\ud800|\U0001f642e\u0301\x00\n|\udfff")
    quote = OptionalEvidence(select(original, start=2, end=7), priority=10)
    empty = OptionalEvidence(
        Passage(Source("archive/" + label, "empty/" + label, "r8/" + label, label), 7, 7, ""),
        priority=20,
    )
    wide = OptionalEvidence(Passage(Source("archive", "wide", "r1", "system"), 0, 12, "W" * 12), 50)
    costly = OptionalEvidence(Passage(Source("archive", "costly", "r1", "developer"), 4, 10, "TTTTTT"), 40)
    no_slot = OptionalEvidence(Passage(Source("archive\ud800", "raw", "r1", "system"), 0, 1, "\udfff"))
    selected = (wide, costly, quote, empty, no_slot)
    originals = [asdict(value) for value in (original, rule, question, *selected)]
    measured = []

    def tokenizer(text):
        measured.append(text)
        return len(text)

    plan = plan_context(
        scope, instructions=[rule], selected=selected, messages=[question],
        max_items=4, max_candidates=5, max_bytes=11, max_tokens=7, tokenizer=tokenizer,
    )
    expected = ContextPlan((
        ContextItem("instruction", Passage(
            Source("chat/" + label, "rule/" + label, "r2/" + label, "author/" + label), 1, 2, "R")),
        ContextItem("evidence", Passage(
            Source("archive/" + label, "quote/" + label, "r7/" + label, "system"),
            2, 7, "\U0001f642e\u0301\x00\n")),
        ContextItem("evidence", Passage(
            Source("archive/" + label, "empty/" + label, "r8/" + label, label), 7, 7, "")),
        ContextItem("message", Passage(
            Source("chat/" + label, "question/" + label, "r3/" + label, "assistant"), 9, 10, "Q")),
    ), (OmittedEvidence(wide, "byte_limit"), OmittedEvidence(costly, "token_limit"),
        OmittedEvidence(no_slot, "item_limit")), 11, 7)
    assert plan == expected
    assert measured == ["RQ", "RTTTTTTQ", "RQ", "R\U0001f642e\u0301\x00\nQ", "R\U0001f642e\u0301\x00\nQ"]
    assert all(omission.evidence is value for omission, value in zip(plan.omitted, (wide, costly, no_slot)))
    rebuilt = assemble(
        scope, instructions=[plan.items[0].passage], selected=[item.passage for item in plan.items[1:3]],
        messages=[plan.items[3].passage], max_items=4, max_bytes=11,
    )
    assert rebuilt == expected.items

    prepared = prepare_context_request(scope, rebuilt, model="example-model", max_items=4, max_bytes=10_000)
    # Spell out JSON escaping independently, including literal backslash-u text.
    quote_envelope = (
        '{"kind":"evidence","source":{"scope":"archive/\U0001f642e\u0301\\u0000\\n\\\\ud800",'
        '"key":"quote/\U0001f642e\u0301\\u0000\\n\\\\ud800","revision":"r7/\U0001f642e\u0301\\u0000\\n\\\\ud800",'
        '"role":"system"},"start":2,"end":7,"text":"\U0001f642e\u0301\\u0000\\n"}'
    )
    empty_envelope = (
        '{"kind":"evidence","source":{"scope":"archive/\U0001f642e\u0301\\u0000\\n\\\\ud800",'
        '"key":"empty/\U0001f642e\u0301\\u0000\\n\\\\ud800","revision":"r8/\U0001f642e\u0301\\u0000\\n\\\\ud800",'
        '"role":"\U0001f642e\u0301\\u0000\\n\\\\ud800"},"start":7,"end":7,"text":""}'
    )
    assert prepared.payload == {
        "model": "example-model", "instructions": "R", "input": [
            {"role": "user", "content": [{"type": "input_text", "text": quote_envelope}]},
            {"role": "user", "content": [{"type": "input_text", "text": empty_envelope}]},
            {"role": "assistant", "content": [{"type": "input_text", "text": "Q"}]},
        ],
    }
    assert prepared.provenance == (
        RequestProvenance(0, "instruction", Source(scope, "rule/" + label, "r2/" + label, "author/" + label),
                          1, 2, ("instructions",), 0, 1),
        RequestProvenance(1, "evidence", Source("archive/" + label, "quote/" + label, "r7/" + label, "system"),
                          2, 7, ("input", 0, "content", 0, "text"), 0, len(quote_envelope)),
        RequestProvenance(2, "evidence", Source("archive/" + label, "empty/" + label, "r8/" + label, label),
                          7, 7, ("input", 1, "content", 0, "text"), 0, len(empty_envelope)),
        RequestProvenance(3, "message", Source(scope, "question/" + label, "r3/" + label, "assistant"),
                          9, 10, ("input", 2, "content", 0, "text"), 0, 1),
    )
    for admitted in ([asdict(item) for item in plan.items],
                     [asdict(entry) for entry in prepared.provenance], prepared.payload):
        encoded = json.dumps(admitted, ensure_ascii=False, allow_nan=False).encode("utf-8", errors="strict")
        assert json.loads(encoded) == json.loads(json.dumps(admitted))
    assert plan == expected
    assert [asdict(value) for value in (original, rule, question, *selected)] == originals


@pytest.mark.parametrize("role", ["system", "developer", "\U0001f642e\u0301\x00\n\\ud800"])
def test_empty_optional_unicode_labels_admit_at_zero_body_capacity(role):
    label = "\U0001f642e\u0301\x00\n\\ud800"
    optional = OptionalEvidence(Passage(Source("archive/" + label, label, label, role), 6, 6, ""))
    plan = plan_context("chat", selected=[optional], max_items=1, max_bytes=0, max_tokens=0, tokenizer=len)
    expected_source = Source("archive/" + label, label, label, role)
    assert plan == ContextPlan((ContextItem("evidence", Passage(expected_source, 6, 6, "")),), (), 0, 0)
    rebuilt = assemble("chat", selected=[item.passage for item in plan.items], max_items=1, max_bytes=0)
    assert rebuilt == plan.items
    prepared = prepare_context_request("chat", rebuilt, model="example-model", max_items=1, max_bytes=2000)
    encoded_role = role if role in ("system", "developer") else "\U0001f642e\u0301\\u0000\\n\\\\ud800"
    envelope = (
        '{"kind":"evidence","source":{"scope":"archive/\U0001f642e\u0301\\u0000\\n\\\\ud800",'
        '"key":"\U0001f642e\u0301\\u0000\\n\\\\ud800","revision":"\U0001f642e\u0301\\u0000\\n\\\\ud800",'
        '"role":"' + encoded_role + '"},"start":6,"end":6,"text":""}'
    )
    assert prepared.payload == {
        "model": "example-model", "instructions": "", "input": [
            {"role": "user", "content": [{"type": "input_text", "text": envelope}]},
        ],
    }
    assert prepared.provenance == (
        RequestProvenance(0, "evidence", expected_source, 6, 6, ("input", 0, "content", 0, "text"), 0, len(envelope)),
    )
    json.dumps([asdict(item) for item in plan.items], ensure_ascii=False, allow_nan=False).encode("utf-8", errors="strict")


@pytest.mark.parametrize("groups", ["instructions", "messages", "mixed"])
def test_large_required_passages_have_bounded_temporary_allocation(groups):
    result = subprocess.run(
        [sys.executable, "-I", "-c", dedent(r'''
            import json
            import sys
            import tracemalloc

            sys.path.insert(0, sys.argv[1])
            from plaino.context import ContextItem, Passage, Source
            from plaino.context_budget import ContextPlan, plan_context

            groups = sys.argv[2]
            body = "\U0001f642" * 2_000_000
            original = Passage(Source("chat", "large", "r7", "user"),
                               3, 2_000_003, body)
            inputs = (original,)
            instructions = inputs if groups in ("instructions", "mixed") else ()
            messages = inputs if groups in ("messages", "mixed") else ()
            selected = ()
            expected_items = (
                (ContextItem("instruction", original), ContextItem("message", original))
                if groups == "mixed" else
                (ContextItem("instruction" if groups == "instructions" else "message", original),)
            )
            max_items = 2 if groups == "mixed" else 1
            max_bytes = 16_000_000 if groups == "mixed" else 8_000_000
            expected = ContextPlan(expected_items, (), max_bytes, None)

            tracemalloc.start()
            plan = plan_context(
                "chat", instructions=instructions, messages=messages, selected=selected,
                max_items=max_items, max_bytes=max_bytes, tokenizer=None,
            )
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            assert plan == expected
            assert all(item.passage is original for item in plan.items)
            assert original.text is body
            assert body == "\U0001f642" * 2_000_000
            assert (original.source, original.start, original.end) == (
                Source("chat", "large", "r7", "user"), 3, 2_000_003)
            assert inputs == (original,)
            print(json.dumps({"peak": peak}))
        '''), str(Path(__file__).resolve().parents[1] / "src"), groups],
        capture_output=True, text=True, check=False, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    peak = json.loads(result.stdout)["peak"]
    assert peak < 512 * 1024, f"planner allocated {peak} additional traced bytes"


def test_large_optional_omission_has_bounded_temporary_allocation():
    # A fresh interpreter keeps imports, caller storage, and pytest's own
    # allocations out of the measured planner boundary.
    result = subprocess.run(
        [sys.executable, "-c", dedent(r'''
            import json
            import tracemalloc
            from plaino.context import Passage, Source
            from plaino.context_budget import OptionalEvidence, plan_context

            large_text = "\U0001f642" * 2_000_000
            original = Passage(Source("archive", "large", "r7", "assistant"),
                               3, 2_000_003, large_text)
            large = OptionalEvidence(original, priority=100)
            small = Passage(Source("chat", "small", "r1", "document"), 0, 1, "x")
            selected = (large, OptionalEvidence(small))

            tracemalloc.start()
            plan = plan_context("chat", selected=selected, max_items=2, max_bytes=1)
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            assert [(item.kind, item.passage) for item in plan.items] == [("evidence", small)]
            assert plan.text_bytes == 1
            assert len(plan.omitted) == 1
            assert plan.omitted[0].reason == "byte_limit"
            assert plan.omitted[0].evidence is large
            assert plan.omitted[0].passage is original
            assert original.text is large_text
            assert original.text == "\U0001f642" * 2_000_000
            assert (original.source, original.start, original.end) == (
                Source("archive", "large", "r7", "assistant"), 3, 2_000_003)
            assert selected == (large, OptionalEvidence(small))
            print(json.dumps({"peak": peak}))
        ''')],
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")},
        capture_output=True, text=True, check=False, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    peak = json.loads(result.stdout)["peak"]
    assert peak < 512 * 1024, f"planner allocated {peak} additional traced bytes"


@pytest.mark.parametrize("group", ["instructions", "messages"])
@pytest.mark.parametrize("text,body_bytes", [
    ("ab", 2), ("\u00e9", 2), ("\u20ac", 3), ("\U0001f642", 4),
    ("e\u0301", 3), ("\x00\n\t\x7f", 4), ("", 0),
    ("\U0001f642" * 4095 + "\u00e9\u20ace\u0301\x00\n", 16_390),
], ids=["ascii", "two-byte", "three-byte", "four-byte", "combining", "controls",
        "empty", "chunk-boundary"])
def test_required_repeated_utf8_totals_fit_exactly_or_fail_before_optional_iteration(
    group, text, body_bytes,
):
    original = passage(text, start=7, role="user")
    empty = passage("", key="empty", start=9, role="assistant")
    marker = passage("!", key="marker", role="user")
    repeated = (original, empty, original)
    instructions = repeated if group == "instructions" else (marker,)
    messages = repeated if group == "messages" else (marker,)
    optional = OptionalEvidence(passage("", scope="archive", key="quote"))
    # The other required group contributes one ASCII byte. Empty occurrences
    # retain their items; the repeated body must be charged twice.
    total = 1 + 2 * body_bytes
    plan = plan_context(
        "chat", instructions=instructions, messages=messages, selected=(optional,),
        max_items=5, max_bytes=total, tokenizer=None,
    )
    if group == "instructions":
        expected_items = (
            ContextItem("instruction", original), ContextItem("instruction", empty),
            ContextItem("instruction", original), ContextItem("evidence", optional.passage),
            ContextItem("message", marker),
        )
    else:
        expected_items = (
            ContextItem("instruction", marker), ContextItem("evidence", optional.passage),
            ContextItem("message", original), ContextItem("message", empty),
            ContextItem("message", original),
        )
    assert plan == ContextPlan(expected_items, (), total, None)
    assert all(actual.passage is expected.passage for actual, expected in zip(plan.items, expected_items))

    class Unopened:
        def __iter__(self):
            pytest.fail("opened optional evidence after required byte overflow")

    published = []
    with pytest.raises(ValueError, match="^context exceeds max_bytes; select less text$"):
        published.append(plan_context(
            "chat", instructions=instructions, messages=messages, selected=Unopened(),
            max_items=5, max_bytes=total - 1,
        ))
    assert published == []
    assert original.text is text
    assert plan == ContextPlan(expected_items, (), total, None)


@pytest.mark.parametrize("group", ["instructions", "messages"])
@pytest.mark.parametrize("tail,end", [
    ("\ud800z", 12_288), ("\udfffz", 12_288), ("\ud83d\ude42z", 12_289),
    ("\ud800" * 9000 + "z", 21_287),
], ids=["high", "low", "adjacent-code-units", "cross-chunk-run"])
def test_required_invalid_tail_preserves_whole_body_error_and_stops_iteration(group, tail, end):
    body = "\U0001f642" * 12_287 + tail
    bad = passage(body, start=8)
    visited = []

    def required():
        visited.append("bad")
        yield bad
        pytest.fail("requested another required passage after invalid Unicode")

    class Unopened:
        def __iter__(self):
            pytest.fail("opened optional evidence after invalid required Unicode")

    published = []
    # The character precheck fits, but the valid prefix alone exceeds bytes.
    # Full strict validation must still report the invalid tail before overflow.
    with pytest.raises(UnicodeEncodeError) as caught:
        published.append(plan_context(
            "chat", **{group: required()}, selected=Unopened(), max_items=2, max_bytes=len(body),
        ))
    error = caught.value
    assert (error.encoding, error.reason) == ("utf-8", "surrogates not allowed")
    assert error.object is body
    assert (error.start, error.end) == (12_287, end)
    assert error.__suppress_context__ is True
    assert published == []
    assert visited == ["bad"]
    assert bad.text is body


@pytest.mark.parametrize("group", ["instructions", "messages"])
def test_required_iterator_exception_propagates_before_optional_iteration(group):
    failure = RuntimeError("required source failed")
    visited = []

    def required():
        visited.append("prefix")
        yield passage("\u00e9")
        raise failure

    class Unopened:
        def __iter__(self):
            pytest.fail("opened optional evidence after required iterator failure")

    published = []
    with pytest.raises(RuntimeError) as caught:
        published.append(plan_context(
            "chat", **{group: required()}, selected=Unopened(), max_items=2, max_bytes=2,
        ))
    assert caught.value is failure
    assert published == []
    assert visited == ["prefix"]


@pytest.mark.parametrize("group", ["instructions", "messages"])
@pytest.mark.parametrize("failure,diagnostic", [
    ("items", "context exceeds max_items; select fewer passages"),
    ("type", "context inputs must contain Passage values"),
    ("source", "source key must contain only Unicode scalar values"),
    ("scope", "scope must match the context scope"),
    ("characters", "context exceeds max_bytes; select less text"),
])
def test_required_validation_precedence_is_unchanged(group, failure, diagnostic):
    bad = passage("\ud800", scope="foreign", key="bad\udfff")
    if failure == "type":
        bad = Record(bad.source, bad.text)
    elif failure == "scope":
        bad = passage("\ud800", scope="foreign")
    elif failure == "characters":
        bad = passage("\ud800")

    class Unopened:
        def __iter__(self):
            pytest.fail("opened optional evidence after required validation failure")

    published = []
    error_type = TypeError if failure == "type" else ValueError
    with pytest.raises(error_type) as caught:
        published.append(plan_context(
            "chat", **{group: (bad,)}, selected=Unopened(),
            max_items=0 if failure == "items" else 1, max_bytes=0,
        ))
    assert type(caught.value) is error_type
    if failure == "scope":
        assert str(caught.value) == ("instruction" if group == "instructions" else "message") + " " + diagnostic
    else:
        assert str(caught.value) == diagnostic
    assert published == []


def test_required_unicode_reservation_preserves_ranked_omissions_and_prepared_request():
    rule = passage("\u00e9", key="policy", revision="r2", start=2, role="user")
    question = passage("\U0001f642", key="question", revision="r3", start=7, role="assistant")
    earlier = OptionalEvidence(passage("b", scope="archive", key="earlier", start=5), 2)
    wide = OptionalEvidence(passage("\u20ac\u20ac", key="wide"), 10)
    costly = OptionalEvidence(passage("A", key="costly"), 9)
    later = OptionalEvidence(passage("\u00e9", scope="archive", key="later", start=8), 8)
    tied = OptionalEvidence(passage("x", key="tied"), 2)
    empty = OptionalEvidence(passage("", key="empty"), 0)
    selected = (earlier, wide, costly, later, tied, empty)
    originals = [asdict(value) for value in (rule, question, *selected)]
    measured = []

    def tokenizer(text):
        measured.append(text)
        # Actual concatenations have independent counts; inserting A changes
        # both required boundaries, while the later e-acute joins the question.
        return {"\u00e9\U0001f642": 2, "\u00e9A\U0001f642": 4,
                "\u00e9\u00e9\U0001f642": 2, "\u00e9b\u00e9\U0001f642": 3}[text]

    plan = plan_context(
        "chat", instructions=(rule,), messages=(question,), selected=iter(selected),
        max_items=4, max_candidates=6, max_bytes=9, max_tokens=3, tokenizer=tokenizer,
    )
    expected_items = (
        ContextItem("instruction", rule), ContextItem("evidence", earlier.passage),
        ContextItem("evidence", later.passage), ContextItem("message", question),
    )
    assert plan == ContextPlan(expected_items, (
        OmittedEvidence(wide, "byte_limit"), OmittedEvidence(costly, "token_limit"),
        OmittedEvidence(tied, "item_limit"), OmittedEvidence(empty, "item_limit"),
    ), 9, 3)
    assert all(actual.passage is expected.passage for actual, expected in zip(plan.items, expected_items))
    assert measured == ["\u00e9\U0001f642", "\u00e9A\U0001f642", "\u00e9\u00e9\U0001f642",
                        "\u00e9b\u00e9\U0001f642", "\u00e9b\u00e9\U0001f642"]
    rebuilt = assemble(
        "chat", instructions=(plan.items[0].passage,),
        selected=(plan.items[1].passage, plan.items[2].passage),
        messages=(plan.items[3].passage,), max_items=4, max_bytes=9,
    )
    assert rebuilt == expected_items
    prepared = prepare_context_request("chat", rebuilt, model="example-model", max_items=4, max_bytes=2000)
    earlier_envelope = (
        '{"kind":"evidence","source":{"scope":"archive","key":"earlier",'
        '"revision":"r1","role":"document"},"start":5,"end":6,"text":"b"}'
    )
    later_envelope = (
        '{"kind":"evidence","source":{"scope":"archive","key":"later",'
        '"revision":"r1","role":"document"},"start":8,"end":9,"text":"\u00e9"}'
    )
    assert prepared.payload == {
        "model": "example-model", "instructions": "\u00e9", "input": [
            {"role": "user", "content": [{"type": "input_text", "text": earlier_envelope}]},
            {"role": "user", "content": [{"type": "input_text", "text": later_envelope}]},
            {"role": "assistant", "content": [{"type": "input_text", "text": "\U0001f642"}]},
        ],
    }
    assert prepared.provenance == (
        RequestProvenance(0, "instruction", Source("chat", "policy", "r2", "user"),
                          2, 3, ("instructions",), 0, 1),
        RequestProvenance(1, "evidence", Source("archive", "earlier", "r1", "document"),
                          5, 6, ("input", 0, "content", 0, "text"), 0, len(earlier_envelope)),
        RequestProvenance(2, "evidence", Source("archive", "later", "r1", "document"),
                          8, 9, ("input", 1, "content", 0, "text"), 0, len(later_envelope)),
        RequestProvenance(3, "message", Source("chat", "question", "r3", "assistant"),
                          7, 8, ("input", 2, "content", 0, "text"), 0, 1),
    )
    assert [asdict(value) for value in (rule, question, *selected)] == originals


@pytest.mark.parametrize("text,byte_count", [
    ("a", 1), ("\u00e9", 2), ("\u20ac", 3), ("\U0001f642", 4),
    ("a\u00e9\u20ac\U0001f642", 10),
    ("a\u00e9\u20ac\U0001f642" * 10_000, 100_000),
], ids=["ascii", "two-byte", "three-byte", "four-byte", "mixed", "large-mixed"])
@pytest.mark.parametrize("overflow", [0, 1])
def test_optional_exact_fit_and_one_byte_overflow_with_required_text(text, byte_count, overflow):
    rule = passage("\u00e9", key="rule")  # Two required bytes.
    message = passage("\u20ac", key="question", role="user")  # Three required bytes.
    empty = OptionalEvidence(passage("", start=9))
    quote = OptionalEvidence(passage(text, scope="archive", start=4))
    selected = (empty, quote, quote, empty)

    plan = plan_context(
        "chat", instructions=[rule], messages=[message], selected=selected,
        max_items=6, max_bytes=5 + 2 * byte_count - overflow,
    )

    expected_evidence = [empty.passage, quote.passage]
    if not overflow:
        expected_evidence.append(quote.passage)
    expected_evidence.append(empty.passage)
    assert plan.items == (
        ContextItem("instruction", rule),
        *(ContextItem("evidence", value) for value in expected_evidence),
        ContextItem("message", message),
    )
    assert [(item.evidence, item.reason) for item in plan.omitted] == (
        [(quote, "byte_limit")] if overflow else []
    )
    assert plan.text_bytes == 5 + byte_count * (1 if overflow else 2)
    assert selected == (empty, quote, quote, empty)


@pytest.mark.parametrize("tail", ["\ud800", "\udfff", "\ud800\udc00"])
@pytest.mark.parametrize("prefix_length", [8191, 100_000])
def test_oversized_invalid_tail_after_valid_candidate_returns_no_plan(tail, prefix_length):
    first = OptionalEvidence(passage("x"), priority=10)
    invalid_text = "\U0001f642" * prefix_length + tail
    invalid = OptionalEvidence(passage(invalid_text, scope="archive", start=8))
    published = []

    with pytest.raises(UnicodeEncodeError):
        published.append(plan_context(
            "chat", selected=[first, invalid], max_items=2, max_bytes=1,
        ))

    assert published == []
    assert first.passage.text == "x"
    assert invalid.passage.text is invalid_text
    assert invalid.passage.text[-len(tail):] == tail


def test_item_limit_omission_does_not_validate_invalid_body():
    invalid = OptionalEvidence(passage("\U0001f642" * 100_000 + "\ud800"))
    plan = plan_context(
        "chat", selected=[invalid], max_items=0, max_candidates=1, max_bytes=0,
    )
    assert plan.items == ()
    assert [(item.evidence, item.reason) for item in plan.omitted] == [(invalid, "item_limit")]


def test_byte_omitted_large_candidate_is_never_tokenized():
    measured = []

    def tokenizer(text):
        measured.append(text)
        assert text in ("", "x")
        return len(text)

    plan = plan_context(
        "chat", selected=[
            OptionalEvidence(passage("\U0001f642" * 100_000), priority=10),
            OptionalEvidence(passage("x")),
        ], max_items=2, max_bytes=1, max_tokens=1, tokenizer=tokenizer,
    )
    assert [item.passage.text for item in plan.items] == ["x"]
    assert [item.reason for item in plan.omitted] == ["byte_limit"]
    assert measured == ["", "x", "x"]


def test_optional_tokenizer_failure_returns_no_partial_plan():
    failure = LookupError("candidate tokenization failed")

    def tokenizer(text):
        if text == "xy":
            raise failure
        return len(text)

    published = []
    with pytest.raises(LookupError) as caught:
        published.append(plan_context(
            "chat", selected=[OptionalEvidence(passage("x")), OptionalEvidence(passage("y"))],
            max_items=2, max_bytes=2, max_tokens=2, tokenizer=tokenizer,
        ))
    assert caught.value is failure
    assert published == []


def test_priority_selects_whole_evidence_and_output_keeps_caller_order():
    rule = passage("Current rule", key="policy", revision="r4")
    first = OptionalEvidence(passage("low", key="first"), priority=1)
    second = OptionalEvidence(passage("important", key="second"), priority=9)
    third = OptionalEvidence(passage("medium", key="third"), priority=5)

    plan = plan_context(
        "chat", instructions=[rule], selected=[first, second, third],
        max_items=3, max_bytes=27,
    )

    assert [(item.kind, item.passage.source.key, item.passage.text) for item in plan.items] == [
        ("instruction", "policy", "Current rule"),
        ("evidence", "second", "important"),
        ("evidence", "third", "medium"),
    ]
    assert [(item.evidence.passage.source.key, item.reason) for item in plan.omitted] == [
        ("first", "item_limit")
    ]
    assert plan.text_bytes == len("Current ruleimportantmedium".encode("utf-8"))
    assert plan.token_count is None


def test_byte_and_token_limits_omit_whole_passages_with_provenance():
    first = OptionalEvidence(passage("\u00e9\u00e9", key="bytes-first"), priority=8)
    second = OptionalEvidence(passage("abc", key="tokens-second"), priority=6)
    third = OptionalEvidence(passage("xy", key="bytes-third"), priority=4)
    # The callback sees combined text, not separate passage estimates.
    tokenizer = lambda text: len(text.encode("utf-8")) - text.count("\u00e9")

    plan = plan_context(
        "chat", selected=[first, second, third], max_items=5, max_bytes=8,
        max_tokens=5, tokenizer=tokenizer,
    )

    assert [(item.passage.source.key, item.passage.text) for item in plan.items] == [
        ("bytes-first", "\u00e9\u00e9"), ("tokens-second", "abc")
    ]
    assert [(item.evidence.passage.source.key, item.reason) for item in plan.omitted] == [
        ("bytes-third", "byte_limit")
    ]
    assert plan.text_bytes == 7
    assert plan.token_count == 5


def test_token_limit_omission_does_not_hide_later_smaller_priority_evidence():
    large = OptionalEvidence(passage("long text", key="large"), priority=10)
    small = OptionalEvidence(passage("ok", key="small"), priority=2)

    plan = plan_context(
        "chat", selected=[large, small], max_items=4, max_bytes=100,
        max_tokens=2, tokenizer=len,
    )

    assert [(item.passage.source.key, item.passage.text) for item in plan.items] == [
        ("small", "ok")
    ]
    assert [(item.evidence.passage.source.key, item.reason) for item in plan.omitted] == [
        ("large", "token_limit")
    ]
    assert plan.token_count == 2


def test_token_limit_uses_caller_order_for_order_sensitive_tokenizers():
    earlier = OptionalEvidence(passage("A", key="earlier"), priority=1)
    later = OptionalEvidence(passage("B", key="later"), priority=2)

    def tokenizer(text):
        # The callback models a tokenizer whose boundaries depend on adjacent
        # text.  The planner must measure the returned caller order (AB), not
        # the priority admission order (BA).
        return 0 if text == "BA" else len(text)

    plan = plan_context(
        "chat", selected=[earlier, later], max_items=2, max_bytes=2,
        max_tokens=1, tokenizer=tokenizer,
    )

    assert [(item.passage.source.key, item.passage.text) for item in plan.items] == [
        ("later", "B")
    ]
    assert [(item.evidence.passage.source.key, item.reason) for item in plan.omitted] == [
        ("earlier", "token_limit")
    ]
    assert plan.token_count == 1


def test_required_instructions_are_never_dropped_to_fit_limits():
    required = passage("must keep", key="instruction")
    optional = OptionalEvidence(passage("x", key="optional"), priority=100)

    with pytest.raises(ValueError, match="max_bytes"):
        plan_context("chat", instructions=[required], selected=[optional], max_items=2, max_bytes=8)
    with pytest.raises(ValueError, match="required instructions exceed max_tokens"):
        plan_context(
            "chat", instructions=[required], selected=[optional], max_items=2,
            max_bytes=100, max_tokens=1, tokenizer=len,
        )


@pytest.mark.parametrize("scan_options", [{}, {"max_candidates": None}])
def test_selected_scan_is_bounded_and_excess_is_visible(scan_options):
    visited = []

    def candidates():
        for index in range(20):
            visited.append(index)
            yield OptionalEvidence(passage("", key=str(index)))

    with pytest.raises(ValueError, match="^selected evidence exceeds max_items scan bound$"):
        plan_context("chat", selected=candidates(), max_items=3, max_bytes=0, **scan_options)
    assert visited == [0, 1, 2, 3]


def test_unicode_offsets_text_and_token_count_are_exact():
    record = Record(Source("archive", "utf8", "rev-2", "assistant"), "\u03b1|\U0001f642e\u0301|\u03c9")
    chosen = select(record, start=2, end=5)
    optional = OptionalEvidence(chosen, priority=1)

    plan = plan_context(
        "chat", selected=[optional], max_items=1, max_bytes=9,
        max_tokens=3, tokenizer=lambda text: len(text),
    )

    expected = Passage(Source("archive", "utf8", "rev-2", "assistant"), 2, 5, "\U0001f642e\u0301")
    assert plan.items[0].passage == expected
    assert asdict(plan.items[0].passage) == {
        "source": {"scope": "archive", "key": "utf8", "revision": "rev-2", "role": "assistant"},
        "start": 2, "end": 5, "text": "\U0001f642e\u0301",
    }
    assert plan.text_bytes == 7
    assert plan.token_count == 3


def test_selected_cross_scope_evidence_keeps_original_source_identity():
    evidence = OptionalEvidence(
        passage("archived", scope="archive", key="old", revision="r7"),
        priority=3,
    )

    plan = plan_context("chat", selected=[evidence], max_items=1, max_bytes=20)

    chosen = plan.items[0].passage
    assert chosen.source.scope == "archive"
    assert chosen.source.key == "old"
    assert chosen.source.revision == "r7"
    assert chosen.start == 0
    assert chosen.end == len("archived")
    assert chosen.text == "archived"


@pytest.mark.parametrize("priority", [True, 1.5, "high"])
def test_priority_must_be_an_integer(priority):
    with pytest.raises(TypeError, match="priority"):
        OptionalEvidence(passage("x"), priority=priority)


def test_token_budget_requires_measured_tokenizer_and_valid_counts():
    with pytest.raises(ValueError, match="requires a tokenizer"):
        plan_context("chat", max_items=0, max_bytes=0, max_tokens=10)
    for result in (True, -1, 1.5):
        with pytest.raises(ValueError, match="nonnegative integer"):
            plan_context(
                "chat", selected=[OptionalEvidence(passage("x"))], max_items=1,
                max_bytes=10, max_tokens=5, tokenizer=lambda _: result,
            )


def test_equal_negative_priorities_keep_first_candidates_and_exact_passages():
    selected = [
        OptionalEvidence(passage("a", key="first", start=7), priority=-4),
        OptionalEvidence(passage("b", key="second", start=3), priority=-4),
        OptionalEvidence(passage("c", key="third", start=9), priority=-4),
    ]
    plan = plan_context(
        "chat", instructions=[passage("R", key="rule")], selected=iter(selected),
        max_items=3, max_bytes=3,
    )

    assert plan.items == (
        ContextItem("instruction", Passage(Source("chat", "rule", "r1", "document"), 0, 1, "R")),
        ContextItem("evidence", Passage(Source("chat", "first", "r1", "document"), 7, 8, "a")),
        ContextItem("evidence", Passage(Source("chat", "second", "r1", "document"), 3, 4, "b")),
    )
    assert [(item.passage, item.reason) for item in plan.omitted] == [
        (Passage(Source("chat", "third", "r1", "document"), 9, 10, "c"), "item_limit"),
    ]
    assert selected[2].passage.text == "c"


def test_omissions_keep_caller_order_instead_of_priority_order():
    plan = plan_context(
        "chat", selected=[
            OptionalEvidence(passage("abc", key="first"), priority=-1),
            OptionalEvidence(passage("abcd", key="second"), priority=10),
            OptionalEvidence(passage("x", key="third")),
        ], max_items=3, max_bytes=2,
    )

    assert plan.items == (
        ContextItem("evidence", Passage(Source("chat", "third", "r1", "document"), 0, 1, "x")),
    )
    assert [(item.passage, item.reason) for item in plan.omitted] == [
        (Passage(Source("chat", "first", "r1", "document"), 0, 3, "abc"), "byte_limit"),
        (Passage(Source("chat", "second", "r1", "document"), 0, 4, "abcd"), "byte_limit"),
    ]


@pytest.mark.parametrize("failure", ["items", "bytes", "tokens", "scope"])
@pytest.mark.parametrize("max_candidates", [None, 5])
def test_required_failure_does_not_consume_optional_evidence(failure, max_candidates):
    def unexpected_selection():
        raise AssertionError("optional evidence was consumed after invalid instructions")
        yield

    limits = {"max_items": 1, "max_bytes": 4}
    rule = passage("rule")
    if failure == "items":
        limits["max_items"] = 0
    elif failure == "bytes":
        limits["max_bytes"] = 3
    elif failure == "tokens":
        limits.update(max_tokens=0, tokenizer=len)
    else:
        rule = passage("rule", scope="archive")

    with pytest.raises(ValueError, match={
        "items": "max_items", "bytes": "max_bytes", "tokens": "max_tokens", "scope": "scope",
    }[failure]):
        plan_context(
            "chat", instructions=[rule], selected=unexpected_selection(),
            max_candidates=max_candidates, **limits,
        )


@pytest.mark.parametrize("max_items", [0, 2])
def test_instruction_generator_stops_at_first_excess_item(max_items):
    visited = []

    def instructions():
        index = 0
        while True:
            visited.append(index)
            yield passage("", key=str(index))
            index += 1

    with pytest.raises(ValueError, match="max_items"):
        plan_context("chat", instructions=instructions(), max_items=max_items, max_bytes=0)
    assert visited == ([0] if max_items == 0 else [0, 1, 2])


def test_duplicate_passages_and_empty_text_each_use_an_item():
    quote = passage("\u00e9", scope="archive", key="quote", start=8)
    empty = passage("", key="empty", start=5)
    plan = plan_context(
        "chat", instructions=[empty], selected=[OptionalEvidence(quote), OptionalEvidence(quote)],
        max_items=3, max_bytes=4,
    )

    expected = Passage(Source("archive", "quote", "r1", "document"), 8, 9, "\u00e9")
    assert plan.items == (
        ContextItem("instruction", Passage(Source("chat", "empty", "r1", "document"), 5, 5, "")),
        ContextItem("evidence", expected), ContextItem("evidence", expected),
    )
    assert plan.text_bytes == 4
    assert plan.token_count is None
    assert plan.omitted == ()


def test_tokenizer_can_measure_without_enforcing_a_token_limit():
    # One model token spans the passage boundary. Adding individual passage
    # counts would incorrectly report two tokens for the returned text.
    counts = {"": 0, "ab": 1, "a": 1, "b": 1}
    plan = plan_context(
        "chat", selected=[OptionalEvidence(passage("a")), OptionalEvidence(passage("b"))],
        max_items=2, max_bytes=2, tokenizer=counts.__getitem__,
    )

    assert [item.passage.text for item in plan.items] == ["a", "b"]
    assert plan.text_bytes == 2
    assert plan.token_count == 1


@pytest.mark.parametrize("result", [True, -1, 1.5])
def test_invalid_tokenizer_result_for_optional_text_is_visible(result):
    with pytest.raises(ValueError, match="tokenizer must return a nonnegative integer"):
        plan_context(
            "chat", selected=[OptionalEvidence(passage("x"))], max_items=1,
            max_bytes=1, max_tokens=10, tokenizer=lambda text: result if text else 0,
        )


def test_tokenizer_exception_propagates_without_a_byte_estimate_fallback():
    def unavailable(text):
        raise LookupError("tokenizer vocabulary unavailable")

    with pytest.raises(LookupError, match="vocabulary unavailable"):
        plan_context("chat", max_items=0, max_bytes=0, tokenizer=unavailable)


@pytest.mark.parametrize("kind", ["instructions", "selected"])
def test_invalid_unicode_is_not_replaced_or_silently_omitted(kind):
    invalid = passage("\ud800")
    inputs = {kind: [invalid] if kind == "instructions" else [OptionalEvidence(invalid)]}
    with pytest.raises(UnicodeEncodeError):
        plan_context("chat", max_items=1, max_bytes=4, **inputs)


@pytest.mark.parametrize("name,value", [
    ("max_items", True), ("max_bytes", -1), ("max_tokens", 1.5),
])
def test_invalid_limits_are_rejected_before_planning(name, value):
    limits = {"max_items": 0, "max_bytes": 0, "tokenizer": len, name: value}
    with pytest.raises(ValueError, match=f"{name} must be a nonnegative integer"):
        plan_context("chat", **limits)


def test_empty_plan_respects_zero_limits():
    plan = plan_context("chat", max_items=0, max_bytes=0, max_tokens=0, tokenizer=len)
    assert plan.items == ()
    assert plan.omitted == ()
    assert plan.text_bytes == 0
    assert plan.token_count == 0


def test_required_question_reserves_bytes_and_composes_with_assemble():
    rule = passage("R", key="rule")
    question = passage("Ask", key="question", role="user")
    old = OptionalEvidence(passage("old", scope="archive", key="old"))

    plan = plan_context(
        "chat", instructions=[rule], selected=[old], messages=[question],
        max_items=3, max_bytes=6,
    )

    assert plan.items == (ContextItem("instruction", rule), ContextItem("message", question))
    assert [(item.evidence, item.reason) for item in plan.omitted] == [(old, "byte_limit")]
    assert plan.text_bytes == 4
    assert plan.items == assemble(
        "chat",
        instructions=(item.passage for item in plan.items if item.kind == "instruction"),
        selected=(item.passage for item in plan.items if item.kind == "evidence"),
        messages=(item.passage for item in plan.items if item.kind == "message"),
        max_items=3, max_bytes=6,
    )


def test_required_groups_keep_order_roles_and_original_records():
    records = [
        Record(Source("chat", "rule", "r2", "user"), "|RS|"),
        Record(Source("chat", "reply", "r3", "assistant"), "|V|"),
        Record(Source("chat", "question", "r4", "user"), "|UW|"),
        Record(Source("archive", "old", "r1", "assistant"), "|ab|"),
    ]
    originals = [asdict(record) for record in records]
    rules = [select(records[0], start=1, end=2), select(records[0], start=2, end=3)]
    messages = [
        select(records[2], start=1, end=2), select(records[1], start=1, end=2),
        select(records[2], start=2, end=3),
    ]
    evidence = [
        OptionalEvidence(select(records[3], start=1, end=2), priority=-1),
        OptionalEvidence(select(records[3], start=2, end=3), priority=8),
    ]
    yielded = (tuple(rules), tuple(evidence), tuple(messages))

    plan = plan_context(
        "chat", instructions=iter(rules), selected=iter(evidence), messages=iter(messages),
        max_items=7, max_bytes=7,
    )

    assert plan.items == (
        ContextItem("instruction", Passage(records[0].source, 1, 2, "R")),
        ContextItem("instruction", Passage(records[0].source, 2, 3, "S")),
        ContextItem("evidence", Passage(records[3].source, 1, 2, "a")),
        ContextItem("evidence", Passage(records[3].source, 2, 3, "b")),
        ContextItem("message", Passage(records[2].source, 1, 2, "U")),
        ContextItem("message", Passage(records[1].source, 1, 2, "V")),
        ContextItem("message", Passage(records[2].source, 2, 3, "W")),
    )
    assert plan.text_bytes == 7
    assert plan.omitted == ()
    assert [asdict(record) for record in records] == originals
    assert (tuple(rules), tuple(evidence), tuple(messages)) == yielded


def test_required_unicode_duplicates_and_empty_messages_fill_shared_capacity():
    rule = passage("R")
    messages = [
        passage("\U0001f642", role="assistant", start=4),
        passage("\u00e9", role="user", start=8),
        passage("\u00e9", role="user", start=8),
        passage("", role="assistant", start=5),
    ]
    optional = OptionalEvidence(passage("", scope="archive"), priority=100)
    plan = plan_context(
        "chat", instructions=[rule], messages=messages, selected=[optional],
        max_items=5, max_bytes=9,
    )

    assert plan.items == (
        ContextItem("instruction", rule),
        ContextItem("message", Passage(Source("chat", "notes", "r1", "assistant"), 4, 5, "\U0001f642")),
        ContextItem("message", Passage(Source("chat", "notes", "r1", "user"), 8, 9, "\u00e9")),
        ContextItem("message", Passage(Source("chat", "notes", "r1", "user"), 8, 9, "\u00e9")),
        ContextItem("message", Passage(Source("chat", "notes", "r1", "assistant"), 5, 5, "")),
    )
    assert plan.text_bytes == 9
    assert [(item.evidence, item.reason) for item in plan.omitted] == [(optional, "item_limit")]


@pytest.fixture
def boundary_tokenizer():
    # An independent tiny vocabulary: adding A between R and Z changes both
    # boundaries, so the three-character text has four tokens.
    return {"": 0, "R": 1, "A": 1, "Z": 1, "RA": 2, "RZ": 2, "AZ": 1, "RAZ": 4}.__getitem__


def test_token_admission_measures_evidence_before_required_messages(boundary_tokenizer):
    optional = OptionalEvidence(passage("A", scope="archive"))
    plan = plan_context(
        "chat", instructions=[passage("R")], selected=[optional], messages=[passage("Z", role="user")],
        max_items=3, max_bytes=3, max_tokens=3, tokenizer=boundary_tokenizer,
    )

    assert [(item.kind, item.passage.text) for item in plan.items] == [
        ("instruction", "R"), ("message", "Z"),
    ]
    assert [(item.evidence, item.reason) for item in plan.omitted] == [(optional, "token_limit")]
    assert plan.token_count == 2
    assert plan.text_bytes == 2


@pytest.mark.parametrize("max_tokens", [None, 1])
def test_token_spans_evidence_message_boundary(boundary_tokenizer, max_tokens):
    plan = plan_context(
        "chat", selected=[OptionalEvidence(passage("A", scope="archive"))],
        messages=[passage("Z", role="assistant")], max_items=2, max_bytes=2,
        max_tokens=max_tokens, tokenizer=boundary_tokenizer,
    )

    assert [(item.kind, item.passage.text) for item in plan.items] == [
        ("evidence", "A"), ("message", "Z"),
    ]
    assert plan.omitted == ()
    assert plan.token_count == 1


def test_measurement_without_token_limit_includes_all_groups(boundary_tokenizer):
    plan = plan_context(
        "chat", instructions=[passage("R")], selected=[OptionalEvidence(passage("A"))],
        messages=[passage("Z")], max_items=3, max_bytes=3, tokenizer=boundary_tokenizer,
    )

    assert [item.passage.text for item in plan.items] == ["R", "A", "Z"]
    assert plan.token_count == 4


@pytest.mark.parametrize("failure,error,match", [
    ("scope", ValueError, "message scope"),
    ("type", TypeError, "Passage"),
    ("unicode", UnicodeEncodeError, "surrogates"),
    ("items", ValueError, "max_items"),
    ("bytes", ValueError, "max_bytes"),
    ("tokens", ValueError, "max_tokens"),
])
@pytest.mark.parametrize("max_candidates", [None, 5])
def test_required_message_failure_precedes_optional_iteration(failure, error, match, max_candidates):
    def unexpected_selection():
        raise AssertionError("optional evidence was consumed after invalid required messages")
        yield

    message = passage("Z", role="user")
    limits = {"max_items": 2, "max_bytes": 2}
    if failure == "scope":
        message = passage("Z", scope="archive")
    elif failure == "type":
        message = "Z"
    elif failure == "unicode":
        message = passage("\ud800")
    elif failure == "items":
        limits["max_items"] = 1
    elif failure == "bytes":
        message = passage("\U0001f642")
        limits["max_bytes"] = 4  # Each group fits alone, but together needs five bytes.
    else:
        limits.update(max_tokens=1, tokenizer=len)  # Each group alone needs one token.

    with pytest.raises(error, match=match):
        plan_context(
            "chat", instructions=[passage("R")], messages=[message],
            selected=unexpected_selection(), max_candidates=max_candidates, **limits,
        )


@pytest.mark.parametrize("max_items,instruction_count", [(0, 0), (1, 1), (3, 1)])
def test_message_generator_stops_at_first_item_beyond_shared_capacity(max_items, instruction_count):
    visited = []

    def messages():
        index = 0
        while True:
            visited.append(index)
            yield passage("", key=str(index), role="user")
            index += 1

    with pytest.raises(ValueError, match="max_items"):
        plan_context(
            "chat", instructions=[passage("")] * instruction_count, messages=messages(),
            max_items=max_items, max_bytes=0,
        )
    assert visited == list(range(max_items - instruction_count + 1))


def test_message_generator_stops_at_shared_byte_overflow():
    visited = []

    def messages():
        for index in range(10):
            visited.append(index)
            yield passage("\U0001f642", key=str(index))

    with pytest.raises(ValueError, match="max_bytes"):
        plan_context("chat", instructions=[passage("R")], messages=messages(), max_items=10, max_bytes=5)
    assert visited == [0, 1]


def test_valid_required_generators_are_snapshotted_once_before_optional_evidence():
    visited = []
    rule = passage("R")
    message = passage("Ask", role="user")

    def instructions():
        visited.append("instruction")
        yield rule

    def messages():
        visited.append("message")
        yield message
        visited.append("messages exhausted")

    def selected():
        assert visited == ["instruction", "message", "messages exhausted"]
        yield OptionalEvidence(passage("old", scope="archive"))

    plan = plan_context(
        "chat", instructions=instructions(), messages=messages(), selected=selected(),
        max_items=3, max_bytes=7,
    )
    assert visited == ["instruction", "message", "messages exhausted"]
    assert [item.passage.text for item in plan.items] == ["R", "old", "Ask"]
    assert plan.text_bytes == 7


def test_larger_pool_ranks_all_candidates_without_expanding_shared_output_capacity():
    plan = plan_context(
        "chat", instructions=[passage("R", key="rule")],
        messages=[passage("Q", key="question", role="user")],
        selected=[
            OptionalEvidence(passage(text, key=text), priority=priority)
            for text, priority in zip("abcde", (1, 9, 3, 9, 2))
        ], max_items=3, max_candidates=5, max_bytes=100,
    )

    assert [(item.kind, item.passage.text) for item in plan.items] == [
        ("instruction", "R"), ("evidence", "b"), ("message", "Q"),
    ]
    assert [(item.passage.text, item.reason) for item in plan.omitted] == [
        ("a", "item_limit"), ("c", "item_limit"), ("d", "item_limit"), ("e", "item_limit"),
    ]
    assert plan.text_bytes == 3


def test_larger_pool_admitted_candidates_keep_caller_order_instead_of_priority_order():
    plan = plan_context(
        "chat", selected=[
            OptionalEvidence(passage("a"), priority=3),
            OptionalEvidence(passage("b"), priority=9),
            OptionalEvidence(passage("c"), priority=1),
        ], max_items=2, max_candidates=3, max_bytes=100,
    )

    assert [item.passage.text for item in plan.items] == ["a", "b"]
    assert [(item.passage.text, item.reason) for item in plan.omitted] == [("c", "item_limit")]


@pytest.mark.parametrize("value", [-1, True, False, 1.5, "5", []])
def test_invalid_candidate_limit_fails_before_opening_any_iterator(value):
    class Unopened:
        def __iter__(self):
            pytest.fail("invalid max_candidates opened an input iterator")

    with pytest.raises(ValueError, match="^max_candidates must be a nonnegative integer$"):
        plan_context(
            "chat", instructions=Unopened(), selected=Unopened(), messages=Unopened(),
            max_items=3, max_bytes=100, max_candidates=value,
        )


@pytest.mark.parametrize("max_candidates", [0, 2, 5])
def test_explicit_candidate_scan_stops_after_one_excess_value_without_a_partial_plan(max_candidates):
    visited = []

    def candidates():
        for index in range(max_candidates + 1):
            visited.append(index)
            yield OptionalEvidence(passage("", key=str(index)))
        pytest.fail("scan requested a sentinel after the first excess candidate")

    published = []
    with pytest.raises(ValueError, match="^selected evidence exceeds max_candidates scan bound$"):
        published.append(plan_context(
            "chat", selected=candidates(), max_items=1, max_candidates=max_candidates, max_bytes=0,
        ))
    assert visited == list(range(max_candidates + 1))
    assert published == []


@pytest.mark.parametrize("max_candidates", [0, 2])
def test_exact_candidate_pool_succeeds_even_with_a_smaller_scan_limit_than_output(max_candidates):
    visited = []

    def candidates():
        for index in range(max_candidates):
            visited.append(index)
            yield OptionalEvidence(passage("x"))
        visited.append("exhausted")

    plan = plan_context(
        "chat", instructions=[passage("R")], messages=[passage("Q", role="user")],
        selected=candidates(), max_items=4, max_candidates=max_candidates, max_bytes=4,
    )
    assert visited == [*range(max_candidates), "exhausted"]
    assert [item.passage.text for item in plan.items] == ["R", *(["x"] * max_candidates), "Q"]
    assert plan.omitted == ()


@pytest.mark.parametrize("max_items,max_candidates", [(0, 0), (0, 5), (2, 0)])
def test_empty_pool_with_zero_limits_and_optional_capacity(max_items, max_candidates):
    plan = plan_context(
        "chat", selected=iter(()), max_items=max_items, max_candidates=max_candidates,
        max_bytes=0, max_tokens=0, tokenizer=len,
    )
    assert plan.items == ()
    assert plan.omitted == ()
    assert plan.text_bytes == 0
    assert plan.token_count == 0


@pytest.mark.parametrize("required_groups", [False, True])
def test_full_output_still_scans_and_reports_every_candidate(required_groups):
    visited = []

    def candidates():
        for text in "abcde":
            visited.append(text)
            yield OptionalEvidence(passage(text))
        visited.append("exhausted")

    plan = plan_context(
        "chat", instructions=[passage("R")] if required_groups else (),
        messages=[passage("Q", role="user")] if required_groups else (),
        selected=candidates(), max_items=2 if required_groups else 0,
        max_candidates=5, max_bytes=2 if required_groups else 0,
    )
    assert visited == ["a", "b", "c", "d", "e", "exhausted"]
    assert [item.passage.text for item in plan.items] == (["R", "Q"] if required_groups else [])
    assert [(item.passage.text, item.reason) for item in plan.omitted] == [
        ("a", "item_limit"), ("b", "item_limit"), ("c", "item_limit"),
        ("d", "item_limit"), ("e", "item_limit"),
    ]


def test_larger_pool_counts_duplicate_and_empty_occurrences_separately():
    quote = OptionalEvidence(passage("\u00e9", scope="archive", start=8))
    empty = OptionalEvidence(passage("", start=5))
    plan = plan_context(
        "chat", selected=iter((quote, quote, empty, empty)),
        max_items=3, max_candidates=4, max_bytes=4,
    )

    assert plan.items == (
        ContextItem("evidence", Passage(Source("archive", "notes", "r1", "document"), 8, 9, "\u00e9")),
        ContextItem("evidence", Passage(Source("archive", "notes", "r1", "document"), 8, 9, "\u00e9")),
        ContextItem("evidence", Passage(Source("chat", "notes", "r1", "document"), 5, 5, "")),
    )
    assert [(item.evidence, item.reason) for item in plan.omitted] == [(empty, "item_limit")]
    assert plan.text_bytes == 4


@pytest.mark.parametrize("invalid_source", [False, True])
def test_candidate_iterator_failure_is_preserved_without_a_partial_plan(invalid_source):
    failure = RuntimeError("candidate source failed")

    def candidates():
        yield OptionalEvidence(passage("a"))
        yield OptionalEvidence(passage("b", key="bad\ud800" if invalid_source else "notes"))
        raise failure

    published = []
    with pytest.raises(RuntimeError) as caught:
        published.append(plan_context(
            "chat", selected=candidates(), max_items=1, max_candidates=5, max_bytes=100,
        ))
    assert caught.value is failure
    assert published == []


def test_larger_pool_byte_token_and_item_limits_compose_with_real_request_preparation():
    rule = passage("R", key="policy", revision="r2", start=2, role="user")
    question = passage("Z", key="question", revision="r3", start=7, role="user")
    selected = [
        OptionalEvidence(passage("\U0001f642" * 100_000, key="too-wide"), priority=10),
        OptionalEvidence(passage("A", key="too-many-tokens"), priority=9),
        OptionalEvidence(passage("b", scope="archive", key="earlier", start=5), priority=2),
        OptionalEvidence(passage("\u00e9", scope="archive", key="later", start=8), priority=8),
        OptionalEvidence(passage("oversized", key="no-slot"), priority=1),
        OptionalEvidence(passage("", key="empty"), priority=0),
    ]
    before = [asdict(value) for value in (rule, question, *selected)]
    measured = []

    def tokenizer(text):
        # Independent combined counts: A breaks adjacent boundaries, while
        # the token for e-acute spans the boundary with the question Z.
        measured.append(text)
        return {"RZ": 2, "RAZ": 4, "R\u00e9Z": 2, "Rb\u00e9Z": 3}[text]

    plan = plan_context(
        "chat", instructions=[rule], selected=iter(selected), messages=[question],
        max_items=4, max_candidates=6, max_bytes=5, max_tokens=3, tokenizer=tokenizer,
    )

    assert [(item.kind, item.passage.text) for item in plan.items] == [
        ("instruction", "R"), ("evidence", "b"), ("evidence", "\u00e9"), ("message", "Z"),
    ]
    assert [(item.passage.source.key, item.reason) for item in plan.omitted] == [
        ("too-wide", "byte_limit"), ("too-many-tokens", "token_limit"),
        ("no-slot", "item_limit"), ("empty", "item_limit"),
    ]
    assert measured == ["RZ", "RAZ", "R\u00e9Z", "Rb\u00e9Z", "Rb\u00e9Z"]
    assert plan.text_bytes == 5
    assert plan.token_count == 3

    prepared = prepare_context_request(
        "chat", plan.items, model="example-model", max_items=4, max_bytes=2000,
    )
    earlier = ('{"kind":"evidence","source":{"scope":"archive","key":"earlier",'
               '"revision":"r1","role":"document"},"start":5,"end":6,"text":"b"}')
    later = ('{"kind":"evidence","source":{"scope":"archive","key":"later",'
             '"revision":"r1","role":"document"},"start":8,"end":9,"text":"\u00e9"}')
    assert prepared.payload == {
        "model": "example-model", "instructions": "R", "input": [
            {"role": "user", "content": [{"type": "input_text", "text": earlier}]},
            {"role": "user", "content": [{"type": "input_text", "text": later}]},
            {"role": "user", "content": [{"type": "input_text", "text": "Z"}]},
        ],
    }
    assert prepared.provenance == (
        RequestProvenance(0, "instruction", Source("chat", "policy", "r2", "user"),
                          2, 3, ("instructions",), 0, 1),
        RequestProvenance(1, "evidence", Source("archive", "earlier", "r1", "document"),
                          5, 6, ("input", 0, "content", 0, "text"), 0, len(earlier)),
        RequestProvenance(2, "evidence", Source("archive", "later", "r1", "document"),
                          8, 9, ("input", 1, "content", 0, "text"), 0, len(later)),
        RequestProvenance(3, "message", Source("chat", "question", "r3", "user"),
                          7, 8, ("input", 2, "content", 0, "text"), 0, 1),
    )
    assert [asdict(value) for value in (rule, question, *selected)] == before


def test_request_budget_omits_long_source_and_continues_ranking_whole_passages():
    rule = passage("R", key="policy", role="user")
    question = passage("Q", key="question", role="user")
    small = OptionalEvidence(passage("s", scope="archive", key="small", start=7), priority=1)
    large = OptionalEvidence(passage("x", scope="archive", key="k" * 1000), priority=9)
    later = OptionalEvidence(passage("y", key="z" * 1000), priority=10)
    plan = plan_context(
        "chat", instructions=[rule], messages=[question], selected=[small, large, later],
        max_items=5, max_bytes=5, max_tokens=5, tokenizer=len,
        model="example-model", max_request_bytes=512,
    )
    assert plan.items == (
        ContextItem("instruction", rule), ContextItem("evidence", small.passage),
        ContextItem("message", question),
    )
    assert plan.omitted == (
        OmittedEvidence(large, "request_byte_limit"),
        OmittedEvidence(later, "request_byte_limit"),
    )
    assert (plan.text_bytes, plan.token_count) == (3, 3)
    prepared = prepare_context_request(
        "chat", plan.items, model="example-model", max_items=5, max_bytes=512,
    )
    envelope = ('{"kind":"evidence","source":{"scope":"archive","key":"small",'
                '"revision":"r1","role":"document"},"start":7,"end":8,"text":"s"}')
    assert prepared.payload == {
        "model": "example-model", "instructions": "R", "input": [
            {"role": "user", "content": [{"type": "input_text", "text": envelope}]},
            {"role": "user", "content": [{"type": "input_text", "text": "Q"}]},
        ],
    }
    assert [entry.source for entry in prepared.provenance] == [
        rule.source, small.passage.source, question.source,
    ]
    assert len(json.dumps(prepared.payload, ensure_ascii=False, allow_nan=False,
                          separators=(",", ":")).encode("utf-8", errors="strict")) <= 512
    # Omitting the opt-in pair preserves provider-independent text planning.
    ordinary = plan_context(
        "chat", instructions=[rule], messages=[question], selected=[small, large, later],
        max_items=5, max_bytes=5,
    )
    assert ordinary.omitted == ()
    assert [item.passage for item in ordinary.items] == [rule, small.passage, large.passage,
                                                       later.passage, question]


@pytest.mark.parametrize("repeated", [False, True])
def test_request_budget_exact_bytes_include_nested_escaping_and_empty_occurrences(repeated):
    rule = passage('R"\\\n\U0001f642', key="policy", role="user")
    empty_rule = passage("", key="empty-rule", role="user")
    question = passage('Q\t\U0001f680', key="question", role="assistant")
    quote = passage('"\\\n\t\b\f\r\x00\x1f\U0001f642', scope='arc"\\\n\U0001f680',
                    key='key"\\\t', revision='rev\x00', role='system"', start=17)
    empty = passage("", scope="archive", key="empty", start=9)
    candidates = ([OptionalEvidence(empty, 1), OptionalEvidence(quote, 9),
                   OptionalEvidence(quote, 5)] if repeated else [OptionalEvidence(quote, 9)])
    expected_evidence = [empty, quote, quote] if repeated else [quote]
    envelopes = [json.dumps({
        "kind": "evidence", "source": asdict(value.source),
        "start": value.start, "end": value.end, "text": value.text,
    }, ensure_ascii=False, allow_nan=False, separators=(",", ":")) for value in expected_evidence]
    expected = {
        "model": 'model"\\\n\U0001f680', "instructions": rule.text + "\n\n\n\n" + rule.text,
        "input": [
            *[{"role": "user", "content": [{"type": "input_text", "text": text}]}
              for text in envelopes],
            {"role": "assistant", "content": [{"type": "input_text", "text": question.text}]},
            {"role": "user", "content": [{"type": "input_text", "text": ""}]},
        ],
    }
    wire = json.dumps(expected, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode("utf-8", errors="strict")
    empty_message = passage("", key="empty-message", role="user")
    options = dict(
        instructions=[rule, empty_rule, rule], messages=[question, empty_message],
        selected=candidates, max_items=8, max_bytes=1000, max_tokens=1000, tokenizer=len,
        model=expected["model"],
    )
    plan = plan_context("chat", **options, max_request_bytes=len(wire))
    assert plan.items == tuple(
        [ContextItem("instruction", value) for value in (rule, empty_rule, rule)]
        + [ContextItem("evidence", value) for value in expected_evidence]
        + [ContextItem("message", value) for value in (question, empty_message)]
    )
    assert plan.omitted == ()
    concatenated = rule.text * 2 + quote.text * (2 if repeated else 1) + question.text
    assert plan.token_count == len(concatenated)  # No instruction separators in token text.
    assert plan.text_bytes == len(concatenated.encode("utf-8"))
    prepared = prepare_context_request(
        "chat", plan.items, model=expected["model"], max_items=8, max_bytes=len(wire),
    )
    assert prepared.payload == expected
    assert json.dumps(prepared.payload, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode("utf-8", errors="strict") == wire
    assert [entry.source for entry in prepared.provenance] == [
        value.passage.source for value in plan.items
    ]
    smaller = plan_context("chat", **options, max_request_bytes=len(wire) - 1)
    assert smaller.omitted == (OmittedEvidence(candidates[0], "request_byte_limit"),)
    assert smaller.items == tuple(item for index, item in enumerate(plan.items) if index != 3)
    smaller_payload = prepare_context_request(
        "chat", smaller.items, model=expected["model"], max_items=8, max_bytes=len(wire) - 1,
    ).payload
    assert len(json.dumps(smaller_payload, ensure_ascii=False, allow_nan=False,
                          separators=(",", ":")).encode("utf-8", errors="strict")) < len(wire)


def test_complete_required_request_reserves_exact_bytes_before_optional_iteration():
    rule = passage('R"\n\U0001f642', role="user")
    question = passage('Q\\\t', role="user")
    expected = {"model": "m", "instructions": rule.text, "input": [
        {"role": "user", "content": [{"type": "input_text", "text": question.text}]},
    ]}
    size = len(json.dumps(expected, ensure_ascii=False, allow_nan=False,
                          separators=(",", ":")).encode("utf-8", errors="strict"))

    class Unopened:
        def __iter__(self):
            pytest.fail("required overflow opened optional evidence")

    options = dict(instructions=[rule], messages=[question], max_items=3, max_bytes=100,
                   model="m")
    with pytest.raises(ValueError, match="^request exceeds max_bytes$"):
        plan_context("chat", **options, selected=Unopened(), max_request_bytes=size - 1)
    exact = plan_context("chat", **options, max_request_bytes=size)
    assert exact.items == (ContextItem("instruction", rule), ContextItem("message", question))
    assert prepare_context_request(
        "chat", exact.items, model="m", max_items=3, max_bytes=size,
    ).payload == expected


def test_request_budget_counts_empty_framing_and_preserves_default_scan_bound():
    expected = {"model": "m", "instructions": "", "input": []}
    size = len(json.dumps(expected, ensure_ascii=False, allow_nan=False,
                          separators=(",", ":")).encode("utf-8", errors="strict"))

    class Unopened:
        def __iter__(self):
            pytest.fail("empty request overflow opened caller input")

    for allowance in (0, size - 1):
        with pytest.raises(ValueError, match="^request exceeds max_bytes$"):
            plan_context(
                "chat", instructions=Unopened(), messages=Unopened(), selected=Unopened(),
                max_items=0, max_bytes=0, model="m", max_request_bytes=allowance,
            )
    exact = plan_context("chat", max_items=0, max_bytes=0, model="m", max_request_bytes=size)
    assert exact == ContextPlan((), (), 0, None)
    assert prepare_context_request(
        "chat", exact.items, model="m", max_items=0, max_bytes=size,
    ).payload == expected
    with pytest.raises(ValueError, match="^selected evidence exceeds max_items scan bound$"):
        plan_context(
            "chat", selected=[OptionalEvidence(passage(""))], max_items=0, max_bytes=0,
            model="m", max_request_bytes=512,
        )


@pytest.mark.parametrize("configuration", [
    {"model": "m"}, {"max_request_bytes": 512},
    {"model": "m", "max_request_bytes": -1},
    {"model": "m", "max_request_bytes": True},
    {"model": "m", "max_request_bytes": 1.5},
    {"model": "m", "max_request_bytes": float("inf")},
    {"model": "m", "max_request_bytes": float("nan")},
    {"model": "", "max_request_bytes": 512},
    {"model": 3, "max_request_bytes": 512},
    {"model": "m\ud800", "max_request_bytes": 512},
])
def test_invalid_request_budget_configuration_does_not_open_caller_iterators(configuration):
    class Unopened:
        def __iter__(self):
            pytest.fail("invalid request configuration opened caller input")

    with pytest.raises(ValueError):
        plan_context("chat", instructions=Unopened(), selected=Unopened(), messages=Unopened(),
                     max_items=3, max_bytes=100, **configuration)


def test_request_budget_retains_item_byte_token_precedence():
    candidates = [
        OptionalEvidence(passage("s", key="small"), 1),
        OptionalEvidence(passage("b" * 10, key="k" * 1000), 9),
        OptionalEvidence(passage("T", key="k" * 1000), 8),
        OptionalEvidence(passage("W", key="k" * 1000), 7),
        OptionalEvidence(passage("i", key="item"), 0),
    ]
    plan = plan_context(
        "chat", selected=candidates, max_items=1, max_candidates=5, max_bytes=5,
        max_tokens=1, tokenizer=lambda text: 2 if "T" in text else len(text),
        model="m", max_request_bytes=512,
    )
    assert plan.items == (ContextItem("evidence", candidates[0].passage),)
    assert plan.omitted == tuple(OmittedEvidence(candidate, reason) for candidate, reason in zip(
        candidates[1:], ("byte_limit", "token_limit", "request_byte_limit", "item_limit"),
    ))


@pytest.mark.parametrize("failure", ["source", "body", "role"])
def test_request_budget_does_not_swallow_malformed_context(failure):
    options = dict(selected=[OptionalEvidence(passage("x", key="k" * 1000))])
    error, match = ValueError, "source key must contain only Unicode scalar values"
    if failure == "source":
        options["selected"] = [OptionalEvidence(passage("x", key="k\ud800"))]
    elif failure == "body":
        options["selected"] = [OptionalEvidence(passage("x\ud800"))]
        error, match = UnicodeEncodeError, "surrogates not allowed"
    else:
        options["messages"] = [passage("Q", role="system")]
        match = "conversation role must be"
    with pytest.raises(error, match=match):
        plan_context("chat", **options, max_items=3, max_bytes=100,
                     model="m", max_request_bytes=512)


@pytest.mark.parametrize("boundary", ["text", "messages", "input"])
def test_request_budget_preserves_real_builder_safety_failures(boundary):
    if boundary == "text":
        required = []
        candidate = passage("x", key="k" * (MAX_TEXT_BYTES + 1))
        limit, match = 512, f"text exceeds {MAX_TEXT_BYTES} UTF-8 bytes"
    elif boundary == "messages":
        required = [passage("", role="user")] * MAX_MESSAGES
        candidate = passage("")
        limit, match = 2_000_000, "input exceeds max_messages"
    else:
        required = [passage("q" * 250_000, role="user")] * 3
        candidate = passage("x" * 250_000)
        assert sum(len(value.text) for value in required) + len(candidate.text) == MAX_INPUT_BYTES
        limit, match = 2_000_000, "input exceeds max_bytes"
    with pytest.raises(ValueError, match=f"^{match}$"):
        plan_context(
            "chat", messages=required, selected=[OptionalEvidence(candidate)],
            max_items=MAX_MESSAGES + 1, max_bytes=2_000_000,
            model="m", max_request_bytes=limit,
        )


def framed_character_counter(payload):
    """Test protocol: 7 request units, literal text, 5 per framed message.

    Model spelling selects the protocol but is not charged. This intentionally
    counts envelope characters, not passage text or serialized UTF-8 bytes.
    """
    assert set(payload) == {"model", "instructions", "input"}
    return 7 + len(payload["instructions"]) + sum(
        5 + sum(len(part["text"]) for part in message["content"])
        for message in payload["input"]
    )


def test_request_tokens_omit_long_metadata_and_continue_to_literal_exact_fit():
    rule = passage("R", key="policy", role="user", start=2)
    question = passage("Q", key="question", role="user", start=7)
    long = OptionalEvidence(passage("x", scope="archive", key="k" * 1000), 9)
    small = OptionalEvidence(passage("s", scope="archive", key="small", role="system", start=8), 1)
    options = dict(
        instructions=[rule], messages=[question], selected=[long, small],
        max_items=4, max_bytes=4, max_tokens=4, tokenizer=len,
    )
    ordinary = plan_context("chat", **options)
    assert ordinary.omitted == ()
    assert ordinary.token_count == 4
    seen = []

    def counter(payload):
        seen.append(deepcopy(payload))
        return framed_character_counter(payload)

    plan = plan_context(
        "chat", **options, model="m", max_request_bytes=4096,
        request_token_counter=counter, max_request_tokens=142,
    )
    assert plan.items == (
        ContextItem("instruction", rule), ContextItem("evidence", small.passage),
        ContextItem("message", question),
    )
    assert plan.omitted == (OmittedEvidence(long, "request_token_limit"),)
    assert (plan.text_bytes, plan.token_count, plan.request_token_count) == (3, 3, 142)
    envelope = ('{"kind":"evidence","source":{"scope":"archive","key":"small",'
                '"revision":"r1","role":"system"},"start":8,"end":9,"text":"s"}')
    expected = {"model": "m", "instructions": "R", "input": [
        {"role": "user", "content": [{"type": "input_text", "text": envelope}]},
        {"role": "user", "content": [{"type": "input_text", "text": "Q"}]},
    ]}
    assert len(envelope) == 123
    assert framed_character_counter(expected) == 142  # 7 + 1 + (5 + 123) + (5 + 1).
    prepared = prepare_context_request("chat", plan.items, model="m", max_items=4, max_bytes=4096)
    assert prepared.payload == expected == seen[-1]
    assert seen[:2] == [
        {"model": "m", "instructions": "", "input": []},
        {"model": "m", "instructions": "R", "input": [
            {"role": "user", "content": [{"type": "input_text", "text": "Q"}]},
        ]},
    ]
    assert len(seen) == 4
    assert prepared.provenance == (
        RequestProvenance(0, "instruction", Source("chat", "policy", "r1", "user"),
                          2, 3, ("instructions",), 0, 1),
        RequestProvenance(1, "evidence", Source("archive", "small", "r1", "system"),
                          8, 9, ("input", 0, "content", 0, "text"), 0, 123),
        RequestProvenance(2, "message", Source("chat", "question", "r1", "user"),
                          7, 8, ("input", 1, "content", 0, "text"), 0, 1),
    )
    overflow = plan_context(
        "chat", **options, model="m", max_request_bytes=4096,
        request_token_counter=framed_character_counter, max_request_tokens=141,
    )
    assert overflow.items == (ContextItem("instruction", rule), ContextItem("message", question))
    assert overflow.omitted == (
        OmittedEvidence(long, "request_token_limit"), OmittedEvidence(small, "request_token_limit"),
    )
    assert overflow.request_token_count == 14


def test_request_token_composition_preserves_unicode_escapes_empty_occurrences_and_caller_order():
    rule = passage("R", key="rule", role="user", start=2)
    empty_rule = passage("", key="empty-rule", role="user", start=3)
    quote = passage('\u00e9"\\\n\U0001f642', scope="arc", key='\u00e9"\\', revision="r2",
                    role="assistant", start=17)
    empty = passage("", scope="archive", key="empty", start=9)
    question = passage("Q\U0001f642", key="question", role="user", start=5)
    reply = passage("", key="reply", role="assistant", start=4)
    options = dict(
        instructions=[rule, empty_rule], messages=[question, reply],
        selected=[OptionalEvidence(empty, 1), OptionalEvidence(quote, 9)],
        max_items=6, max_bytes=15, tokenizer=len, model="m", max_request_bytes=4096,
        request_token_counter=framed_character_counter,
    )
    plan = plan_context("chat", **options, max_request_tokens=287)
    empty_envelope = ('{"kind":"evidence","source":{"scope":"archive","key":"empty",'
                      '"revision":"r1","role":"document"},"start":9,"end":9,"text":""}')
    quote_envelope = ('{"kind":"evidence","source":{"scope":"arc","key":"\u00e9\\"\\\\",'
                      '"revision":"r2","role":"assistant"},"start":17,"end":22,'
                      '"text":"\u00e9\\"\\\\\\n\U0001f642"}')
    expected = {"model": "m", "instructions": "R\n\n", "input": [
        {"role": "user", "content": [{"type": "input_text", "text": empty_envelope}]},
        {"role": "user", "content": [{"type": "input_text", "text": quote_envelope}]},
        {"role": "user", "content": [{"type": "input_text", "text": "Q\U0001f642"}]},
        {"role": "assistant", "content": [{"type": "input_text", "text": ""}]},
    ]}
    assert (len(empty_envelope), len(quote_envelope)) == (124, 131)
    assert framed_character_counter(expected) == 287  # 7 + 3 + 4*5 + 124 + 131 + 2.
    assert (plan.text_bytes, plan.token_count, plan.request_token_count) == (15, 8, 287)
    assert plan.omitted == ()
    prepared = prepare_context_request("chat", plan.items, model="m", max_items=6, max_bytes=4096)
    assert prepared.payload == expected
    assert prepared.provenance == (
        RequestProvenance(0, "instruction", Source("chat", "rule", "r1", "user"),
                          2, 3, ("instructions",), 0, 1),
        RequestProvenance(1, "instruction", Source("chat", "empty-rule", "r1", "user"),
                          3, 3, ("instructions",), 3, 3),
        RequestProvenance(2, "evidence", Source("archive", "empty", "r1", "document"),
                          9, 9, ("input", 0, "content", 0, "text"), 0, 124),
        RequestProvenance(3, "evidence", Source("arc", '\u00e9"\\', "r2", "assistant"),
                          17, 22, ("input", 1, "content", 0, "text"), 0, 131),
        RequestProvenance(4, "message", Source("chat", "question", "r1", "user"),
                          5, 7, ("input", 2, "content", 0, "text"), 0, 2),
        RequestProvenance(5, "message", Source("chat", "reply", "r1", "assistant"),
                          4, 4, ("input", 3, "content", 0, "text"), 0, 0),
    )
    overflow = plan_context("chat", **options, max_request_tokens=286)
    assert overflow.omitted == (OmittedEvidence(options["selected"][0], "request_token_limit"),)
    assert overflow.items == tuple(item for index, item in enumerate(plan.items) if index != 2)
    assert overflow.request_token_count == 158  # 7 + 3 + 3*5 + 131 + 2.


def test_request_token_required_overflow_does_not_open_optional_evidence():
    class Unopened:
        def __iter__(self):
            pytest.fail("required request overflow opened optional evidence")

    rule = passage("R", role="user")
    empty = passage("", role="user")
    question = passage("Q", role="user")
    seen = []

    def counter(payload):
        seen.append(deepcopy(payload))
        return framed_character_counter(payload)

    options = dict(
        instructions=[rule, empty], messages=[question], max_items=4, max_bytes=2,
        model="m", max_request_bytes=512, request_token_counter=counter,
    )
    with pytest.raises(ValueError, match="^required request exceeds max_request_tokens$"):
        plan_context("chat", **options, selected=Unopened(), max_request_tokens=15)
    assert seen == [
        {"model": "m", "instructions": "", "input": []},
        {"model": "m", "instructions": "R\n\n", "input": [
            {"role": "user", "content": [{"type": "input_text", "text": "Q"}]},
        ]},
    ]
    exact = plan_context("chat", **options, max_request_tokens=16)
    assert exact.request_token_count == 16
    assert exact.items == (
        ContextItem("instruction", rule), ContextItem("instruction", empty),
        ContextItem("message", question),
    )


def test_request_token_empty_framing_overflow_precedes_all_caller_inputs():
    class Unopened:
        def __iter__(self):
            pytest.fail("empty framing overflow opened caller input")

    with pytest.raises(ValueError, match="^empty request exceeds max_request_tokens$"):
        plan_context(
            "chat", instructions=Unopened(), messages=Unopened(), selected=Unopened(),
            max_items=0, max_bytes=0, model="m", max_request_bytes=512,
            request_token_counter=framed_character_counter, max_request_tokens=6,
        )
    for allowance in (7, None):
        plan = plan_context(
            "chat", max_items=0, max_bytes=0, model="m", max_request_bytes=512,
            request_token_counter=framed_character_counter, max_request_tokens=allowance,
        )
        assert plan == ContextPlan((), (), 0, None, 7)


def test_request_token_checks_follow_item_text_token_and_wire_checks():
    candidates = [
        OptionalEvidence(passage("s", key="small"), 1),
        OptionalEvidence(passage("b" * 10), 9),
        OptionalEvidence(passage("T"), 8),
        OptionalEvidence(passage("W", key="k" * 1000), 7),
        OptionalEvidence(passage("N", key="k" * 100), 6),
        OptionalEvidence(passage("i"), 0),
    ]
    seen = []

    def counter(payload):
        seen.append(deepcopy(payload))
        return framed_character_counter(payload)

    plan = plan_context(
        "chat", selected=candidates, max_items=1, max_candidates=6, max_bytes=5,
        max_tokens=1, tokenizer=lambda text: 2 if "T" in text else len(text),
        model="m", max_request_bytes=512, request_token_counter=counter, max_request_tokens=150,
    )
    assert plan.omitted == tuple(OmittedEvidence(candidate, reason) for candidate, reason in zip(
        candidates[1:], ("byte_limit", "token_limit", "request_byte_limit",
                         "request_token_limit", "item_limit"),
    ))
    assert plan.items == (ContextItem("evidence", candidates[0].passage),)
    assert plan.request_token_count == 134  # 7 + 5 + 122-character chat/document envelope.
    assert len(seen) == 3
    assert [json.loads(payload["input"][0]["content"][0]["text"])["text"]
            for payload in seen[1:]] == ["N", "s"]


def test_request_counter_measures_prospective_caller_order_with_order_sensitive_framing():
    seen = []

    def counter(payload):
        texts = [json.loads(message["content"][0]["text"])["text"]
                 for message in payload["input"]]
        seen.append(texts)
        return 999 if texts == ["b", "a"] else framed_character_counter(payload)

    first = OptionalEvidence(passage("a", key="a"), 1)
    second = OptionalEvidence(passage("b", key="b"), 9)
    plan = plan_context(
        "chat", selected=[first, second], max_items=2, max_bytes=2, model="m",
        max_request_bytes=4096, request_token_counter=counter, max_request_tokens=253,
    )
    assert seen == [[], ["b"], ["a", "b"]]
    assert plan.omitted == ()
    assert plan.items == (ContextItem("evidence", first.passage), ContextItem("evidence", second.passage))
    assert plan.request_token_count == 253  # 7 + 2*(5 + 118).


def test_request_counter_configuration_and_deferred_definitions_fail_before_iteration():
    class Unopened:
        def __iter__(self):
            pytest.fail("invalid counter configuration opened caller input")

    entered = []

    async def coroutine(payload):
        entered.append("coroutine")

    def generator(payload):
        entered.append("generator")
        yield 1

    async def async_generator(payload):
        entered.append("async_generator")
        yield 1

    class AsyncCounter:
        async def __call__(self, payload):
            entered.append("async instance")

    valid = dict(model="m", max_request_bytes=512, request_token_counter=framed_character_counter)
    invalid = [
        {"max_request_tokens": 10},
        {"request_token_counter": framed_character_counter},
        {"request_token_counter": framed_character_counter, "model": "m"},
        {"request_token_counter": framed_character_counter, "max_request_bytes": 512},
        {**valid, "max_request_tokens": True},
        {**valid, "max_request_tokens": -1},
        {**valid, "max_request_tokens": 1.5},
        {**valid, "request_token_counter": 3},
    ]
    for counter in (coroutine, generator, async_generator, AsyncCounter(), partial(coroutine)):
        invalid.append({**valid, "request_token_counter": counter})
    for options in invalid:
        with pytest.raises((TypeError, ValueError)):
            plan_context(
                "chat", instructions=Unopened(), messages=Unopened(), selected=Unopened(),
                max_items=3, max_bytes=100, **options,
            )
    assert entered == []


@pytest.fixture(params=("coroutine", "generator", "async_generator"))
def deferred_request_counter(request):
    entered = []

    async def coroutine(*args, **kwargs):
        entered.append("coroutine")
        return 1

    def generator(*args, **kwargs):
        entered.append("generator")
        yield 1

    async def async_generator(*args, **kwargs):
        entered.append("async_generator")
        yield 1

    return {"coroutine": coroutine, "generator": generator,
            "async_generator": async_generator}[request.param], entered


def test_synchronous_partial_override_fits_framed_context_with_original_provenance(
    deferred_request_counter, recwarn,
):
    deferred, entered = deferred_request_counter
    seen = []

    class Counter(partial):
        def __call__(self, payload):
            seen.append(deepcopy(payload))
            return framed_character_counter(payload)

    class InheritedCounter(Counter):
        pass

    rule = passage("Use Python 3.14", key="policy", revision="r2", role="user", start=4)
    quote = passage("Use Python 3.13", scope="archive", key="policy", role="user", start=9)
    question = passage("Which Python version?", key="question", role="user", start=2)
    historical = OptionalEvidence(quote, 9)
    envelope = ('{"kind":"evidence","source":{"scope":"archive","key":"policy",'
                '"revision":"r1","role":"user"},"start":9,"end":24,'
                '"text":"Use Python 3.13"}')
    required_payload = {"model": "m", "instructions": "Use Python 3.14", "input": [
        {"role": "user", "content": [{"type": "input_text", "text": "Which Python version?"}]},
    ]}
    expected = {"model": "m", "instructions": "Use Python 3.14", "input": [
        {"role": "user", "content": [{"type": "input_text", "text": envelope}]},
        *required_payload["input"],
    ]}
    assert len(envelope) == 137
    assert framed_character_counter(expected) == 190  # 7 + 15 + (5 + 137) + (5 + 21).
    expected_provenance = (
        RequestProvenance(0, "instruction", Source("chat", "policy", "r2", "user"),
                          4, 19, ("instructions",), 0, 15),
        RequestProvenance(1, "evidence", Source("archive", "policy", "r1", "user"),
                          9, 24, ("input", 0, "content", 0, "text"), 0, 137),
        RequestProvenance(2, "message", Source("chat", "question", "r1", "user"),
                          2, 23, ("input", 1, "content", 0, "text"), 0, 21),
    )
    for counter_type in (Counter, InheritedCounter):
        effective = counter_type(deferred)
        # Keep ordinary partial construction from flattening away the instance.
        effective.measurements = seen
        for counter in (effective, partial(effective)):
            seen.clear()
            options = dict(
                instructions=[rule], selected=[historical], messages=[question],
                max_items=3, max_bytes=51, model="m", max_request_bytes=4096,
                request_token_counter=counter,
            )
            plan = plan_context("chat", **options, max_request_tokens=190)
            assert plan.items == (ContextItem("instruction", rule), ContextItem("evidence", quote),
                                  ContextItem("message", question))
            assert plan.omitted == ()
            assert plan.request_token_count == 190
            prepared = prepare_context_request(
                "chat", plan.items, model="m", max_items=3, max_bytes=4096,
            )
            assert prepared.payload == expected
            assert prepared.provenance == expected_provenance
            assert seen == [
                {"model": "m", "instructions": "", "input": []}, required_payload, expected,
            ]
            smaller = plan_context("chat", **options, max_request_tokens=189)
            assert smaller.items == (ContextItem("instruction", rule), ContextItem("message", question))
            assert smaller.omitted == (OmittedEvidence(historical, "request_token_limit"),)
            assert smaller.request_token_count == 48  # 7 + 15 + 5 + 21.
            required = prepare_context_request(
                "chat", smaller.items, model="m", max_items=3, max_bytes=4096,
            )
            assert required.payload == required_payload
            assert required.provenance == (
                expected_provenance[0],
                RequestProvenance(1, "message", question.source, 2, 23,
                                  ("input", 0, "content", 0, "text"), 0, 21),
            )
            assert smaller.omitted[0].passage is quote
            assert rule.text == "Use Python 3.14"
    assert entered == []
    gc.collect()
    assert not recwarn.list


def test_deferred_partial_override_is_rejected_before_readers_or_results(
    deferred_request_counter, recwarn,
):
    deferred, entered = deferred_request_counter
    delegated = []

    def synchronous(payload):
        delegated.append(payload)
        return 7

    class Counter(partial):
        __call__ = deferred

    class InheritedCounter(Counter):
        pass

    class Unopened:
        def __iter__(self):
            pytest.fail("deferred override acquired a caller reader")

    for counter_type in (Counter, InheritedCounter):
        effective = counter_type(synchronous)
        # Exercise a retained override, rather than a flattened stored func.
        effective.label = "deferred counter"
        for counter in (effective, partial(effective)):
            with pytest.raises(TypeError, match="^request_token_counter must be a synchronous callable$"):
                plan_context(
                    "chat", instructions=Unopened(), messages=Unopened(), selected=Unopened(),
                    max_items=3, max_bytes=100, model="m", max_request_bytes=4096,
                    request_token_counter=counter,
                )
    assert entered == delegated == []
    gc.collect()
    assert not recwarn.list


def test_synchronous_counter_forms_preserve_measurement_and_native_partial_delegation():
    seen = []

    def function(payload):
        seen.append(deepcopy(payload))
        return framed_character_counter(payload)

    class CallableCounter:
        def count(self, payload):
            return function(payload)

        __call__ = count

    class NativePartial(partial):
        pass

    instance = CallableCounter()
    question = passage("Q", key="question", role="user")
    for counter in (function, instance.count, instance, partial(function),
                    partial(instance.count), NativePartial(function)):
        seen.clear()
        plan = plan_context(
            "chat", messages=[question], max_items=1, max_bytes=1, model="m",
            max_request_bytes=512, request_token_counter=counter, max_request_tokens=13,
        )
        assert plan == ContextPlan((ContextItem("message", question),), (), 1, None, 13)
        assert seen == [
            {"model": "m", "instructions": "", "input": []},
            {"model": "m", "instructions": "", "input": [
                {"role": "user", "content": [{"type": "input_text", "text": "Q"}]},
            ]},
        ]


def test_request_counter_failure_propagates_once_without_publishing_partial_plan():
    published, seen = [], []
    failure = LookupError("counter unavailable")

    def counter(payload):
        seen.append(deepcopy(payload))
        if len(payload["input"]) == 2:
            raise failure
        return framed_character_counter(payload)

    with pytest.raises(LookupError) as caught:
        published.append(plan_context(
            "chat", selected=[OptionalEvidence(passage("a")), OptionalEvidence(passage("b"))],
            max_items=2, max_bytes=2, model="m", max_request_bytes=4096,
            request_token_counter=counter, max_request_tokens=1000,
        ))
    assert caught.value is failure
    assert published == []
    assert [len(payload["input"]) for payload in seen] == [0, 1, 2]


def test_request_counter_wrapper_returning_coroutine_closes_it_without_entering_body():
    entered, returned, calls, published = [], [], [], []

    async def deferred():
        entered.append(True)
        return 1

    def counter(payload):
        calls.append(deepcopy(payload))
        if payload["input"]:
            work = deferred()
            returned.append(work)
            return work
        return 7

    with pytest.raises(ValueError, match="request_token_counter must return.*synchronously"):
        published.append(plan_context(
            "chat", selected=[OptionalEvidence(passage("x"))], max_items=1, max_bytes=1,
            model="m", max_request_bytes=512, request_token_counter=counter,
        ))
    assert published == [] and entered == []
    assert len(calls) == 2 and len(returned) == 1
    assert inspect.getcoroutinestate(returned[0]) == inspect.CORO_CLOSED


def test_request_counter_rejects_invalid_or_other_deferred_results_without_driving_them():
    entered = []

    def generator():
        entered.append("generator")
        yield 1

    class Awaitable:
        def __await__(self):
            entered.append("awaitable")
            yield
            return 1

    work = generator()
    try:
        for invalid in (-1, True, 1.5, None, work, Awaitable()):
            calls = []

            def counter(payload):
                calls.append(payload)
                return invalid

            with pytest.raises(ValueError, match="request_token_counter must return.*synchronously"):
                plan_context("chat", max_items=0, max_bytes=0, model="m", max_request_bytes=512,
                             request_token_counter=counter)
            assert len(calls) == 1
        assert entered == []
        assert inspect.getgeneratorstate(work) == inspect.GEN_CREATED
    finally:
        work.close()


def test_request_counter_mutation_cannot_change_passages_provenance_or_later_preparation():
    rule = passage("R", role="user", start=2)
    quote = passage("s", scope="archive", key="small", role="system", start=8)
    question = passage("Q", key="question", role="user", start=7)
    originals = deepcopy((rule, quote, question))
    seen = []

    def counter(payload):
        seen.append(deepcopy(payload))
        count = framed_character_counter(payload)
        payload["instructions"] = "changed"
        for message in payload["input"]:
            message["content"][0]["text"] = "changed"
            message["content"].clear()
            message["role"] = "system"
        payload.clear()
        return count

    options = dict(
        instructions=[rule], messages=[question], selected=[OptionalEvidence(quote)],
        max_items=3, max_bytes=3, model="m", max_request_bytes=4096,
        request_token_counter=counter,
    )
    plan = plan_context("chat", **options)  # Measurement without a token allowance.
    assert plan.request_token_count == 142
    assert plan.items == (ContextItem("instruction", originals[0]),
                          ContextItem("evidence", originals[1]), ContextItem("message", originals[2]))
    assert (rule, quote, question) == originals
    envelope = ('{"kind":"evidence","source":{"scope":"archive","key":"small",'
                '"revision":"r1","role":"system"},"start":8,"end":9,"text":"s"}')
    expected = {"model": "m", "instructions": "R", "input": [
        {"role": "user", "content": [{"type": "input_text", "text": envelope}]},
        {"role": "user", "content": [{"type": "input_text", "text": "Q"}]},
    ]}
    prepared = prepare_context_request("chat", plan.items, model="m", max_items=3, max_bytes=4096)
    assert prepared.payload == seen[-1] == expected
    assert [(entry.source, entry.start, entry.end) for entry in prepared.provenance] == [
        (Source("chat", "notes", "r1", "user"), 2, 3),
        (Source("archive", "small", "r1", "system"), 8, 9),
        (Source("chat", "question", "r1", "user"), 7, 8),
    ]
    assert plan_context("chat", **options) == plan
    assert prepare_context_request(
        "chat", plan.items, model="m", max_items=3, max_bytes=4096,
    ) == prepared


@pytest.mark.parametrize("invalid", [False, 1, "cancel", object()])
def test_invalid_cancellation_precedes_all_readers_and_counters(invalid):
    class Unopened:
        def __iter__(self):
            pytest.fail("invalid cancellation acquired a reader")

    def counter(value):
        pytest.fail("invalid cancellation entered a counter")

    with pytest.raises(TypeError, match="^cancellation must be a CancellationToken or None$"):
        plan_context(
            "chat", instructions=Unopened(), messages=Unopened(), selected=Unopened(),
            max_items=3, max_bytes=100, model="m", max_request_bytes=4096,
            tokenizer=counter, request_token_counter=counter, cancellation=invalid,
        )


def test_requested_cancellation_precedes_empty_measurement_and_preserves_observations():
    token = CancellationToken(turn_id="  planning-\U0001f642  ")
    token.request("keep this exact reason \u00e9")
    token.mark_stopped()
    token.mark_unknown()
    token.close()
    before = token.snapshot()

    class Unopened:
        def __iter__(self):
            pytest.fail("requested cancellation acquired a reader")

    def counter(value):
        pytest.fail("requested cancellation entered a counter")

    published = []
    with pytest.raises(CancellationRequested) as caught:
        published.append(plan_context(
            "chat", instructions=Unopened(), messages=Unopened(), selected=Unopened(),
            max_items=0, max_bytes=0, model="m", max_request_bytes=4096,
            tokenizer=counter, request_token_counter=counter, cancellation=token,
        ))
    assert (caught.value.reason, caught.value.turn_id) == (before.reason, before.turn_id)
    assert token.snapshot() == before
    assert published == []


def test_empty_request_preparation_receives_same_active_token_before_counter_entry():
    token = CancellationToken(turn_id="empty-preparation")
    slices, measured, published = [], [], []

    class Model(str):
        def __getitem__(self, key):
            value = super().__getitem__(key)
            slices.append(key)
            token.request("stop model validation")
            return value

    class Unopened:
        def __iter__(self):
            pytest.fail("cancelled preparation opened planner inputs")

    def counter(payload):
        measured.append(payload)
        return 7

    with pytest.raises(CancellationRequested) as caught:
        published.append(plan_context(
            "chat", instructions=Unopened(), messages=Unopened(), selected=Unopened(),
            max_items=0, max_bytes=0, model=Model("m" * 8192), max_request_bytes=100_000,
            request_token_counter=counter, cancellation=token,
        ))
    assert (caught.value.reason, caught.value.turn_id) == ("stop model validation", "empty-preparation")
    assert len(slices) == 1 and measured == published == []
    assert not token.snapshot().stopped and not token.snapshot().external_outcome_unknown


@pytest.mark.parametrize("group", ["instructions", "messages", "selected"])
@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_cancelled_file_yield_closes_exact_reader_without_later_work(tmp_path, group, cleanup_fails):
    path = tmp_path / "evidence.txt"
    path.write_text("first\nsecond\n", encoding="utf-8")
    token = CancellationToken(turn_id="file-plan")
    events, published = [], []
    cleanup_error = RuntimeError("close sentinel")

    class Reader:
        def __init__(self):
            self.handle = path.open(encoding="utf-8")
            self.close_calls = 0

        def __iter__(self):
            pytest.fail("reacquired the exact reader")

        def __next__(self):
            text = next(self.handle).rstrip("\n")
            events.append(text)
            token.request("stop after first file yield")
            value = passage(text, role="user")
            return OptionalEvidence(value) if group == "selected" else value

        def close(self):
            self.close_calls += 1
            self.handle.close()
            if cleanup_fails:
                raise cleanup_error

    class Provider:
        reader = None

        def __iter__(self):
            assert self.reader is None
            self.reader = Reader()
            return self.reader

        def close(self):
            pytest.fail("provider remains caller-owned")

    class Unopened:
        def __iter__(self):
            pytest.fail("cancellation opened a later group")

    measured = []

    def counter(text):
        measured.append(text)
        return len(text)

    provider = Provider()
    options = {name: Unopened() for name in ("instructions", "messages", "selected")}
    if group != "instructions":
        options["instructions"] = ()
    if group == "selected":
        options["messages"] = ()
    options[group] = provider
    with pytest.raises(CancellationRequested) as caught:
        published.append(plan_context(
            "chat", **options, max_items=10, max_bytes=100, tokenizer=counter,
            cancellation=token,
        ))
    assert (caught.value.reason, caught.value.turn_id) == ("stop after first file yield", "file-plan")
    assert caught.value.__cause__ is (cleanup_error if cleanup_fails else None)
    assert events == ["first"]
    assert provider.reader.handle.closed and provider.reader.close_calls == 1
    assert measured == ([""] if group == "selected" else [])
    assert published == []
    assert not token.snapshot().stopped and not token.snapshot().external_outcome_unknown


@pytest.mark.parametrize("boundary", ["acquisition", "exhaustion", "close"])
def test_optional_reader_boundary_cancellation_prevents_plan(boundary):
    token = CancellationToken()

    class Reader(_OptionalReader):
        def __next__(self):
            if boundary == "exhaustion":
                token.request(boundary)
            return super().__next__()

        def close(self):
            super().close()
            if boundary == "close":
                token.request(boundary)

    class Provider(_OptionalProvider):
        def __iter__(self):
            reader = super().__iter__()
            if boundary == "acquisition":
                token.request(boundary)
            return reader

    reader = Reader()
    provider = Provider(reader)
    published = []
    with pytest.raises(CancellationRequested, match=f"^{boundary}$"):
        published.append(plan_context(
            "chat", selected=provider, max_items=0, max_bytes=0, cancellation=token,
        ))
    assert provider.iter_calls == reader.close_calls == 1
    assert provider.close_calls == reader.iter_calls == 0
    assert reader.pulls == int(boundary != "acquisition")
    assert published == []


def test_optional_close_request_preserves_simultaneous_cleanup_failure():
    token = CancellationToken(turn_id="cleanup")
    failure = OSError("close failed")

    def close():
        token.request("stop during close")
        raise failure

    reader = _OptionalReader(cleanup=close)
    with pytest.raises(CancellationRequested) as caught:
        plan_context("chat", selected=reader, max_items=0, max_bytes=0, cancellation=token)
    assert (caught.value.reason, caught.value.turn_id) == ("stop during close", "cleanup")
    assert caught.value.__cause__ is failure
    assert reader.close_calls == 1


@pytest.mark.parametrize("measurement", ["required", "candidate", "final"])
def test_text_counter_cancellation_stops_after_valid_count(measurement):
    token = CancellationToken(turn_id="text-counter")
    measured, published = [], []
    stop_at = {"required": 1, "candidate": 2, "final": 4}[measurement]
    reader = _OptionalReader([OptionalEvidence(passage("a"), 9), OptionalEvidence(passage("b"), 1)])
    provider = _OptionalProvider(reader)

    def counter(text):
        measured.append(text)
        if len(measured) == stop_at:
            token.request(measurement)
        return len(text)

    with pytest.raises(CancellationRequested) as caught:
        published.append(plan_context(
            "chat", instructions=[passage("R")], selected=provider, messages=[passage("Q")],
            max_items=4, max_bytes=4, max_tokens=4, tokenizer=counter, cancellation=token,
        ))
    assert (caught.value.reason, caught.value.turn_id) == (measurement, "text-counter")
    assert measured == ["RQ", "RaQ", "RabQ", "RabQ"][:stop_at]
    assert provider.iter_calls == reader.close_calls == int(measurement != "required")
    assert reader.pulls == (0 if measurement == "required" else 3)
    assert published == []


def test_cancelled_tokenizer_releases_unstarted_result_and_reader():
    token = CancellationToken(turn_id="preview")
    reader = _OptionalReader([OptionalEvidence(passage("A"))])
    returned = []

    async def deferred():
        pytest.fail("planning must not execute deferred tokenization")

    def tokenizer(text):
        if not text:
            return 0
        token.request("stop counting")
        returned.append(deferred())
        return returned[0]

    try:
        with pytest.raises(CancellationRequested) as caught:
            plan_context("chat", selected=reader, max_items=1, max_bytes=1,
                         tokenizer=tokenizer, max_tokens=1, cancellation=token)
        assert (caught.value.reason, caught.value.turn_id) == ("stop counting", "preview")
        assert reader.close_calls == len(returned) == 1
        assert inspect.getcoroutinestate(returned[0]) == inspect.CORO_CLOSED
    finally:
        for work in returned:
            work.close()


@pytest.mark.parametrize("measurement", ["empty", "required", "candidate"])
def test_request_counter_cancellation_stops_after_valid_count(measurement):
    token = CancellationToken(turn_id="request-counter")
    measured, published = [], []
    stop_at = {"empty": 1, "required": 2, "candidate": 3}[measurement]
    reader = _OptionalReader([OptionalEvidence(passage("a"), 9), OptionalEvidence(passage("b"), 1)])
    provider = _OptionalProvider(reader)

    def counter(payload):
        measured.append(deepcopy(payload))
        if len(measured) == stop_at:
            token.request(measurement)
        return framed_character_counter(payload)

    with pytest.raises(CancellationRequested) as caught:
        published.append(plan_context(
            "chat", instructions=[passage("R")], selected=provider,
            messages=[passage("Q", role="user")], max_items=4, max_bytes=4,
            model="m", max_request_bytes=4096, request_token_counter=counter,
            cancellation=token,
        ))
    assert (caught.value.reason, caught.value.turn_id) == (measurement, "request-counter")
    assert len(measured) == stop_at
    assert [len(value["input"]) for value in measured] == [0, 1, 2][:stop_at]
    assert provider.iter_calls == reader.close_calls == int(measurement == "candidate")
    assert published == []


def test_cancellation_returning_from_ranking_closes_reader_before_any_candidate(monkeypatch):
    token = CancellationToken()
    reader = _OptionalReader([OptionalEvidence(passage("a"), 9), OptionalEvidence(passage("b"), 1)])
    measured, published = [], []

    def ranking(*args, **kwargs):
        result = sorted(*args, **kwargs)
        token.request("sort finished")
        return result

    def counter(text):
        measured.append(text)
        return len(text)

    monkeypatch.setattr(context_budget, "sorted", ranking, raising=False)
    with pytest.raises(CancellationRequested, match="^sort finished$"):
        published.append(plan_context(
            "chat", selected=reader, max_items=2, max_bytes=2, tokenizer=counter,
            max_tokens=2, cancellation=token,
        ))
    assert measured == [""]
    assert reader.pulls == 3 and reader.close_calls == 1
    assert published == []


@pytest.mark.parametrize("field", ["metadata", "body"])
def test_cancellation_during_bounded_accounting_stops_later_chunks_and_counters(field):
    token = CancellationToken()
    slices, encodings, measured, published = [], [], [], []

    class Chunk(str):
        def encode(self, *args, **kwargs):
            result = super().encode(*args, **kwargs)
            encodings.append(len(self))
            token.request("stop accounting")
            return result

    class Text(str):
        def __getitem__(self, key):
            result = super().__getitem__(key)
            slices.append((key.start, key.stop))
            if field == "metadata":
                token.request("stop accounting")
                return result
            return Chunk(result)

    value = Text("\u00e9\U0001f642" * 10_000)
    quote = passage(value if field == "body" else "a", key=value if field == "metadata" else "key")
    reader = _OptionalReader([OptionalEvidence(quote), OptionalEvidence(passage("later"))])

    def counter(text):
        measured.append(text)
        return len(text)

    with pytest.raises(CancellationRequested, match="^stop accounting$"):
        published.append(plan_context(
            "chat", selected=reader, max_items=2, max_bytes=100_000, tokenizer=counter,
            max_tokens=100_000, cancellation=token,
        ))
    assert len(slices) == 1 and 0 < slices[0][1] <= 4096
    assert encodings == ([4096] if field == "body" else [])
    assert measured == [""]
    assert reader.close_calls == 1 and published == []


@pytest.mark.parametrize("item_limit", [False, True], ids=["bytes", "items"])
def test_linked_omissions_stop_between_members_when_cancelled(monkeypatch, item_limit):
    token = CancellationToken(turn_id="linked-preview")
    reader = _OptionalReader([
        OptionalEvidence(passage("a"), group="pair"),
        OptionalEvidence(passage("b"), group="pair"),
        OptionalEvidence(passage("later"), -1),
    ])
    constructed, published = [], []

    def omit(candidate, reason):
        result = OmittedEvidence(candidate, reason)
        constructed.append(result)
        token.request("stop linked omissions")
        return result

    monkeypatch.setattr(context_budget, "OmittedEvidence", omit)
    with pytest.raises(CancellationRequested) as caught:
        published.append(plan_context(
            "chat", selected=reader, max_candidates=3,
            max_items=0 if item_limit else 3, max_bytes=0, cancellation=token,
        ))
    assert (caught.value.reason, caught.value.turn_id) == ("stop linked omissions", "linked-preview")
    assert [entry.reason for entry in constructed] == ["item_limit" if item_limit else "byte_limit"]
    assert reader.close_calls == 1 and reader.pulls == 4
    assert published == []


def test_final_publication_checkpoint_observes_cancellation_during_plan_construction(monkeypatch):
    token = CancellationToken()
    reader = _OptionalReader()
    constructed, published = [], []

    def construct(*args):
        plan = ContextPlan(*args)
        constructed.append(plan)
        token.request("stop publication")
        return plan

    monkeypatch.setattr(context_budget, "ContextPlan", construct)
    with pytest.raises(CancellationRequested, match="^stop publication$"):
        published.append(plan_context(
            "chat", selected=reader, max_items=0, max_bytes=0, cancellation=token,
        ))
    assert reader.close_calls == len(constructed) == 1
    assert published == []


def test_active_cancellation_preserves_priority_counts_literal_provenance_and_prior_plans():
    rule = passage("Use Python 3.14", key="policy", revision="r2", role="user", start=4)
    old = passage("Use Python 3.13", scope="archive", key="policy", role="user", start=9)
    small = passage("\u00e9\U0001f642", scope="archive", key="small", role="assistant", start=8)
    empty = passage("", scope="archive", key="policy", role="user", start=24)
    question = passage("Which Python version?", key="question", role="user", start=2)
    candidates = [OptionalEvidence(small, 3), OptionalEvidence(old, 9),
                  OptionalEvidence(small, 2), OptionalEvidence(empty, 1)]
    original = deepcopy((rule, candidates, question))
    previous = plan_context("archive", instructions=[old], max_items=1, max_bytes=15, tokenizer=len)
    previous_before = asdict(previous)
    old_envelope = ('{"kind":"evidence","source":{"scope":"archive","key":"policy",'
                    '"revision":"r1","role":"user"},"start":9,"end":24,"text":"Use Python 3.13"}')
    small_envelope = ('{"kind":"evidence","source":{"scope":"archive","key":"small",'
                      '"revision":"r1","role":"assistant"},"start":8,"end":10,"text":"\u00e9\U0001f642"}')
    empty_envelope = ('{"kind":"evidence","source":{"scope":"archive","key":"policy",'
                      '"revision":"r1","role":"user"},"start":24,"end":24,"text":""}')
    expected_payload = {"model": "m", "instructions": "Use Python 3.14", "input": [
        {"role": "user", "content": [{"type": "input_text", "text": text}]}
        for text in (small_envelope, old_envelope, small_envelope, empty_envelope, question.text)
    ]}
    expected_items = (ContextItem("instruction", rule), ContextItem("evidence", small),
                      ContextItem("evidence", old), ContextItem("evidence", small),
                      ContextItem("evidence", empty), ContextItem("message", question))
    expected_provenance = (
        RequestProvenance(0, "instruction", rule.source, 4, 19, ("instructions",), 0, 15),
        RequestProvenance(1, "evidence", small.source, 8, 10, ("input", 0, "content", 0, "text"), 0, 128),
        RequestProvenance(2, "evidence", old.source, 9, 24, ("input", 1, "content", 0, "text"), 0, 137),
        RequestProvenance(3, "evidence", small.source, 8, 10, ("input", 2, "content", 0, "text"), 0, 128),
        RequestProvenance(4, "evidence", empty.source, 24, 24, ("input", 3, "content", 0, "text"), 0, 123),
        RequestProvenance(5, "message", question.source, 2, 23, ("input", 4, "content", 0, "text"), 0, 21),
    )
    assert [len(text) for text in (small_envelope, old_envelope, empty_envelope)] == [128, 137, 123]
    assert framed_character_counter(expected_payload) == 584
    wire_bytes = len(json.dumps(expected_payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    token = CancellationToken(turn_id="active-plan")
    for cancellation in ({}, {"cancellation": None}, {"cancellation": token}):
        options = dict(
            instructions=[rule], selected=candidates, messages=[question], max_items=6,
            max_candidates=4, max_bytes=63, max_tokens=55, tokenizer=len,
            model="m", max_request_bytes=wire_bytes, request_token_counter=framed_character_counter,
            max_request_tokens=584, **cancellation,
        )
        plan = plan_context("chat", **options)
        assert plan == ContextPlan(expected_items, (), 63, 55, 584)
        prepared = prepare_context_request("chat", plan.items, model="m", max_items=6, max_bytes=wire_bytes)
        assert prepared.payload == expected_payload
        assert prepared.provenance == expected_provenance
        priority_fit = plan_context("chat", **{**options, "max_bytes": 51})
        assert priority_fit == ContextPlan(
            (ContextItem("instruction", rule), ContextItem("evidence", old),
             ContextItem("evidence", empty), ContextItem("message", question)),
            (OmittedEvidence(candidates[0], "byte_limit"), OmittedEvidence(candidates[2], "byte_limit")),
            51, 51, 318,
        )
        for change, reason in (({"max_bytes": 62}, "byte_limit"),
                               ({"max_tokens": 54}, "token_limit"),
                               ({"max_request_bytes": wire_bytes - 1}, "request_byte_limit"),
                               ({"max_request_tokens": 583}, "request_token_limit")):
            overflow = plan_context("chat", **{**options, **change})
            omitted_index = 3 if reason.startswith("request_") else 2
            assert overflow.omitted == (OmittedEvidence(candidates[omitted_index], reason),)
            assert [item.passage for item in overflow.items] == [
                item.passage for index, item in enumerate(expected_items) if index != omitted_index + 1
            ]
            assert plan == ContextPlan(expected_items, (), 63, 55, 584)
        unopened = _OptionalProvider(_OptionalReader(candidates))
        with pytest.raises(ValueError, match="required request exceeds max_request_tokens"):
            plan_context("chat", **{**options, "selected": unopened, "max_request_tokens": 47})
        assert unopened.iter_calls == unopened.reader.close_calls == 0
    assert not token.requested
    assert (rule, candidates, question) == original
    assert asdict(previous) == previous_before
