from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import sys
from textwrap import dedent

import pytest

from plaino.context import ContextItem, Passage, Record, Source, assemble, select
from plaino.context_budget import OptionalEvidence, plan_context
from plaino.context_request import RequestProvenance, prepare_context_request


def passage(text, *, scope="chat", key="notes", revision="r1", start=0, role="document"):
    source = Source(scope, key, revision, role)
    return Passage(source, start, start + len(text), text)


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


def test_candidate_iterator_failure_is_preserved_without_a_partial_plan():
    failure = RuntimeError("candidate source failed")

    def candidates():
        yield OptionalEvidence(passage("a"))
        yield OptionalEvidence(passage("b"))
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
