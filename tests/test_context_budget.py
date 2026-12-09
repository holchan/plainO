from dataclasses import asdict

import pytest

from plaino.context import Passage, Record, Source, select
from plaino.context_budget import OptionalEvidence, plan_context


def passage(text, *, scope="chat", key="notes", revision="r1", start=0):
    source = Source(scope, key, revision, "document")
    return Passage(source, start, start + len(text), text)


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


def test_selected_scan_is_bounded_and_excess_is_visible():
    visited = []

    def candidates():
        for index in range(20):
            visited.append(index)
            yield OptionalEvidence(passage("", key=str(index)))

    with pytest.raises(ValueError, match="scan bound"):
        plan_context("chat", selected=candidates(), max_items=3, max_bytes=0)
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
