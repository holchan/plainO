from dataclasses import FrozenInstanceError, asdict

import pytest

from plaino import Passage, Record, Source, assemble, select


def record(text, *, scope="chat", key="input", revision="1", role="user"):
    return Record(Source(scope, key, revision, role), text)


def whole(original):
    return select(original, start=0, end=len(original.text))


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
