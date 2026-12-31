from contextlib import closing
from dataclasses import FrozenInstanceError, replace
from inspect import getsource
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import textwrap
import traceback

import pytest

from plaino.authority import Authority, adopt, propose, revoke
from plaino.context import ContextItem, Passage, Record, Source, assemble, select
from plaino.context_budget import OptionalEvidence
from plaino.context_cache import ContextCache, ContextKey, PassageRevision
from plaino.context_request import prepare_context_request
from plaino.conversation_context import ConversationBinding, prepare_conversation_context
from test_cli import (
    adopt_cli_rule, installed_cli, installed_quote_host, provider, sse_reply, sse_wire, stream_events,
)


def passage(text="quote", *, scope="archive", key="note", revision="r1", role="document"):
    return select(Record(Source(scope, key, revision, role), text), start=0, end=len(text))


def entry(text="quote", *, revision="r1", scope="chat"):
    selected = [passage(text, revision=revision)]
    key = ContextKey.from_passages(scope, instruction_revision="rules-1", selected=selected)
    context = assemble(scope, selected=selected, max_items=1, max_bytes=1000)
    return key, context


def test_passage_key_rejection_releases_retained_file_reader(tmp_path):
    path = tmp_path / "evidence.txt"
    path.write_text("e\u0301\U0001f642\nunread\n", encoding="utf-8")
    original = path.read_bytes()
    opened, pulled = [], []

    def read():
        with path.open(encoding="utf-8") as stream:
            opened.append(stream)
            pulled.append(stream.readline())
            yield object()
            pytest.fail("must not drain evidence after rejecting a passage")

    reader = read()
    try:
        with pytest.raises(TypeError, match="expected a Passage") as caught:
            ContextKey.from_passages("chat", instruction_revision="1", selected=reader)
        assert type(caught.value) is TypeError
        assert opened[0].closed
        assert pulled == ["e\u0301\U0001f642\n"]
        moved = path.rename(tmp_path / "released.txt")
        assert moved.read_bytes() == original
    finally:
        reader.close()


def test_round_trip_keeps_instructions_evidence_and_messages_distinct():
    rule = passage("Keep drafts private.", scope="chat", key="policy", revision="2", role="user")
    quote = passage("Publish drafts?", role="assistant")
    question = passage("Where do drafts go?", scope="chat", key="question", role="user")
    groups = dict(instructions=[rule], selected=[quote], messages=[question])
    key = ContextKey.from_passages("chat", instruction_revision="accepted-2", **groups)
    context = assemble("chat", **groups, max_items=3, max_bytes=100)
    cache = ContextCache(max_entries=3, max_bytes=1000)

    assert cache.get(key) is None
    assert cache.put(key, context) is True
    result = cache.get(key)
    assert [(item.kind, item.passage.text, item.passage.source.role) for item in result] == [
        ("instruction", "Keep drafts private.", "user"),
        ("evidence", "Publish drafts?", "assistant"),
        ("message", "Where do drafts go?", "user"),
    ]
    assert result[1].passage.source == Source("archive", "note", "r1", "assistant")
    assert cache.get(ContextKey.from_passages("chat", instruction_revision="accepted-2", **groups)) == result


@pytest.mark.parametrize("change", ["revision", "source_scope", "source_key", "role", "start", "end"])
def test_every_source_identity_and_range_component_must_match(change):
    key, context = entry()
    cache = ContextCache(max_entries=4, max_bytes=1000)
    cache.put(key, context)
    ref = key.selected[0]
    if change == "revision":
        ref = replace(ref, source=replace(ref.source, revision="r2"))
    elif change == "source_scope":
        ref = replace(ref, source=replace(ref.source, scope="other"))
    elif change == "source_key":
        ref = replace(ref, source=replace(ref.source, key="different"))
    elif change == "role":
        ref = replace(ref, source=replace(ref.source, role="user"))
    elif change == "start":
        ref = replace(ref, start=1)
    else:
        ref = replace(ref, end=4)
    changed = replace(key, selected=[ref])

    assert cache.get(changed) is None
    with pytest.raises(ValueError, match="does not match key"):
        cache.put(changed, context)
    assert len(cache) == 1
    assert cache.get(key) == context


def test_governing_revision_changes_even_with_identical_selected_sources():
    key, context = entry()
    cache = ContextCache(max_entries=4, max_bytes=1000)
    cache.put(key, context)
    corrected = replace(key, instruction_revision="rules-2")
    assert cache.get(corrected) is None
    assert cache.put(corrected, context)
    assert len(cache) == 2
    assert cache.invalidate(key) is True
    assert cache.get(key) is None
    assert cache.get(corrected) == context


@pytest.mark.parametrize("group", ["instructions", "messages"])
def test_instruction_and_message_revisions_are_also_exact(group):
    old = passage("Old", scope="chat", role="user")
    new = passage("New", scope="chat", revision="r2", role="user")
    key = ContextKey.from_passages("chat", instruction_revision="rules-1", **{group: [old]})
    context = assemble("chat", **{group: [old]}, max_items=1, max_bytes=3)
    cache = ContextCache(max_entries=2, max_bytes=1000)
    cache.put(key, context)
    changed = ContextKey.from_passages("chat", instruction_revision="rules-1", **{group: [new]})
    assert cache.get(changed) is None
    with pytest.raises(ValueError, match="does not match key"):
        cache.put(changed, context)


def test_scope_and_cache_instances_are_isolated():
    key, context = entry()
    cache = ContextCache(max_entries=2, max_bytes=1000)
    independent = ContextCache(max_entries=2, max_bytes=1000)
    cache.put(key, context)
    assert cache.get(replace(key, scope="second-chat")) is None
    assert independent.get(key) is None
    assert cache.put(replace(key, scope="second-chat"), context)
    assert len(cache) == 2  # Explicit cross-scope evidence is supported.
    independent.clear()
    assert cache.get(key) == context


def test_file_changes_do_not_make_old_keys_current_or_trigger_hidden_reads(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("Old evidence", encoding="utf-8")
    original = Record(Source("archive", str(path), "saved-1", "document"), path.read_text(encoding="utf-8"))
    old = select(original, start=0, end=len(original.text))
    key = ContextKey.from_passages("chat", instruction_revision="accepted-1", selected=[old])
    context = assemble("chat", selected=[old], max_items=1, max_bytes=100)
    cache = ContextCache(max_entries=2, max_bytes=1000)
    cache.put(key, context)

    path.write_text("New evidence", encoding="utf-8")
    new_ref = replace(key.selected[0], source=replace(old.source, revision="saved-2"))
    assert cache.get(replace(key, selected=[new_ref])) is None
    path.unlink()
    assert cache.get(key)[0].passage.text == "Old evidence"
    assert original.text == "Old evidence"
    assert cache.invalidate(key)
    assert cache.get(key) is None
    assert not cache.invalidate(key)


def test_order_duplicates_and_assembly_kind_are_part_of_the_key():
    first, second = passage("a", key="a"), passage("b", key="b")
    key = ContextKey.from_passages("chat", instruction_revision="1", selected=[first, second, first])
    context = assemble("chat", selected=[first, second, first], max_items=3, max_bytes=3)
    cache = ContextCache(max_entries=3, max_bytes=1000)
    cache.put(key, context)
    assert cache.get(replace(key, selected=[key.selected[1], key.selected[0], key.selected[0]])) is None
    assert cache.get(replace(key, selected=key.selected[:2])) is None
    assert [item.passage.text for item in cache.get(key)] == ["a", "b", "a"]

    local = passage("a", scope="chat", role="user")
    as_evidence = ContextKey.from_passages("chat", instruction_revision="1", selected=[local])
    as_message = ContextKey.from_passages("chat", instruction_revision="1", messages=[local])
    cache.put(as_evidence, assemble("chat", selected=[local], max_items=1, max_bytes=1))
    assert cache.get(as_message) is None
    with pytest.raises(ValueError, match="does not match key"):
        cache.put(as_message, [ContextItem("evidence", local)])


def test_mutable_key_and_value_containers_are_detached():
    selected = [passage("first")]
    refs = [PassageRevision.from_passage(selected[0])]
    key = ContextKey("chat", "rules-1", selected=refs)
    equivalent = ContextKey.from_passages("chat", instruction_revision="rules-1", selected=selected)
    context = list(assemble("chat", selected=selected, max_items=1, max_bytes=100))
    cache = ContextCache(max_entries=2, max_bytes=1000)
    cache.put(key, context)
    refs.clear()
    selected[0] = passage("other")
    context.clear()

    assert key == equivalent
    assert hash(key) == hash(equivalent)
    assert cache.get(equivalent)[0].passage.text == "first"
    assert isinstance(cache.get(equivalent), tuple)
    for value, field, replacement in [
        (key, "scope", "other"), (key.selected[0], "start", 1),
        (cache.get(key)[0].passage, "text", "other"),
    ]:
        with pytest.raises(FrozenInstanceError):
            setattr(value, field, replacement)


def test_unicode_ranges_are_characters_and_payload_budget_is_strict_utf8():
    original = Record(Source("archive", "note", "r1", "document"), "xé🙂e\u0301z")
    selected = select(original, start=1, end=5)
    key = ContextKey.from_passages("chat", instruction_revision="rules-1", selected=[selected])
    context = assemble("chat", selected=[selected], max_items=1, max_bytes=9)
    # Independent wire-size oracle, including metadata and JSON punctuation.
    payload = '["chat","rules-1",[["evidence","archive","note","r1","document",1,5,"é🙂e\u0301"]]]'
    size = len(payload.encode("utf-8"))
    cache = ContextCache(max_entries=2, max_bytes=size)
    assert cache.put(key, context)
    assert cache.size_bytes == size
    assert cache.get(key)[0].passage == Passage(original.source, 1, 5, "é🙂e\u0301")
    too_small = ContextCache(max_entries=2, max_bytes=size - 1)
    assert too_small.put(key, context) is False
    assert len(too_small) == too_small.size_bytes == 0


@pytest.mark.parametrize("text, wire", [
    ("ASCII", b'"ASCII"'),
    ("\u00e9", b'"\xc3\xa9"'),
    ("\u4e2d", b'"\xe4\xb8\xad"'),
    ("\U0001f642", b'"\xf0\x9f\x99\x82"'),
    ("e\u0301", b'"e\xcc\x81"'),
    ('"\\', b'"\\"\\\\"'),
    ("\b\f\n\r\t", b'"\\b\\f\\n\\r\\t"'),
    ("\x00\x01\x1f", b'"\\u0000\\u0001\\u001f"'),
    (r"\ud83d\ude42", b'"\\\\ud83d\\\\ude42"'),
    ("", b'""'),
])
def test_literal_json_string_charges(text, wire):
    selected = Passage(Source("a", "k", "r", "d"), 12, 12 + len(text), text)
    key = ContextKey.from_passages("c", instruction_revision="i", selected=[selected])
    context = (ContextItem("evidence", selected),)
    expected = (b'["c","i",[["evidence","a","k","r","d",12,'
                + str(12 + len(text)).encode("ascii") + b',' + wire + b']]]')
    cache = ContextCache(max_entries=1, max_bytes=len(expected))
    assert cache.put(key, context) is True
    assert cache.size_bytes == len(expected)
    assert cache.get(key)[0].passage is selected
    too_small = ContextCache(max_entries=1, max_bytes=len(expected) - 1)
    assert too_small.put(key, context) is False
    assert len(too_small) == too_small.size_bytes == 0


def test_literal_json_mixed_groups_repeated_occurrences_and_empty_context():
    selected = Passage(Source("c", "k", "r", "user"), 10, 11, "x")
    key = ContextKey.from_passages(
        "c", instruction_revision="i", instructions=[selected],
        selected=[selected, selected], messages=[selected],
    )
    context = tuple(ContextItem(kind, selected) for kind in (
        "instruction", "evidence", "evidence", "message",
    ))
    expected = (
        b'["c","i",[["instruction","c","k","r","user",10,11,"x"],'
        b'["evidence","c","k","r","user",10,11,"x"],'
        b'["evidence","c","k","r","user",10,11,"x"],'
        b'["message","c","k","r","user",10,11,"x"]]]'
    )
    cache = ContextCache(max_entries=1, max_bytes=len(expected))
    assert cache.put(key, context) is True
    assert cache.size_bytes == len(expected)
    assert cache.get(key) == context
    assert ContextCache(max_entries=1, max_bytes=len(expected) - 1).put(key, context) is False
    empty = ContextKey("c", "i")
    size = len(b'["c","i",[]]')
    cache = ContextCache(max_entries=1, max_bytes=size)
    assert cache.put(empty, ()) is True
    assert cache.size_bytes == size
    assert cache.get(empty) == ()
    assert ContextCache(max_entries=1, max_bytes=size - 1).put(empty, ()) is False


@pytest.mark.parametrize("field", [
    "scope", "instruction_revision", "source_scope", "source_key",
    "source_revision", "source_role",
])
def test_escaped_metadata_counts_every_retained_label(field):
    label = '\U0001f642\u4e2de\u0301"\\\b\f\n\r\t\x00\x1f'
    labels = dict(scope="c", instruction_revision="i", source_scope="a",
                  source_key="k", source_revision="r", source_role="d")
    labels[field] = label
    source = Source(*(labels[f"source_{name}"] for name in ("scope", "key", "revision", "role")))
    selected = Passage(source, 0, 0, "")
    key = ContextKey.from_passages(
        labels["scope"], instruction_revision=labels["instruction_revision"], selected=[selected],
    )
    context = (ContextItem("evidence", selected),)
    expected = json.dumps([
        labels["scope"], labels["instruction_revision"],
        [["evidence", source.scope, source.key, source.revision, source.role, 0, 0, ""]],
    ], ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    cache = ContextCache(max_entries=1, max_bytes=len(expected))
    assert cache.put(key, context) is True
    assert cache.size_bytes == len(expected)
    assert cache.get(key)[0].passage is selected
    assert ContextCache(max_entries=1, max_bytes=len(expected) - 1).put(key, context) is False


def test_long_mixed_escaping_preserves_exact_charge_across_chunks():
    body = ('\x00"\\\b\f\n\r\t\x1f\u00e9\u4e2d\U0001f642e\u0301' * 73)
    selected = Passage(Source("a", "k", "r", "d"), 1234, 1234 + len(body), body)
    key = ContextKey.from_passages("c", instruction_revision="i", selected=[selected] * 2)
    context = (ContextItem("evidence", selected),) * 2
    expected = json.dumps([
        "c", "i", [["evidence", "a", "k", "r", "d", 1234, 1234 + len(body), body]] * 2,
    ], ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    cache = ContextCache(max_entries=1, max_bytes=len(expected))
    assert cache.put(key, context) is True
    assert cache.size_bytes == len(expected)
    assert all(item.passage is selected for item in cache.get(key))
    too_small = ContextCache(max_entries=1, max_bytes=len(expected) - 1)
    assert too_small.put(key, context) is False
    assert len(too_small) == too_small.size_bytes == 0


@pytest.mark.parametrize("case", [
    "body-reject", "body-retain", "body-one-byte-short", "control-body",
    "scope", "instruction_revision", "source_scope", "source_key",
    "source_revision", "source_role", "control-label",
])
def test_large_entry_accounting_has_bounded_temporary_storage(case, tmp_path):
    # Each case gets a fresh supplied interpreter. Imports and all caller-owned
    # fixtures precede tracing; only the real public put operation is measured.
    probe = textwrap.dedent(r'''
        import json
        from pathlib import Path
        import sys
        import tracemalloc
        sys.path.insert(0, sys.argv[1])
        from plaino.context import ContextItem, Passage, Source
        from plaino.context_cache import ContextCache, ContextKey

        case = sys.argv[2]
        count = 2_000_000
        scalar = "\U0001f642"
        body = scalar * count if case.startswith("body-") else "x"
        if case == "control-body":
            body = ('"\\\b\f\n\r\t\x00\x01\x1f' * 200_000)
        labels = dict(scope="c", instruction_revision="i", source_scope="a",
                      source_key="k", source_revision="r", source_role="d")
        if case in labels:
            labels[case] = scalar * count
        if case == "control-label":
            # Interleave a supplementary scalar to exercise wide escaped chunks.
            labels["instruction_revision"] = ("\x00" * 255 + scalar) * 8_000
        source = Source(*(labels["source_" + name] for name in ("scope", "key", "revision", "role")))
        selected = Passage(source, 0, len(body), body)
        key = ContextKey.from_passages(
            labels["scope"], instruction_revision=labels["instruction_revision"], selected=[selected],
        )
        context = (ContextItem("evidence", selected),)
        # Independent literal framing and four UTF-8 bytes per actual scalar.
        expected_size = len(b'["c","i",[["evidence","a","k","r","d",0,2000000,""]]]') + 4 * count
        capacity = expected_size if case == "body-retain" else 1
        if case == "body-one-byte-short":
            capacity = expected_size - 1
        cache = ContextCache(max_entries=1, max_bytes=capacity)
        original_labels = labels.copy()
        original_body = body

        tracemalloc.start()
        retained = cache.put(key, context)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        assert retained is (case == "body-retain")
        assert len(cache) == int(retained)
        assert cache.size_bytes == (expected_size if retained else 0)
        assert body is original_body and selected.text is original_body
        assert labels == original_labels
        assert context == (ContextItem("evidence", selected),)
        if case.startswith("body-"):
            assert len(body) == count and body == scalar * count
        if retained:
            result = cache.get(key)
            assert result == context and result[0] is context[0]
            assert result[0].passage is selected and result[0].passage.text is original_body
        print(json.dumps({"case": case, "peak": peak, "retained": retained}))
    ''')
    result = subprocess.run(
        [sys.executable, "-I", "-X", "utf8", "-c", probe,
         str(Path(__file__).resolve().parents[1] / "src"), case],
        cwd=tmp_path, capture_output=True, text=True, encoding="utf-8", timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    measurement = json.loads(result.stdout)
    assert measurement["case"] == case
    assert measurement["peak"] < 512 * 1024, measurement


def test_opaque_unicode_revisions_and_scope_are_not_normalized():
    key, context = entry(scope="café", revision="é")
    cache = ContextCache(max_entries=2, max_bytes=1000)
    cache.put(key, context)
    assert cache.get(replace(key, scope="cafe\u0301")) is None
    ref = replace(key.selected[0], source=replace(key.selected[0].source, revision="e\u0301"))
    assert cache.get(replace(key, selected=[ref])) is None


@pytest.mark.parametrize("label", ["\U0001f642e\u0301", r"\ud83d\ude42"])
def test_unicode_labels_round_trip_with_exact_bytes_and_request_provenance(label):
    scope = f"chat-{label}"
    source = Source(f"archive-{label}", f"note-{label}", f"revision-{label}", f"role-{label}")
    original = Record(source, "xKeep \U0001f642e\u0301.z")
    selected = select(original, start=1, end=10)
    key = ContextKey.from_passages(
        scope, instruction_revision=f"rules-{label}", selected=[selected, selected],
    )
    direct = ContextKey(
        scope, f"rules-{label}", selected=[PassageRevision(source, 1, 10)] * 2,
    )
    assert key == direct
    context = assemble(scope, selected=[selected, selected], max_items=2, max_bytes=100)
    expected = (ContextItem("evidence", Passage(source, 1, 10, "Keep \U0001f642e\u0301.")),) * 2
    # Explicit JSON framing keeps the accounting oracle separate from the cache.
    encoded_label = label.replace("\\", "\\\\")
    row = (
        f'["evidence","archive-{encoded_label}","note-{encoded_label}",'
        f'"revision-{encoded_label}","role-{encoded_label}",1,10,"Keep \U0001f642e\u0301."]'
    )
    size = len(f'["chat-{encoded_label}","rules-{encoded_label}",[{row},{row}]]'.encode("utf-8"))
    cache = ContextCache(max_entries=1, max_bytes=size)
    assert cache.put(key, context)
    assert cache.size_bytes == size
    assert cache.get(direct) == expected
    too_small = ContextCache(max_entries=1, max_bytes=size - 1)
    assert too_small.put(key, context) is False
    assert len(too_small) == too_small.size_bytes == 0

    request = prepare_context_request(
        scope, cache.get(direct), model="example-model", max_items=2, max_bytes=10_000,
    )
    envelope = (
        f'{{"kind":"evidence","source":{{"scope":"archive-{encoded_label}",'
        f'"key":"note-{encoded_label}","revision":"revision-{encoded_label}",'
        f'"role":"role-{encoded_label}"}},"start":1,"end":10,"text":"Keep \U0001f642e\u0301."}}'
    )
    assert request.payload == {
        "model": "example-model", "instructions": "",
        "input": [{"role": "user", "content": [{"type": "input_text", "text": envelope}]}] * 2,
    }
    assert [
        (ref.item_index, ref.kind, ref.source, ref.start, ref.end,
         ref.request_path, ref.request_start, ref.request_end)
        for ref in request.provenance
    ] == [
        (index, "evidence", source, 1, 10, ("input", index, "content", 0, "text"), 0, len(envelope))
        for index in (0, 1)
    ]


def test_lru_eviction_get_and_replacement_have_deterministic_order():
    a, b, c, d = [entry(revision=revision) for revision in ("a", "b", "c", "d")]
    cache = ContextCache(max_entries=2, max_bytes=1000)
    cache.put(*a)
    cache.put(*b)
    assert cache.get(a[0]) == a[1]  # b is now least recently used.
    cache.put(*c)
    assert cache.get(b[0]) is None
    size_before = cache.size_bytes
    cache.put(*a)  # Replacement refreshes use, without double-counting bytes.
    assert cache.size_bytes == size_before
    cache.put(*d)
    assert cache.get(c[0]) is None
    assert cache.get(a[0]) == a[1]
    assert cache.get(d[0]) == d[1]
    assert len(cache) == 2


def test_byte_limit_evicts_multiple_entries_and_invalidation_releases_capacity():
    a, b, c = [entry(text="x", revision=revision) for revision in ("a", "b", "c")]
    # Equal-sized entries let the byte limit determine eviction independently.
    payload = '["chat","rules-1",[["evidence","archive","note","a","document",0,1,"x"]]]'
    size = len(payload.encode("utf-8"))
    cache = ContextCache(max_entries=10, max_bytes=3 * size)
    for candidate in (a, b, c):
        assert cache.put(*candidate)
    assert cache.size_bytes == 3 * size
    larger = entry(text="x" * size, revision="d")
    assert cache.put(*larger)
    assert cache.get(a[0]) is None
    assert cache.get(b[0]) is None
    assert cache.get(c[0]) == c[1]
    assert len(cache) == 2
    assert cache.invalidate(larger[0])
    assert cache.size_bytes == size
    cache.clear()
    assert len(cache) == cache.size_bytes == 0
    assert cache.put(*a)


def test_oversized_replacement_preserves_old_value_and_eviction_order():
    a, b, c = [entry(revision=revision) for revision in ("a", "b", "c")]
    cache = ContextCache(max_entries=2, max_bytes=300)
    cache.put(*a)
    cache.put(*b)
    size_before = cache.size_bytes
    huge_key = replace(a[0], instruction_revision="x" * 1000)
    assert cache.put(huge_key, a[1]) is False
    # A caller reusing one revision for different text is a caller error; even
    # that explicit oversized replacement must not discard an existing entry.
    long_key, long_context = entry(text="x" * 500, revision="long")
    old_text = "é" * 500  # Same source identity/range but a larger UTF-8 value.
    smaller_cache = ContextCache(max_entries=2, max_bytes=700)
    assert smaller_cache.put(long_key, long_context)
    assert not smaller_cache.put(long_key, [ContextItem("evidence", passage(old_text, revision="long"))])
    assert smaller_cache.get(long_key)[0].passage.text == "x" * 500
    assert cache.size_bytes == size_before
    cache.put(*c)
    assert cache.get(a[0]) is None  # Rejected insertion did not refresh a.
    assert cache.get(b[0]) == b[1]


@pytest.mark.parametrize("limits", [dict(max_entries=0, max_bytes=1000), dict(max_entries=2, max_bytes=0)])
def test_zero_limits_disable_retention(limits):
    cache = ContextCache(**limits)
    assert cache.put(*entry()) is False
    assert len(cache) == cache.size_bytes == 0


def test_empty_context_is_a_hit_and_its_key_metadata_still_counts():
    cache = ContextCache(max_entries=1, max_bytes=23)
    key = ContextKey("chat", "rules-1")
    assert cache.get(key) is None
    assert cache.put(key, [])
    assert cache.get(key) == ()
    assert cache.size_bytes == len(b'["chat","rules-1",[]]')
    assert not cache.put(replace(key, scope="x" * 100), [])
    assert cache.get(key) == ()


@pytest.mark.parametrize("bad", [[], [None], [ContextItem("system", passage())],
                                  [ContextItem("evidence", None)], [passage()]])
def test_invalid_insertions_preserve_existing_entries_and_accounting(bad):
    key, context = entry()
    cache = ContextCache(max_entries=1, max_bytes=1000)
    cache.put(key, context)
    size_before = cache.size_bytes
    with pytest.raises((TypeError, ValueError)):
        cache.put(key, bad)
    assert cache.size_bytes == size_before
    assert len(cache) == 1
    assert cache.get(key) == context


def test_failing_and_unbounded_input_iterators_do_not_mutate_cache():
    key, context = entry()
    cache = ContextCache(max_entries=1, max_bytes=1000)
    cache.put(key, context)
    visited = []

    def unbounded():
        while True:
            visited.append(1)
            yield context[0]

    with pytest.raises(ValueError, match="too many"):
        cache.put(key, unbounded())
    assert visited == [1, 1]

    def broken():
        yield context[0]
        raise RuntimeError("caller iterator failed")

    with pytest.raises(RuntimeError, match="caller iterator failed"):
        cache.put(key, broken())
    assert cache.get(key) == context


def test_excess_file_reader_is_released_before_rejection(tmp_path):
    path = tmp_path / "message.txt"
    path.write_text("Question?\nexcess\nunread\n", encoding="utf-8")
    message = passage("Question?", scope="chat", key="question", role="user")
    key = ContextKey.from_passages("chat", instruction_revision="1", messages=[message])
    original = (ContextItem("message", message),)
    cache = ContextCache(max_entries=2, max_bytes=1000)
    b, c = entry(revision="b"), entry(revision="c")
    assert cache.put(key, original)
    assert cache.put(*b)
    size = cache.size_bytes
    opened, pulled = [], []

    def read():
        with path.open(encoding="utf-8") as stream:
            opened.append(stream)
            pulled.append(stream.readline())
            yield ContextItem("message", replace(message, text=pulled[-1].rstrip("\n")))
            pulled.append(stream.readline())
            yield object()
            pytest.fail("must not pull after the first excess occurrence")

    reader = read()  # Retain the generator so garbage collection cannot release it.
    try:
        with pytest.raises(ValueError, match="too many items"):
            cache.put(key, reader)
        assert opened[0].closed
        assert pulled == ["Question?\n", "excess\n"]
        assert len(cache) == 2 and cache.size_bytes == size
        assert cache.put(*c)
        assert cache.get(key) is None  # Failed replacement did not refresh use.
        assert cache.get(b[0]) == b[1]
        assert cache.get(c[0]) == c[1]
    finally:
        reader.close()


class InsertionReader:
    def __init__(self, items, *, failure=None, cleanup=None):
        self.items = iter(items)
        self.failure = failure
        self.cleanup = cleanup
        self.iter_calls = 0
        self.close_calls = 0
        self.next_calls = 0
        self.primary = None

    def __iter__(self):
        self.iter_calls += 1
        return self

    def __next__(self):
        self.next_calls += 1
        try:
            return next(self.items)
        except StopIteration:
            if self.failure is not None:
                raise self.failure
            raise

    def close(self):
        self.close_calls += 1
        self.primary = sys.exception()
        if self.cleanup is not None:
            return self.cleanup()


class PassageGroup:
    """A container distinct from its acquired, closeable iterator."""

    def __init__(self, name, events, items=(), *, failure=None):
        self.name = name
        self.events = events
        self.acquisitions = 0

        def release():
            events.append((name, "close"))

        self.reader = InsertionReader(items, failure=failure, cleanup=release)

    def __iter__(self):
        self.acquisitions += 1
        assert self.acquisitions == 1, "group must be acquired only once"
        self.events.append((self.name, "open"))
        return self.reader

    def close(self):
        pytest.fail("must close the acquired iterator, not its separate container")


def test_passage_key_finalizes_groups_in_order_and_preserves_unicode_provenance():
    events = []
    rule_source = Source("chat", "policy", "r-e\u0301", "user")
    evidence_source = Source("archive", "note", "r-\U0001f642", "assistant")
    message_source = Source("chat", "reply", "r-3", "assistant")
    rule = Passage(rule_source, 2, 5, "e\u0301!")
    evidence = Passage(evidence_source, 7, 10, "\U0001f642e\u0301")
    message = Passage(message_source, 4, 6, "\u4e2d?")
    groups = {
        "instructions": PassageGroup("instructions", events, [rule]),
        "selected": PassageGroup("selected", events, [evidence, evidence]),
        "messages": PassageGroup("messages", events, [message]),
    }
    key = ContextKey.from_passages("chat", instruction_revision="rules-\u00e9", **groups)
    expected = ContextKey(
        "chat", "rules-\u00e9",
        instructions=(PassageRevision(Source("chat", "policy", "r-e\u0301", "user"), 2, 5),),
        selected=(PassageRevision(Source("archive", "note", "r-\U0001f642", "assistant"), 7, 10),) * 2,
        messages=(PassageRevision(Source("chat", "reply", "r-3", "assistant"), 4, 6),),
    )
    assert key == expected
    assert events == [
        ("instructions", "open"), ("instructions", "close"),
        ("selected", "open"), ("selected", "close"),
        ("messages", "open"), ("messages", "close"),
    ]
    assert all(group.reader.iter_calls == 0 for group in groups.values())
    assert [group.reader.next_calls for group in groups.values()] == [2, 3, 2]
    assert all(group.reader.close_calls == 1 for group in groups.values())
    context = assemble("chat", instructions=[rule], selected=[evidence, evidence],
                       messages=[message], max_items=4, max_bytes=100)
    cache = ContextCache(max_entries=1, max_bytes=2000)
    assert cache.put(key, context)
    assert cache.get(expected) == (
        ContextItem("instruction", rule), ContextItem("evidence", evidence),
        ContextItem("evidence", evidence), ContextItem("message", message),
    )
    prepared = prepare_context_request(
        "chat", cache.get(expected), model="example-model", max_items=4, max_bytes=2000,
    )
    assert [(ref.kind, ref.source, ref.start, ref.end) for ref in prepared.provenance] == [
        ("instruction", rule_source, 2, 5), ("evidence", evidence_source, 7, 10),
        ("evidence", evidence_source, 7, 10), ("message", message_source, 4, 6),
    ]
    assert prepared.payload["instructions"] == "e\u0301!"
    assert [item["role"] for item in prepared.payload["input"]] == ["user", "user", "assistant"]
    assert prepared.payload["input"][-1]["content"][0]["text"] == "\u4e2d?"


@pytest.mark.parametrize("field,value", [("scope", ""), ("scope", None),
                                         ("instruction_revision", " "),
                                         ("instruction_revision", None)])
def test_passage_key_labels_are_validated_before_group_acquisition(field, value):
    events = []
    groups = {name: PassageGroup(name, events) for name in ("instructions", "selected", "messages")}
    labels = dict(scope="chat", instruction_revision="1")
    labels[field] = value
    with pytest.raises(ValueError, match=field):
        ContextKey.from_passages(**labels, **groups)
    assert events == []


@pytest.mark.parametrize("failure", ["passage", "source", "iteration"])
def test_passage_key_failure_closes_reached_group_without_draining_or_opening_next(failure):
    events = []
    iteration_error = KeyboardInterrupt("reader interrupted")
    invalid = Passage(Source("archive", "note", "bad-\ud800", "document"), 0, 1, "x")
    if failure == "iteration":
        selected = PassageGroup("selected", events, [passage()], failure=iteration_error)
    else:
        rejected = object() if failure == "passage" else invalid
        selected = PassageGroup("selected", events, [rejected, passage()])
    messages = PassageGroup("messages", events)
    error = {"passage": TypeError, "source": ValueError, "iteration": KeyboardInterrupt}[failure]
    with pytest.raises(error) as caught:
        ContextKey.from_passages("chat", instruction_revision="1", selected=selected, messages=messages)
    assert events == [("selected", "open"), ("selected", "close")]
    assert selected.reader.close_calls == 1
    assert selected.reader.next_calls == (2 if failure == "iteration" else 1)
    assert caught.value is selected.reader.primary
    if failure == "iteration":
        assert caught.value is iteration_error


@pytest.mark.parametrize("group", ["instructions", "messages"])
def test_passage_key_scope_rejection_does_not_drain_or_acquire_later_groups(group):
    events = []
    groups = {name: PassageGroup(name, events) for name in ("instructions", "selected", "messages")}
    groups[group] = PassageGroup(group, events, [passage(), passage()])
    with pytest.raises(ValueError, match=f"{group} scope must match"):
        ContextKey.from_passages("chat", instruction_revision="1", **groups)
    reached = ["instructions"] if group == "instructions" else ["instructions", "selected", "messages"]
    assert events == [(name, action) for name in reached for action in ("open", "close")]
    assert groups[group].reader.next_calls == 1
    assert all(groups[name].reader.close_calls == 1 for name in reached)


def test_passage_key_does_not_close_an_unacquired_group():
    acquisition_error = RuntimeError("cannot acquire reader")

    class Unacquired:
        def __iter__(self):
            raise acquisition_error

        def close(self):
            pytest.fail("unacquired container must remain untouched")

    events = []
    instructions = PassageGroup("instructions", events)
    messages = PassageGroup("messages", events)
    with pytest.raises(RuntimeError) as caught:
        ContextKey.from_passages("chat", instruction_revision="1", instructions=instructions,
                                 selected=Unacquired(), messages=messages)
    assert caught.value is acquisition_error
    assert events == [("instructions", "open"), ("instructions", "close")]


@pytest.mark.parametrize("primary_failure", [None, "conversion", "iteration"])
def test_passage_key_cleanup_failure_is_visible_and_preserves_primary_identity(primary_failure):
    cleanup_error = RuntimeError("release failed")
    iteration_error = KeyboardInterrupt("reader interrupted")
    events = []

    def fail_cleanup():
        raise cleanup_error

    reader = InsertionReader(
        [object()] if primary_failure == "conversion" else [passage()],
        failure=iteration_error if primary_failure == "iteration" else None,
        cleanup=fail_cleanup,
    )
    messages = PassageGroup("messages", events)
    with pytest.raises(BaseException) as caught:
        ContextKey.from_passages("chat", instruction_revision="1", selected=reader, messages=messages)
    assert reader.iter_calls == 1
    assert reader.close_calls == 1 and events == []
    if primary_failure is None:
        assert caught.value is cleanup_error
    else:
        assert caught.value is reader.primary
        assert caught.value.__cause__ is cleanup_error
        if primary_failure == "iteration":
            assert caught.value is iteration_error
        else:
            assert type(caught.value) is TypeError


@pytest.mark.parametrize("kind", ["coroutine", "generator", "async-generator", "awaitable"])
@pytest.mark.parametrize("definition", [False, True], ids=["result", "definition"])
def test_passage_key_rejects_deferred_cleanup_without_driving_it(kind, definition):
    entered = []

    async def coroutine():
        entered.append("coroutine")

    def generator():
        entered.append("generator")
        yield

    async def async_generator():
        entered.append("async-generator")
        yield

    class Awaitable:
        def __await__(self):
            entered.append("awaitable")
            yield

    factory = {"coroutine": coroutine, "generator": generator,
               "async-generator": async_generator, "awaitable": Awaitable}[kind]
    reader = InsertionReader([passage()])
    reader.close = factory if definition else lambda: factory()
    events = []
    with pytest.raises(TypeError, match="cleanup must be synchronous"):
        ContextKey.from_passages("chat", instruction_revision="1", selected=reader,
                                 messages=PassageGroup("messages", events))
    assert entered == [] and events == []


def test_direct_key_constructor_keeps_caller_owned_revision_iterator_contract():
    reader = InsertionReader([PassageRevision(Source("chat", "note", "1", "user"), 2, 4)])
    key = ContextKey("chat", "1", messages=reader)
    assert key.messages == (PassageRevision(Source("chat", "note", "1", "user"), 2, 4),)
    assert reader.close_calls == 0


@pytest.mark.parametrize("case", [
    "missing", "excess", "mismatch", "invalid-unicode", "wrong-type", "iteration",
])
def test_acquired_reader_closes_once_on_admission_failure(populated_cache, case):
    cache, candidates, _, size = populated_cache
    key, context = candidates[0]
    failure = RuntimeError("reader interrupted")
    invalid = replace(context[0], passage=replace(context[0].passage, text="x\ud800!!!"))
    items, error, message, pulls = {
        "missing": ([], ValueError, "missing items", 1),
        "excess": ([context[0], object(), object()], ValueError, "too many items", 2),
        "mismatch": ([replace(context[0], kind="message")], ValueError, "kind, source or range", 1),
        "invalid-unicode": ([invalid], ValueError, "Unicode scalar", 1),
        "wrong-type": ([object()], TypeError, "ContextItem", 1),
        "iteration": ([context[0]], RuntimeError, "reader interrupted", 2),
    }[case]
    reader = InsertionReader(items, failure=failure if case == "iteration" else None)
    with pytest.raises(error, match=message) as caught:
        cache.put(key, reader)
    assert reader.close_calls == 1 and reader.next_calls == pulls
    assert caught.value is reader.primary
    if case == "iteration":
        assert caught.value is failure
    assert len(cache) == 2 and cache.size_bytes == 2 * size
    assert_next_insertion_evicts_a(populated_cache)


@pytest.mark.parametrize("limits, retained", [
    (dict(max_entries=2, max_bytes=1000), True),
    (dict(max_entries=0, max_bytes=1000), False),
    (dict(max_entries=2, max_bytes=0), False),
    (dict(max_entries=2, max_bytes=1), False),
])
def test_acquired_reader_closes_once_before_retention_or_capacity_return(limits, retained):
    cache = ContextCache(**limits)
    key, context = entry()

    def before_mutation():
        assert len(cache) == cache.size_bytes == 0
        assert cache.get(key) is None

    reader = InsertionReader(context, cleanup=before_mutation)
    assert cache.put(key, reader) is retained
    assert reader.close_calls == 1
    assert reader.next_calls == 2
    assert cache.get(key) == (context if retained else None)


def test_reader_release_preserves_exact_unicode_groups_and_charge(tmp_path):
    rule = passage("Garde café.", scope="chat", key="policy", revision="adopté-2", role="user")
    quote = passage("証拠🙂", scope="archive", key="note", revision="保存-3")
    message = passage("Où e\u0301?", scope="chat", key="question", revision="送信-4", role="user")
    groups = dict(instructions=[rule], selected=[quote, quote], messages=[message])
    key = ContextKey.from_passages("chat", instruction_revision="accepté-5", **groups)
    expected = (
        ContextItem("instruction", rule), ContextItem("evidence", quote),
        ContextItem("evidence", quote), ContextItem("message", message),
    )
    wire = (
        '["chat","accepté-5",[["instruction","chat","policy","adopté-2","user",0,11,"Garde café."],'
        '["evidence","archive","note","保存-3","document",0,3,"証拠🙂"],'
        '["evidence","archive","note","保存-3","document",0,3,"証拠🙂"],'
        '["message","chat","question","送信-4","user",0,6,"Où e\u0301?"]]]'
    ).encode("utf-8")
    path = tmp_path / "passages.txt"
    path.write_text("\n".join(item.passage.text for item in expected), encoding="utf-8")
    opened = []

    def read():
        with path.open(encoding="utf-8") as stream:
            opened.append(stream)
            for item, line in zip(expected, stream):
                yield replace(item, passage=replace(item.passage, text=line.rstrip("\n")))

    reader = InsertionReader(read())
    cache = ContextCache(max_entries=1, max_bytes=len(wire))
    assert cache.put(key, reader) is True
    assert reader.close_calls == 1 and opened[0].closed
    assert cache.size_bytes == len(wire)
    exact_key = ContextKey.from_passages("chat", instruction_revision="accepté-5", **groups)
    result = cache.get(exact_key)
    assert result == expected and isinstance(result, tuple)
    assert cache.get(replace(exact_key, instruction_revision="accepté-6")) is None
    assert cache.get(replace(exact_key, selected=exact_key.selected[:1])) is None


def test_only_successfully_acquired_iterator_is_closed():
    key, context = entry()
    cache = ContextCache(max_entries=1, max_bytes=1000)
    reader = InsertionReader(context)
    acquisition_error = RuntimeError("cannot acquire reader")

    class Input:
        acquisitions = 0
        fail = False

        def __iter__(self):
            self.acquisitions += 1
            if self.fail:
                raise acquisition_error
            return reader

        def close(self):
            pytest.fail("the input container was not acquired")

    values = Input()
    with pytest.raises(TypeError, match="ContextKey"):
        cache.put(None, values)
    assert values.acquisitions == reader.close_calls == 0
    values.fail = True
    with pytest.raises(RuntimeError) as caught:
        cache.put(key, values)
    assert caught.value is acquisition_error
    assert reader.close_calls == 0
    values.fail = False
    assert cache.put(key, values)
    assert reader.close_calls == 1
    # Ordinary iterators without close remain supported, including empty input.
    assert cache.put(key, iter(context))
    assert cache.put(ContextKey("chat", "empty"), iter(()))


@pytest.mark.parametrize("primary_failure", [None, "admission", "iteration"])
@pytest.mark.parametrize("observe_value", [False, True], ids=["lru", "previous-value"])
def test_cleanup_failure_preserves_replacement_and_primary_exception(
    populated_cache, primary_failure, observe_value,
):
    cache, candidates, expected, size = populated_cache
    key, context = candidates[0]
    cleanup_error = RuntimeError("reader release failed")
    iteration_error = KeyboardInterrupt("reader interrupted")

    def fail_cleanup():
        assert cache.size_bytes == 2 * size and len(cache) == 2
        raise cleanup_error

    replacement = replace(context[0], passage=replace(context[0].passage, text="other"))
    reader = InsertionReader(
        [replacement, object()] if primary_failure == "admission" else [replacement],
        failure=iteration_error if primary_failure == "iteration" else None,
        cleanup=fail_cleanup,
    )
    with pytest.raises(BaseException) as caught:
        cache.put(key, reader)
    assert reader.close_calls == 1
    if primary_failure is None:
        assert caught.value is cleanup_error
    else:
        assert caught.value is reader.primary
        assert caught.value.__cause__ is cleanup_error
        if primary_failure == "iteration":
            assert caught.value is iteration_error
        else:
            assert type(caught.value) is ValueError
            assert str(caught.value) == "context does not match key: too many items"
    assert cache.size_bytes == 2 * size and len(cache) == 2
    if observe_value:
        assert cache.get(key) == expected[0]
        assert cache.get(candidates[1][0]) == expected[1]
    else:
        assert_next_insertion_evicts_a(populated_cache)


@pytest.mark.parametrize("kind", ["coroutine", "generator", "async-generator"])
@pytest.mark.parametrize("callable_object", [False, True], ids=["method", "callable-object"])
def test_deferred_cleanup_definitions_are_rejected_without_entering_body(
    populated_cache, kind, callable_object,
):
    cache, candidates, _, _ = populated_cache
    entered = []

    async def coroutine(self):
        entered.append("coroutine")

    def generator(self):
        entered.append("generator")
        yield

    async def async_generator(self):
        entered.append("async-generator")
        yield

    definition = {
        "coroutine": coroutine, "generator": generator, "async-generator": async_generator,
    }[kind]
    if callable_object:
        class Deferred:
            __call__ = definition

        close = Deferred()
    else:
        close = definition

    class Reader(InsertionReader):
        pass

    Reader.close = close
    reader = Reader(candidates[0][1])
    with pytest.raises(TypeError, match="context cache input cleanup must be synchronous"):
        cache.put(candidates[0][0], reader)
    assert entered == []
    assert_next_insertion_evicts_a(populated_cache)


@pytest.mark.parametrize("kind", ["coroutine", "generator", "async-generator", "awaitable"])
def test_deferred_cleanup_results_are_rejected_without_running_them(populated_cache, kind):
    cache, candidates, _, _ = populated_cache
    entered = []

    async def coroutine():
        entered.append("coroutine")

    def generator():
        entered.append("generator")
        yield

    async def async_generator():
        entered.append("async-generator")
        yield

    class Awaitable:
        def __await__(self):
            entered.append("awaitable")
            yield

    result = {
        "coroutine": coroutine, "generator": generator,
        "async-generator": async_generator, "awaitable": Awaitable,
    }[kind]()
    reader = InsertionReader(candidates[0][1], cleanup=lambda: result)
    with pytest.raises(TypeError, match="context cache input cleanup must be synchronous"):
        cache.put(candidates[0][0], reader)
    assert reader.close_calls == 1
    assert entered == []
    assert_next_insertion_evicts_a(populated_cache)


def test_suspended_cleanup_result_is_not_driven_or_closed(populated_cache):
    cache, candidates, _, _ = populated_cache
    finalized = []

    def cleanup():
        try:
            yield
        finally:
            finalized.append(True)

    result = cleanup()
    next(result)
    reader = InsertionReader(candidates[0][1], cleanup=lambda: result)
    try:
        with pytest.raises(TypeError, match="cleanup must be synchronous"):
            cache.put(candidates[0][0], reader)
        assert reader.close_calls == 1 and finalized == []
        assert_next_insertion_evicts_a(populated_cache)
    finally:
        result.close()


@pytest.fixture
def populated_cache():
    cache = ContextCache(max_entries=2, max_bytes=1000)
    candidates = [entry(revision=revision) for revision in ("a", "b", "c")]
    expected = [
        (ContextItem("evidence", Passage(
            Source("archive", "note", revision, "document"), 0, 5, "quote",
        )),)
        for revision in ("a", "b", "c")
    ]
    size = len(b'["chat","rules-1",[["evidence","archive","note","a","document",0,5,"quote"]]]')
    for (key, context), value in zip(candidates[:2], expected[:2]):
        assert context == value
        assert cache.put(key, context)
        assert cache.get(key) == value
    assert len(cache) == 2
    assert cache.size_bytes == 2 * size
    # Public operations above establish a, b as the independent LRU order.
    return cache, candidates, expected, size


def assert_next_insertion_evicts_a(state):
    cache, candidates, expected, size = state
    assert len(cache) == 2
    assert cache.size_bytes == 2 * size
    # Do not read any cached values before insertion: get would change the order.
    assert cache.put(*candidates[2])
    assert cache.get(candidates[0][0]) is None
    assert cache.get(candidates[1][0]) == expected[1]
    assert cache.get(candidates[2][0]) == expected[2]
    assert len(cache) == 2
    assert cache.size_bytes == 2 * size


def test_oversized_insertion_preserves_values_charges_and_lru(populated_cache):
    cache, candidates, _, _ = populated_cache
    huge_key = replace(candidates[0][0], instruction_revision="\U0001f642" * 10_000)
    assert cache.put(huge_key, candidates[0][1]) is False
    assert_next_insertion_evicts_a(populated_cache)


@pytest.mark.parametrize("observe_value", [False, True], ids=["lru", "previous-value"])
def test_oversized_replacement_does_not_refresh_use_or_evict_other_entries(observe_value):
    selected = passage("x" * 500, revision="a")
    key = ContextKey.from_passages("chat", instruction_revision="rules-1", selected=[selected])
    old_context = (ContextItem("evidence", selected),)
    b, c = entry(revision="b"), entry(revision="c")
    cache = ContextCache(max_entries=2, max_bytes=800)
    assert cache.put(key, old_context)
    assert cache.put(*b)
    old_size = len(b'["chat","rules-1",[["evidence","archive","note","a","document",0,500,""]]]') + 500
    small_size = len(b'["chat","rules-1",[["evidence","archive","note","b","document",0,5,"quote"]]]')
    assert cache.size_bytes == old_size + small_size
    # Reused revisions are caller errors, but even this same-key/range attempt
    # must preserve the old entry and its LRU position on capacity rejection.
    oversized = (ContextItem("evidence", replace(selected, text="\U0001f642" * 500)),)
    assert cache.put(key, oversized) is False
    assert len(cache) == 2 and cache.size_bytes == old_size + small_size
    if observe_value:
        assert cache.get(key) == old_context
        assert cache.get(key)[0].passage is selected
        assert cache.get(b[0]) == b[1]
        return
    assert cache.put(*c) is True
    assert cache.get(key) is None
    assert cache.get(b[0]) == b[1]
    assert cache.get(c[0]) == c[1]


@pytest.mark.parametrize("limits", [
    None,
    dict(max_entries=0, max_bytes=1_000),
    dict(max_entries=2, max_bytes=0),
    dict(max_entries=2, max_bytes=1),
])
@pytest.mark.parametrize("failure", [
    "item", "body", "label", "mismatch", "iterator", "missing", "excess",
])
def test_oversized_valid_prefix_still_validates_the_entire_input(populated_cache, limits, failure):
    first = passage("\U0001f642" * 10_000)
    second = passage("valid", key="private-label-marker")
    key = ContextKey.from_passages("chat", instruction_revision="i", selected=[first, second])
    valid = [ContextItem("evidence", first), ContextItem("evidence", second)]
    inputs = valid.copy()
    error, message = ValueError, "does not match key"
    if failure == "item":
        inputs[1] = object()
        error, message = TypeError, "context must contain ContextItem values"
    elif failure == "body":
        inputs[1] = ContextItem("evidence", replace(second, text="x\ud800!!!"))
        message = "context body must contain only Unicode scalar values"
    elif failure == "label":
        inputs[1] = ContextItem("evidence", replace(
            second, source=replace(second.source, key="private-label-marker\udfff"),
        ))
        message = "source key must contain only Unicode scalar values"
    elif failure == "mismatch":
        inputs[1] = ContextItem("message", second)
    elif failure == "iterator":
        error, message = RuntimeError, "caller iterator failed"
    elif failure == "missing":
        inputs.pop()
    else:
        inputs.append(object())
    visited = []
    iterator_failure = RuntimeError("caller iterator failed")

    def occurrences():
        for index, item in enumerate(inputs):
            visited.append(index)
            yield item
        if failure == "iterator":
            raise iterator_failure
        if failure == "excess":
            pytest.fail("cache consumed more than the expected count plus one")

    cache = populated_cache[0] if limits is None else ContextCache(**limits)
    with pytest.raises(error, match=message) as caught:
        cache.put(key, occurrences())
    if failure == "iterator":
        assert caught.value is iterator_failure
    assert visited == list(range(len(inputs)))
    if limits is None:
        assert_next_insertion_evicts_a(populated_cache)
    else:
        assert len(cache) == cache.size_bytes == 0
    assert valid[0].passage is first and valid[1].passage is second
    diagnostic = "".join(traceback.format_exception(caught.value))
    assert "private-label-marker" not in diagnostic
    assert "UnicodeEncodeError" not in diagnostic


@pytest.mark.parametrize("bad", ["\ud800", "\udfff", "\ud83d\ude42"])
def test_large_direct_body_rejects_late_surrogates_without_payloads(populated_cache, bad):
    cache, candidates, _, _ = populated_cache
    body = "private-body-marker" + "x" * 200_000 + bad + "!"
    source = Source("archive", "private-label-marker", "r1", "document")
    selected = Passage(source, 0, len(body), body)
    key = ContextKey.from_passages("chat", instruction_revision="i", selected=[selected])
    context = (ContextItem("evidence", selected),)
    with pytest.raises(ValueError) as caught:
        cache.put(key, context)
    assert type(caught.value) is ValueError
    assert caught.value.args == ("context body must contain only Unicode scalar values",)
    assert caught.value.__cause__ is caught.value.__context__ is None
    diagnostic = "".join(traceback.format_exception(caught.value))
    for marker in ("private-body-marker", "private-label-marker", "UnicodeEncodeError"):
        assert marker not in diagnostic
    assert context[0].passage.text is body and body.endswith(bad + "!")
    assert cache.get(key) is None
    assert_next_insertion_evicts_a(populated_cache)


@pytest.mark.parametrize("bad", ["\ud800", "\udfff", "\ud83d\ude42"])
@pytest.mark.parametrize("field", ["scope", "instruction_revision"])
@pytest.mark.parametrize("factory", [False, True], ids=["direct", "from_passages"])
def test_key_labels_reject_surrogates_before_opening_any_group(
    populated_cache, bad, field, factory,
):
    class Unreadable:
        def __iter__(self):
            pytest.fail("key labels must be admitted before opening any group")

    labels = dict(scope="chat", instruction_revision="rules-1")
    labels[field] = f"private-label-{bad}"
    groups = {name: Unreadable() for name in ("instructions", "selected", "messages")}
    construct = ContextKey.from_passages if factory else ContextKey
    with pytest.raises(ValueError) as caught:
        construct(**labels, **groups)
    assert str(caught.value) == f"{field} must contain only Unicode scalar values"
    assert caught.value.__context__ is None
    assert_next_insertion_evicts_a(populated_cache)


@pytest.mark.parametrize("bad", ["\ud800", "\udfff", "\ud83d\ude42"])
@pytest.mark.parametrize("field", ["scope", "key", "revision", "role"])
@pytest.mark.parametrize("boundary", ["direct", "from_passage", "instructions", "selected", "messages"])
def test_source_labels_reject_surrogates_at_reusable_reference_boundaries(
    populated_cache, bad, field, boundary,
):
    source = replace(Source("chat", "note", "r1", "document"), **{field: f"private-label-{bad}"})
    # Original value constructors remain usable; cache admission owns this rule.
    original = Passage(source, 0, 5, "quote")
    with pytest.raises(ValueError) as caught:
        if boundary == "direct":
            PassageRevision(source, 0, 5)
        elif boundary == "from_passage":
            PassageRevision.from_passage(original)
        else:
            ContextKey.from_passages(
                "chat", instruction_revision="rules-1", **{boundary: [original]},
            )
    assert str(caught.value) == f"source {field} must contain only Unicode scalar values"
    assert caught.value.__context__ is None
    assert_next_insertion_evicts_a(populated_cache)


@pytest.mark.parametrize("bad", ["\ud800", "\udfff", "\ud83d\ude42"])
@pytest.mark.parametrize("replacement", [False, True], ids=["insertion", "replacement"])
def test_invalid_body_is_payload_free_and_preserves_size_and_lru(
    populated_cache, bad, replacement,
):
    cache, candidates, _, _ = populated_cache
    key = candidates[0 if replacement else 2][0]
    ref = key.selected[0]
    # Supply ContextItem directly so assembly validation cannot hide cache defects.
    body = f"x{bad}".ljust(5, "!")
    item = ContextItem("evidence", Passage(ref.source, ref.start, ref.end, body))
    with pytest.raises(ValueError) as caught:
        cache.put(key, [item])
    assert type(caught.value) is ValueError
    assert caught.value.args == ("context body must contain only Unicode scalar values",)
    assert caught.value.__context__ is caught.value.__cause__ is None
    assert "UnicodeEncodeError" not in "".join(traceback.format_exception(caught.value))
    assert_next_insertion_evicts_a(populated_cache)


def test_invalid_body_replacement_keeps_previous_value(populated_cache):
    cache, candidates, expected, size = populated_cache
    key = candidates[0][0]
    ref = key.selected[0]
    invalid = ContextItem("evidence", Passage(ref.source, 0, 5, "x\ud800!!!"))
    with pytest.raises(ValueError, match="^context body must contain only Unicode scalar values$"):
        cache.put(key, [invalid])
    assert cache.get(key) == expected[0]
    assert cache.get(candidates[1][0]) == expected[1]
    assert len(cache) == 2
    assert cache.size_bytes == 2 * size


@pytest.mark.parametrize("limits", [
    dict(max_entries=0, max_bytes=1000), dict(max_entries=2, max_bytes=0),
])
def test_invalid_body_is_not_a_capacity_rejection(limits):
    cache = ContextCache(**limits)
    key, context = entry()
    invalid = replace(context[0], passage=replace(context[0].passage, text="x\ud800!!!"))
    with pytest.raises(ValueError, match="^context body must contain only Unicode scalar values$"):
        cache.put(key, [invalid])
    assert cache.put(key, context) is False
    assert len(cache) == cache.size_bytes == 0


@pytest.mark.parametrize("name,value", [("max_entries", -1), ("max_entries", True),
                                        ("max_bytes", -1), ("max_bytes", 1.5)])
def test_capacity_limits_require_nonnegative_integers(name, value):
    with pytest.raises(ValueError, match=name):
        ContextCache(**{**dict(max_entries=1, max_bytes=100), name: value})


@pytest.mark.parametrize("group", ["instructions", "messages"])
def test_key_rejects_foreign_governing_inputs_and_messages(group):
    with pytest.raises(ValueError, match="scope must match"):
        ContextKey.from_passages("chat", instruction_revision="1", **{group: [passage()]})


def test_invalid_keys_and_ranges_fail_at_the_public_boundary():
    source = Source("chat", "note", "1", "user")
    for start, end in [(-1, 1), (2, 1), (True, 1), (0, 1.5)]:
        with pytest.raises(ValueError):
            PassageRevision(source, start, end)
    with pytest.raises(TypeError, match="Source"):
        PassageRevision(None, 0, 0)
    with pytest.raises(TypeError, match="Passage"):
        ContextKey.from_passages("chat", instruction_revision="1", selected=[None])
    with pytest.raises(TypeError, match="PassageRevision"):
        ContextKey("chat", "1", selected=[passage()])
    for changes in [dict(scope=""), dict(instruction_revision=" ")]:
        with pytest.raises(ValueError):
            ContextKey(**{**dict(scope="chat", instruction_revision="1"), **changes})
    cache = ContextCache(max_entries=1, max_bytes=100)
    for operation in [cache.get, cache.invalidate]:
        with pytest.raises(TypeError, match="ContextKey"):
            operation({"scope": "chat"})
    with pytest.raises(TypeError, match="ContextKey"):
        cache.put({}, [])


def test_bound_plan_keeps_pins_effects_and_recent_positions_and_charges_bodies():
    binding = ConversationBinding("proj\u00e9ct", "chat", 0)
    authority = Authority(binding.project_scope)
    quote = passage("note")
    effect = passage("done", scope=binding.project_scope, role="tool")
    local = passage("read", scope="chat", role="tool")
    history = passage("last", scope="chat", role="assistant")
    current = passage("say\n", scope="chat", role="user")
    pins = tuple(map(PassageRevision.from_passage, (quote, quote, effect)))
    inputs = dict(authority=authority, required_effects=(local,), recent=(history,), current_input=current)
    prepared = prepare_conversation_context(
        binding, **inputs, model="example", max_items=6, max_bytes=500, max_request_bytes=4096,
        selected=tuple(map(OptionalEvidence, (quote, quote, effect, passage("omitted")))),
    )
    items = prepared.plan.items
    assert prepared.origins == ("selected", "selected", "selected", "required_effect", "recent", "current_input")
    assert tuple(item.passage for item in items) == (quote, quote, effect, local, history, current)
    key = ContextKey.from_conversation(binding, selected=pins, **inputs)
    rows = [[item.kind, item.passage.source.scope, "note", "r1", item.passage.source.role,
             0, 4, item.passage.text] for item in items]
    charge = len(json.dumps(["chat", "0", binding.project_scope, 0, 3, ["read", "last", "say\n"], rows],
                            ensure_ascii=False, separators=(",", ":")).encode())
    cache = ContextCache(max_entries=2, max_bytes=charge)
    assert cache.put(key, items) and cache.size_bytes == charge
    assert not ContextCache(max_entries=2, max_bytes=charge - 1).put(key, items)
    for change in (
        {"selected": pins[:2], "required_effects": (effect, local)},
        {"selected": pins[::-1]}, {"selected": pins[1:]},
        {"recent": (replace(history, text="next"),)},
        {"required_effects": (replace(local, text="sent"),)},
    ):
        other = ContextKey.from_conversation(binding, **{**inputs, "selected": pins, **change})
        assert cache.get(other) is None
    for index in (3, 4, 5):
        changed = replace(items[index], passage=replace(items[index].passage, text="swap"))
        reader = InsertionReader((*items[:index], changed, *items[index + 1:]))
        with pytest.raises(ValueError, match="body"):
            cache.put(key, reader)
        assert reader.close_calls == 1 and reader.next_calls == index + 1
        assert cache.size_bytes == charge and cache.get(key) == items
    assert cache.invalidate(key) and cache.size_bytes == 0 and cache.get(key) is None


class FoldedText(str):
    def __eq__(self, other):
        return isinstance(other, str) and self.casefold() == other.casefold()

    def __ne__(self, other):
        return not self == other

    def __hash__(self):
        return hash(self.casefold())


def test_bound_cache_matches_literal_labels_and_required_text():
    def inputs(string, project="Project", session="Chat", revision="R1", role="Tool",
               status="Unknown", prompt="explain path"):
        binding = ConversationBinding(string(project), string(session), 0)
        effect = Passage(Source(string(session), string("verify:CI"), string(revision), string(role)),
                         0, 7, string(status))
        current = Passage(Source(string(session), "prompt", "current", "user"), 0, 12, string(prompt))
        return dict(binding=binding, authority=Authority(string(project)), required_effects=(effect,),
                    current_input=current)

    def prepare(values):
        return prepare_conversation_context(**values, model="demo", max_items=2, max_bytes=100,
                                            max_request_bytes=1024)

    cache = ContextCache(max_entries=2, max_bytes=4096)
    key = ContextKey.from_conversation(**inputs(FoldedText))
    items = prepare(inputs(str)).plan.items
    assert cache.put(key, items)
    assert cache.get(ContextKey.from_conversation(**inputs(str))) == items
    for change in ({"project": "project"}, {"session": "chat"}, {"revision": "r1"},
                   {"role": "tool"}, {"status": "unknown"}):
        assert cache.get(ContextKey.from_conversation(**inputs(FoldedText, **change))) is None
    with pytest.raises(ValueError, match="authority scope"):
        ContextKey.from_conversation(**{**inputs(FoldedText), "authority": Authority("project")})
    with pytest.raises(ValueError, match="scope must match"):
        ContextKey.from_conversation(**{**inputs(FoldedText), "recent": (
            passage("before", scope="chat", role="assistant"),
        )})
    for change in ({"status": "unknown"}, {"prompt": "explain PATH"}):
        with pytest.raises(ValueError, match="body"):
            cache.put(key, prepare(inputs(FoldedText, **change)).plan.items)
    edited = inputs(FoldedText, prompt="explain PATH")
    edited_key = ContextKey.from_conversation(**edited)
    assert cache.get(edited_key) is None
    cold = prepare(inputs(str, prompt="explain PATH"))
    assert cache.put(edited_key, prepare(edited).plan.items)
    recovered = cache.get(ContextKey.from_conversation(**inputs(str, prompt="explain PATH")))
    warm = prepare({**edited, "current_input": recovered[-1].passage})
    assert json.dumps(warm.request.payload) == json.dumps(cold.request.payload)
    assert str(warm.request.payload["input"][-1]["content"][0]["text"]) == "explain PATH"


def test_wrong_required_occurrence_preserves_entries_charge_and_recency():
    prompt = passage("Version?", scope="chat", role="user")

    def candidate(identity):
        effect = passage("unknown", scope="project", key=FoldedText(identity), role="tool")
        key = ContextKey.from_conversation(ConversationBinding("project", "chat", 0),
                                           authority=Authority("project"), required_effects=(effect,),
                                           current_input=prompt)
        return key, (ContextItem("evidence", effect), ContextItem("message", prompt))

    upper, upper_items = candidate("verify:CI")
    lower, lower_items = candidate("verify:ci")
    cache = ContextCache(max_entries=2, max_bytes=4096)
    assert cache.put(upper, upper_items) and cache.put(lower, lower_items)
    charge = cache.size_bytes
    with pytest.raises(ValueError, match="source"):
        cache.put(upper, lower_items)
    assert len(cache) == 2 and cache.size_bytes == charge
    assert str(cache.get(upper)[0].passage.source.key) == "verify:CI"
    assert str(cache.get(lower)[0].passage.source.key) == "verify:ci"
    with pytest.raises(ValueError, match="source"):
        cache.put(upper, lower_items)
    assert cache.put(*candidate("verify:other"))
    assert cache.get(upper) is None
    assert str(cache.get(lower)[0].passage.source.key) == "verify:ci"
    assert cache.put(upper, upper_items)
    assert cache.invalidate(lower) and cache.get(lower) is None
    assert str(cache.get(upper)[0].passage.source.key) == "verify:CI"


def test_bound_revision_misses_after_return_to_empty_authority():
    empty = Authority("project")
    rule = passage("Use Python", scope="project", role="user")
    decision = passage("Yes", scope="project", key="approval", role="user")
    active = adopt(empty, propose(empty, "runtime", rule), decision=decision,
                   current_record=Record(rule.source, rule.text))
    revoked = revoke(active, "runtime", decision=decision, expected_revision=1)
    prompt = passage("Which?", scope="chat", role="user")

    def key(authority):
        return ContextKey.from_conversation(ConversationBinding("project", "chat", authority.revision),
                                            authority=authority, current_input=prompt)

    cache = ContextCache(max_entries=2, max_bytes=1024)
    assert cache.put(key(empty), (ContextItem("message", prompt),))
    assert empty.instructions == revoked.instructions == ()
    assert cache.get(key(revoked)) is None


def test_bound_key_releases_failed_effect_reader_before_history():
    events = []
    current = passage("now", scope="chat", role="user")
    effects = PassageGroup("effects", events, [current, passage(), current])
    history = PassageGroup("recent", events)
    with pytest.raises(ValueError, match="scope"):
        ContextKey.from_conversation(ConversationBinding("rules", "chat", 0), authority=Authority("rules"),
                                     required_effects=effects, recent=history, current_input=current)
    assert events == [("effects", "open"), ("effects", "close")]
    assert effects.reader.next_calls == 2


def test_installed_wheel_runs_documented_cache_example_outside_checkout(tmp_path):
    root = Path(__file__).resolve().parents[1]
    wheels = tmp_path / "wheels"
    target = tmp_path / "installed"

    def run(*args):
        result = subprocess.run(
            [sys.executable, *map(str, args)], cwd=tmp_path,
            capture_output=True, text=True, encoding="utf-8", timeout=120,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        return result.stdout

    run("-m", "pip", "wheel", "--no-index", "--no-deps", "--no-build-isolation",
        "--wheel-dir", wheels, root)
    wheel, = wheels.glob("*.whl")
    run("-m", "pip", "install", "--no-index", "--no-deps", "--target", target, wheel)
    guide = (root / "docs/context-cache.md").read_text(encoding="utf-8")
    example = guide.split("```python\n", 1)[1].split("```", 1)[0]
    probe = """
import json
from pathlib import Path
import sys
sys.path.insert(0, sys.argv[1])
import plaino.context_cache as module
exec(sys.argv[2])
print(json.dumps({
    "module": str(Path(module.__file__).resolve()),
    "context": [(item.kind, item.passage.source.revision, item.passage.text) for item in context],
    "entries_after_invalidation": len(cache),
}))
"""
    result = json.loads(run("-I", "-X", "utf8", "-c", probe, target, example))
    assert Path(result["module"]).is_relative_to(target)
    assert result["context"] == [["evidence", "saved-3", "Keep café."]]
    assert result["entries_after_invalidation"] == 0


def test_installed_governed_cache_reuse_across_cli_and_host(tmp_path, installed_cli, provider):
    _, target = installed_cli
    endpoint, requests, replies = provider
    answers = ("Ready.", "Compared.", "Current Python 3.14")
    replies.extend(sse_reply(sse_wire(stream_events(answer))) for answer in answers)

    def run(*args):
        result = subprocess.run(
            [sys.executable, "-B", "-P", "-S", "-W", "error", "-X", "utf8", *args],
            cwd=tmp_path, capture_output=True, encoding="utf-8", timeout=30,
            env={**os.environ, "PYTHONPATH": str(target), "OPENAI_API_KEY": "offline-cache-fixture",
                 "NO_PROXY": "127.0.0.1"},
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert result.stderr == ""
        return result.stdout

    cli = ("-m", "plaino.cli", "--base-url", endpoint, "--model", "demo", "--durable-stream",
           "--state", "governed.sqlite", "--session-id", "chat", "--project-scope", "project",
           "--governing-state", "rules.sqlite")
    setup = '''
import os, sys
from pathlib import Path
from plaino import context_cache
from plaino.authority import Authority, propose
from plaino.context import Passage, Record, Source, select
from plaino.governing_state import GoverningStore

assert Path(context_cache.__file__).resolve().is_relative_to(os.environ["PYTHONPATH"])

def adopt(revision, text):
    rules = GoverningStore("rules.sqlite")
    source = Source("project", "guide", str(revision), "user")
    original = Record(source, text)
    proposal = propose(rules.load("project"), "python", select(original, start=0, end=len(text)))
    rules.record_proposal(str(revision), proposal, original_record=original)
    rules.adopt("project", str(revision), expected_revision=revision - 1, current_record=original,
                decision=Passage(Source("project", "accept", str(revision), "user"), 0, 3, "Yes"))
'''
    run("-c", setup + 'adopt(1, "Use Python 3.13")')
    assert run(*cli, "Ready?") == "Ready.\n"
    assert len(requests) == 1
    host = '''
from contextlib import closing
from dataclasses import replace
import sqlite3
from plaino.context_budget import OptionalEvidence
from plaino.context_cache import ContextCache, ContextKey, PassageRevision
from plaino.conversation_context import ConversationBinding, prepare_conversation_context
from plaino.responses import ResponsesClient
from plaino.session import prepare_conversation_history
from plaino.store import TurnStore
from plaino.streaming_store import DurableStreamingTurnRunner

def rejects(operation):
    try:
        operation()
    except ValueError:
        return
    raise AssertionError("expected rejection")

def snapshot():
    authority = GoverningStore("rules.sqlite", read_only=True).load("project")
    with TurnStore("governed.sqlite", read_only=True) as turns:
        history = prepare_conversation_history(turns.messages("chat"))
    recent = tuple(Passage(Source("chat", f"message-{index}", "published", item["role"]),
                           0, len(item["content"]), item["content"]) for index, item in enumerate(history))
    return dict(binding=ConversationBinding("project", "chat", authority.revision),
                authority=authority, recent=recent, current_input=prompt)

def prepare(inputs, quote):
    return prepare_conversation_context(**inputs, selected=(OptionalEvidence(quote),),
                                        model="demo", max_items=8, max_bytes=1024, max_request_bytes=4096)

def remember():
    record = Record(Source("archive", "notes", "saved", "assistant"), "Old: Use Python 3.13.")
    quote = select(record, start=5, end=20)
    pins = (PassageRevision.from_passage(quote),)
    first = snapshot()
    old = ContextKey.from_conversation(**first, selected=pins)
    preview = prepare(first, quote)
    assert cache.put(old, preview.plan.items)
    adopt(2, "Use Python 3.14")
    corrected = snapshot()
    rejects(lambda: ContextKey.from_conversation(**{**first, "authority": corrected["authority"]}))
    key = ContextKey.from_conversation(**corrected, selected=pins)
    assert cache.get(key) is None and cache.get(old) == preview.plan.items
    with TurnStore("governed.sqlite") as turns:
        runner = DurableStreamingTurnRunner(client, turns)
        rejects(lambda: runner.run("chat", prompt.text, model="demo", prepared_context=preview,
                                   authority=corrected["authority"]))
    assert cache.invalidate(old)
    admitted = prepare(corrected, quote).plan.items
    assert cache.put(key, admitted)
    for index, text in ((0, "Use Python 3.12"), (2, "Other?"), (4, "send")):
        swap = replace(admitted[index], passage=replace(admitted[index].passage, text=text))
        rejects(lambda: cache.put(key, (*admitted[:index], swap, *admitted[index + 1:])))
    assert cache.get(key) == admitted
    return pins

def check_empty_project():
    empty = dict(binding=ConversationBinding("project", "chat", 0), authority=Authority("project"),
                 current_input=prompt)
    key = ContextKey.from_conversation(**empty)
    plain = ContextKey.from_passages("chat", instruction_revision="0", messages=(prompt,))
    other = ContextKey.from_conversation(ConversationBinding("other", "chat", 0),
                                         authority=Authority("other"), current_input=prompt)
    assert key != other and key != plain
    foreign = replace(prompt, source=replace(prompt.source, scope="outside"))
    for change in ({"current_input": foreign}, {"recent": (foreign,)}, {"authority": Authority("other")},
                   {"required_effects": (foreign,)},
                   {"current_input": replace(prompt, source=replace(prompt.source, role="assistant"))},
                   {"recent": (replace(prompt, source=replace(prompt.source, role="tool")),)}):
        rejects(lambda: ContextKey.from_conversation(**{**empty, **change}))

prompt = Passage(Source("chat", "current-input", "current", "user"), 0, 4, "test")
client = ResponsesClient(sys.argv[1], timeout=5)
cache = ContextCache(max_entries=2, max_bytes=8192)
with closing(sqlite3.connect("file:governed.sqlite?mode=ro", uri=True)) as journal:
    before = journal.execute("PRAGMA data_version").fetchone()
    check_empty_project()
    pins = remember()
    fresh = snapshot()
    key = ContextKey.from_conversation(**fresh, selected=pins)
    assert ContextCache(max_entries=2, max_bytes=8192).get(key) is None
    changed = {**fresh, "current_input": replace(prompt, text="send")}
    assert cache.get(ContextKey.from_conversation(**changed, selected=pins)) is None
    items = cache.get(key)
    assert items[0].passage == fresh["authority"].instructions[0]
    recovered = items[len(key.instructions)].passage
    assert PassageRevision.from_passage(recovered) == pins[0]
    prepared = prepare(fresh, recovered)
    assert prepared.plan.items == items
    assert journal.execute("PRAGMA data_version").fetchone() == before

with TurnStore("governed.sqlite") as turns:
    runner = DurableStreamingTurnRunner(client, turns)
    runner.run("chat", prompt.text, model="demo", prepared_context=prepared, authority=fresh["authority"])
'''
    assert run("-c", setup + host, endpoint) == ""
    assert len(requests) == 2
    output = run(*cli, "Which version?")
    assert output == "Current Python 3.14\n"
    print(output, end="")
    assert [post["path"] for post in requests] == ["/v1/responses"] * 3
    first, comparison, last = [post["body"] for post in requests]
    assert [body["instructions"] for body in (first, comparison, last)] == [
        "Use Python 3.13", "Use Python 3.14", "Use Python 3.14",
    ]
    source = {"scope": "archive", "key": "notes", "revision": "saved", "role": "assistant"}
    envelope = {"kind": "evidence", "source": source, "start": 5, "end": 20, "text": "Use Python 3.13"}

    def message(role, text):
        return {"role": role, "content": [{"type": "input_text", "text": text}]}

    history = [message("user", "Ready?"), message("assistant", "Ready."), message("user", "test")]
    assert comparison == {
        "model": "demo", "stream": True, "instructions": "Use Python 3.14",
        "input": [message("user", json.dumps(envelope, separators=(",", ":"))), *history],
    }
    assert last["input"] == [*history, message("assistant", "Compared."), message("user", "Which version?")]
    with closing(sqlite3.connect(tmp_path / "governed.sqlite")) as database:
        assert database.execute("SELECT count(*) FROM turns WHERE session_id='chat' "
                                "AND response_json IS NOT NULL").fetchone() == (3,)
        contexts = [json.loads(row[0])["context"] for row in database.execute(
            "SELECT request_json FROM turns WHERE session_id='chat' ORDER BY rowid")]
        assert database.execute("SELECT count(*) FROM events WHERE kind='published'").fetchone() == (3,)
    assert [context["binding"]["authority_revision"] for context in contexts] == [1, 2, 2]
    saved = contexts[1]
    assert saved["origins"] == ["governing", "selected", "recent", "recent", "current_input"]
    rule, quote, *messages = saved["provenance"]
    assert rule["source"] == {"scope": "project", "key": "guide", "revision": "2", "role": "user"}
    assert (quote["kind"], quote["source"], quote["start"], quote["end"]) == ("evidence", source, 5, 20)
    assert [entry["source"]["scope"] for entry in messages] == ["chat"] * 3
    guide = (Path(__file__).resolve().parents[1] / "docs/context-cache.md").read_text(encoding="utf-8")
    example = guide.split("```python\n")[2].split("```", 1)[0]
    assert run("-c", example + '''
assert prepared.request.payload["instructions"] == "Use Python 3.14"
assert prepared.origins == ("governing", "selected", "current_input")
assert recovered.text == "Use Python 3.13"
''') == ""
    assert len(requests) == 3


def _prepare_verification(session, endpoint=None):
    from dataclasses import replace
    import json

    from plaino.context import Passage, Source
    from plaino.context_cache import ContextCache, ContextKey
    from plaino.conversation_context import (
        ConversationBinding, prepare_conversation_context, select_recent_exchanges,
    )
    from plaino.governing_state import GoverningStore
    from plaino.responses import ResponsesClient
    from plaino.session import prepare_conversation_history
    from plaino.store import TurnStore
    from plaino.streaming_store import DurableStreamingTurnRunner

    with TurnStore("governed.sqlite", read_only=True) as turns:
        operation, = turns.recover("operations")
        history = prepare_conversation_history(turns.messages(session))
    attempts = {effect["effect_id"]: effect for effect in operation["effects"]}
    assert set(attempts) == {"verify:ci", "verify:CI"}
    assert all(effect["status"] == "unknown" for effect in attempts.values())

    def fact(identity):
        attempt = attempts[identity]
        revision = attempt["tool_call"]["arguments"]["revision"]
        source = Source("catalogue", attempt["effect_id"], revision, "tool")
        return Passage(source, 0, len(attempt["status"]), attempt["status"])

    rules = GoverningStore("rules.sqlite", read_only=True)
    authority = rules.load("catalogue")
    recent = select_recent_exchanges(history, session_scope=session, max_exchanges=4,
                                     max_messages=8, max_bytes=1024).recent
    assert [item.text for item in recent] == ([] if session == "fresh" else ["Ready?", "Ready."])
    prompt = Passage(Source(session, "current-input", "current", "user"), 0, 14, "Which version?")
    inputs = dict(binding=ConversationBinding("catalogue", session, authority.revision),
                  authority=authority, recent=recent, current_input=prompt)

    def key(effect):
        label = replace(effect.source, key=FoldedText(effect.source.key))
        return ContextKey.from_conversation(**inputs, required_effects=(replace(effect, source=label),))

    def prepare(effect):
        return prepare_conversation_context(**inputs, required_effects=(effect,), model="demo",
                                            max_items=12, max_bytes=2048, max_request_bytes=4096)

    requested = fact("verify:CI")
    cold = prepare(requested)
    cache = ContextCache(max_entries=2, max_bytes=8192)
    other = fact("verify:ci")
    assert cache.put(key(other), prepare(other).plan.items)
    assert cache.get(key(requested)) is None
    assert cache.put(key(requested), prepare(requested).plan.items)
    hit = cache.get(key(fact("verify:CI")))
    assert hit == cold.plan.items
    warm = prepare(hit[1].passage)
    assert warm == cold
    assert warm.origins[1] == "required_effect"
    assert warm.request.payload["instructions"] == "Use Python 3.14"
    envelope = json.loads(warm.request.payload["input"][0]["content"][0]["text"])
    assert envelope["source"]["key"] == "verify:CI"
    if endpoint is not None:
        with TurnStore("governed.sqlite") as turns:
            runner = DurableStreamingTurnRunner(ResponsesClient(endpoint, timeout=5), turns)
            runner.run(session, prompt.text, model="demo", prepared_context=warm,
                       authority=rules.load("catalogue"))


def test_reopened_chat_keeps_the_exact_required_effect_with_a_warm_cache(
    tmp_path, installed_quote_host, provider,
):
    run = installed_quote_host
    endpoint, posts, replies = provider
    cli = ("import runpy; runpy.run_module('plaino.cli', run_name='__main__')", "--anonymous",
           "--model", "demo", "--base-url", endpoint, "--durable-stream", "--state", "governed.sqlite",
           "--session-id", "chat", "--governing-state", "rules.sqlite", "--project-scope", "catalogue")
    adopt_rule = getsource(adopt_cli_rule) + "\nadopt_cli_rule('rules.sqlite', sys.argv[1])"
    run(adopt_rule, "Use Python 3.13")
    run('''
from plaino.store import TurnStore
with TurnStore("governed.sqlite") as turns:
    turns.create_session("fresh")
    turns.create_session("operations")
    turns.begin_turn("operations", "checks", {"project": "catalogue"})
    for identity in ("verify:ci", "verify:CI"):
        turns.record_attempt("checks", identity, {"call_id": identity, "name": "verify",
                                                  "arguments": {"revision": "r1"}})
''')
    assert not posts
    replies.extend(sse_reply(sse_wire(stream_events(answer)))
                   for answer in ("Ready.", "Python 3.14.", "Current Python 3.14"))
    assert run(*cli, "Ready?") == "Ready.\n"
    assert posts[0]["body"]["instructions"] == "Use Python 3.13"
    run(adopt_rule, "Use Python 3.14")
    host = getsource(FoldedText) + getsource(_prepare_verification) + "\n_prepare_verification(*sys.argv[1:])"
    journal = tmp_path / "governed.sqlite"
    with closing(sqlite3.connect(journal.as_uri() + "?mode=ro", uri=True)) as database:
        before = database.execute("PRAGMA data_version").fetchone()
        run(host, "fresh")
        run(host, "chat")
        assert database.execute("PRAGMA data_version").fetchone() == before
    assert len(posts) == 1
    run(host, "chat", endpoint)
    assert len(posts) == 2
    output = run(*cli, "Which version now?")
    assert output == "Current Python 3.14\n"
    print(output, end="")

    def message(role, text):
        return {"role": role, "content": [{"type": "input_text", "text": text}]}

    assert [post["path"] for post in posts] == ["/v1/responses"] * 3
    source = {"scope": "catalogue", "key": "verify:CI", "revision": "r1", "role": "tool"}
    envelope = {"kind": "evidence", "source": source, "start": 0, "end": 7, "text": "unknown"}
    history = [message("user", "Ready?"), message("assistant", "Ready."), message("user", "Which version?")]
    sent = posts[1]["body"]
    assert sent == {
        "model": "demo", "stream": True, "instructions": "Use Python 3.14",
        "input": [message("user", json.dumps(envelope, separators=(",", ":"))), *history],
    }
    assert posts[2]["body"] == {
        **sent, "input": [*history, message("assistant", "Python 3.14."), message("user", "Which version now?")],
    }
    with closing(sqlite3.connect(journal.as_uri() + "?mode=ro", uri=True)) as database:
        saved, = database.execute("SELECT request_json FROM turns WHERE session_id='chat' "
                                  "AND response_json IS NOT NULL AND "
                                  "json_extract(request_json,'$.context.origins[1]')='required_effect'")
        context = json.loads(saved[0])["context"]
        assert context["binding"] == {"project_scope": "catalogue", "session_scope": "chat",
                                      "authority_revision": 2}
        assert context["request"] == {key: value for key, value in sent.items() if key != "stream"}
        assert context["origins"] == ["governing", "required_effect", "recent", "recent", "current_input"]
        item = context["provenance"][1]
        assert (item["item_index"], item["kind"], item["source"], item["start"], item["end"]) == (
            1, "evidence", source, 0, 7,
        )
        assert database.execute("SELECT effect_id, result_json FROM effects WHERE turn_id='checks' "
                                "ORDER BY rowid").fetchall() == [("verify:ci", None), ("verify:CI", None)]
        assert database.execute("SELECT kind, effect_id FROM events WHERE session_id='operations' "
                                "ORDER BY rowid").fetchall() == [
            ("proposal", None), ("attempt", "verify:ci"), ("attempt", "verify:CI"),
        ]
        assert database.execute("SELECT count(*) FROM events WHERE kind='published' "
                                "AND session_id='chat'").fetchone() == (3,)
