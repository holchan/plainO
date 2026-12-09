from dataclasses import FrozenInstanceError, replace
import json
from pathlib import Path
import subprocess
import sys

import pytest

from plaino.context import ContextItem, Passage, Record, Source, assemble, select
from plaino.context_cache import ContextCache, ContextKey, PassageRevision


def passage(text="quote", *, scope="archive", key="note", revision="r1", role="document"):
    return select(Record(Source(scope, key, revision, role), text), start=0, end=len(text))


def entry(text="quote", *, revision="r1", scope="chat"):
    selected = [passage(text, revision=revision)]
    key = ContextKey.from_passages(scope, instruction_revision="rules-1", selected=selected)
    context = assemble(scope, selected=selected, max_items=1, max_bytes=1000)
    return key, context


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


def test_opaque_unicode_revisions_and_scope_are_not_normalized():
    key, context = entry(scope="café", revision="é")
    cache = ContextCache(max_entries=2, max_bytes=1000)
    cache.put(key, context)
    assert cache.get(replace(key, scope="cafe\u0301")) is None
    ref = replace(key.selected[0], source=replace(key.selected[0].source, revision="e\u0301"))
    assert cache.get(replace(key, selected=[ref])) is None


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


@pytest.mark.parametrize("field", ["text", "scope", "revision", "instruction_revision"])
def test_invalid_unicode_raises_before_mutation(field):
    key, context = entry()
    if field == "instruction_revision":
        key = replace(key, instruction_revision="\ud800")
    elif field == "scope":
        key = replace(key, scope="\ud800")
    else:
        bad = passage("\ud800" if field == "text" else "quote",
                      revision="\ud800" if field == "revision" else "r1")
        key = ContextKey.from_passages("chat", instruction_revision="1", selected=[bad])
        context = (ContextItem("evidence", bad),)
    cache = ContextCache(max_entries=1, max_bytes=1000)
    with pytest.raises(UnicodeEncodeError):
        cache.put(key, context)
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
