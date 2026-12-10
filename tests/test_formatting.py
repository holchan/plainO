"""Behavior tests for the standalone leaf; no package installation is required."""

from dataclasses import FrozenInstanceError, asdict
import json
from pathlib import Path
import subprocess
import sys
import textwrap
import traceback

import pytest

# The bootstrap repository has no packaging configuration; keep this setup local
# to the owned test file rather than changing shared package/test configuration.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from plaino.formatting import (  # noqa: E402
    EventMapping,
    FormatEvent,
    FormatLimits,
    SourceRef,
    format_events,
)


@pytest.mark.parametrize("surrogates", ["\ud800", "\udbff", "\udc00", "\udfff", "\ud800\udc00"])
@pytest.mark.parametrize("field", ["origin", "source", "turn", "kind"])
def test_surrogate_labels_fail_at_construction_without_payload_diagnostics(field, surrogates):
    payload = "private-label-" + surrogates
    with pytest.raises(ValueError) as error:
        if field == "kind":
            FormatEvent(SourceRef("origin", "source"), payload)
        else:
            kwargs = {"origin": "origin", "source": "source", "turn": "turn", field: payload}
            SourceRef(**kwargs)

    assert str(error.value) == f"{field} must contain only Unicode scalar values"
    assert error.value.__cause__ is None
    assert error.value.__context__ is None
    displayed = "".join(traceback.format_exception(error.value))
    assert payload not in displayed
    assert "private-label-" not in displayed
    assert "UnicodeEncodeError" not in displayed


@pytest.mark.parametrize("surrogates", ["\ud800", "\udbff", "\udc00", "\udfff", "\ud800\udc00"])
@pytest.mark.parametrize("view", ["messages", "raw", "asciidoc"])
def test_surrogate_kind_filter_fails_before_opening_events(view, surrogates):
    class UnreadableEvents:
        def __iter__(self):
            pytest.fail("invalid selection must not open the events iterator")

    selection = frozenset({"private-filter-" + surrogates})
    with pytest.raises(ValueError) as error:
        format_events(UnreadableEvents(), view=view, kinds=selection)

    assert str(error.value) == "kinds must be a frozenset of at most 32 nonempty kind names"
    assert error.value.__cause__ is None
    assert error.value.__context__ is None
    assert "private-filter-" not in "".join(traceback.format_exception(error.value))


@pytest.mark.parametrize("label", ["\U0001f680", "e\u0301", r"\ud800", "\x00\t\n\u0085\u202e\U0010ffff"])
@pytest.mark.parametrize("view", ["messages", "raw", "asciidoc"])
def test_scalar_labels_and_surrogate_bodies_keep_exact_occurrence_mappings(label, view):
    ref = SourceRef("origin-" + label, "../source/" + label, "turn-" + label, 7)
    unknown = "kind-" + label
    body = "A\ud800\udc00\udfffZ"
    duplicate = FormatEvent(ref, "assistant", body, True, raw=body, raw_format="json")
    events = [
        duplicate,
        duplicate,
        FormatEvent(ref, unknown, "U", True, raw="U"),
        FormatEvent(ref, "tool", "I", raw="I"),
        FormatEvent(ref, "user", complete=True),
        FormatEvent(ref, "instruction", "F", True, raw="F"),
    ]
    result = format_events(events, view=view, kinds=frozenset({"assistant", unknown, "tool", "user"}))

    if view == "messages":
        assert result.text == (
            "Assistant:\nA\\ud800\\udc00\\udfffZ\n\n"
            "Assistant:\nA\\ud800\\udc00\\udfffZ"
        )
        assert result.mappings == (
            EventMapping(0, ref, "assistant", True, 0, 31, changes=("controls_escaped",)),
            EventMapping(1, ref, "assistant", True, 33, 64, changes=("controls_escaped",)),
            EventMapping(2, ref, unknown, True, 64, 64, "unsupported_kind"),
            EventMapping(3, ref, "tool", False, 64, 64, "incomplete"),
            EventMapping(4, ref, "user", True, 64, 64, "missing_text"),
            EventMapping(5, ref, "instruction", True, 64, 64, "filtered"),
        )
    elif view == "asciidoc":
        assert result.text == (
            "== Assistant\n\nA&#92;ud800&#92;udc00&#92;udfffZ\n\n"
            "== Assistant\n\nA&#92;ud800&#92;udc00&#92;udfffZ"
        )
        assert result.mappings == (
            EventMapping(0, ref, "assistant", True, 0, 46,
                         changes=("asciidoc_escaped", "controls_escaped")),
            EventMapping(1, ref, "assistant", True, 48, 94,
                         changes=("asciidoc_escaped", "controls_escaped")),
            EventMapping(2, ref, unknown, True, 94, 94, "unsupported_kind"),
            EventMapping(3, ref, "tool", False, 94, 94, "incomplete"),
            EventMapping(4, ref, "user", True, 94, 94, "missing_text"),
            EventMapping(5, ref, "instruction", True, 94, 94, "filtered"),
        )
    else:
        assert result.text == (
            "Raw JSON (unvalidated) / Assistant:\nA\\ud800\\udc00\\udfffZ\n\n"
            "Raw JSON (unvalidated) / Assistant:\nA\\ud800\\udc00\\udfffZ\n\n"
            "Raw text / Unsupported event:\nU\n\n"
            "Raw text / Tool observation [incomplete]:\nI"
        )
        assert result.mappings == (
            EventMapping(0, ref, "assistant", True, 0, 56,
                         changes=("json_unvalidated", "controls_escaped")),
            EventMapping(1, ref, "assistant", True, 58, 114,
                         changes=("json_unvalidated", "controls_escaped")),
            EventMapping(2, ref, unknown, True, 116, 147, changes=("unsupported_kind",)),
            EventMapping(3, ref, "tool", False, 149, 192, changes=("incomplete",)),
            EventMapping(4, ref, "user", True, 192, 192, "missing_raw"),
            EventMapping(5, ref, "instruction", True, 192, 192, "filtered"),
        )
    assert result.input_exhausted is True
    assert all(mapping.reference is ref for mapping in result.mappings)
    assert (ref.origin, ref.source, ref.turn, ref.sequence) == (
        "origin-" + label, "../source/" + label, "turn-" + label, 7,
    )
    assert ref.origin not in result.text and ref.source not in result.text and ref.turn not in result.text
    assert unknown not in result.text
    assert duplicate.text == duplicate.raw == body
    json.dumps(asdict(result), ensure_ascii=False, allow_nan=False).encode("utf-8", errors="strict")

    filtered = format_events([events[2]], view=view, kinds=frozenset({"assistant"}))
    assert filtered.text == ""
    assert filtered.mappings == (EventMapping(0, ref, unknown, True, 0, 0, "filtered"),)
    assert filtered.input_exhausted is True
    json.dumps(asdict(filtered), ensure_ascii=False, allow_nan=False).encode("utf-8", errors="strict")


@pytest.mark.parametrize("field", ["origin", "source", "turn", "kind"])
def test_scalar_label_length_still_counts_python_code_points(field):
    kwargs = {"origin": "origin", "source": "source", "turn": None, "sequence": None}
    if field == "kind":
        assert FormatEvent(SourceRef(**kwargs), "\U0001f680" * 512).kind == "\U0001f680" * 512
    else:
        kwargs[field] = "\U0001f680" * 512
        assert getattr(SourceRef(**kwargs), field) == "\U0001f680" * 512
    with pytest.raises(ValueError) as error:
        if field == "kind":
            FormatEvent(SourceRef(**kwargs), "\U0001f680" * 513)
        else:
            kwargs[field] = "\U0001f680" * 513
            SourceRef(**kwargs)
    assert str(error.value) == f"{field} must be a nonempty string of at most 512 characters"


@pytest.mark.parametrize("view, budget, expected, end, changes", [
    ("messages", 16, "Assistant:\n", 11, ("truncated",)),
    ("messages", 17, "Assistant:\n\\ud800", 17, ("controls_escaped", "truncated")),
    ("raw", 27, "Raw text / Assistant:\n", 22, ("truncated",)),
    ("raw", 28, "Raw text / Assistant:\n\\ud800", 28, ("controls_escaped", "truncated")),
    ("asciidoc", 23, "== Assistant\n\n", 14, ("asciidoc_escaped", "truncated")),
    ("asciidoc", 24, "== Assistant\n\n&#92;ud800", 24,
     ("asciidoc_escaped", "controls_escaped", "truncated")),
])
def test_surrogate_body_escapes_remain_atomic_under_both_character_limits(view, budget, expected, end, changes):
    ref = SourceRef("origin", "source")
    event = FormatEvent(ref, "assistant", "\ud800X", True, raw="\ud800X")
    result = format_events([event], view=view, limits=FormatLimits(max_chars=budget, max_event_chars=1))
    assert result.text == expected
    assert result.mappings == (EventMapping(0, ref, "assistant", True, 0, end, changes=changes),)
    assert result.input_exhausted is True
    assert event.text == event.raw == "\ud800X"
    json.dumps(asdict(result), ensure_ascii=False, allow_nan=False).encode("utf-8", errors="strict")


def test_interleaved_turns_keep_roles_order_and_original_references():
    refs = (
        SourceRef("user-input", "message/2", "turn-b", 2),
        SourceRef("provider", "request/1/event/8", "turn-a", 8),
        SourceRef("policy", "instructions/revision/4", None, 4),
        SourceRef("tool/search", "invocation/9/result", "turn-a", 1),
        SourceRef("provider", "request/2/event/1", "turn-b", 1),
    )
    events = [
        FormatEvent(refs[0], "user", "Compare the reports.", True),
        FormatEvent(refs[1], "assistant", "First report checked.", True),
        FormatEvent(refs[2], "instruction", "Cite the original sources.", True),
        FormatEvent(refs[3], "tool", "No second report found.", True),
        FormatEvent(refs[4], "assistant", "Please supply the second report.", True),
    ]

    result = format_events(events)

    assert result.text == (
        "User words:\nCompare the reports.\n\n"
        "Assistant:\nFirst report checked.\n\n"
        "Instructions:\nCite the original sources.\n\n"
        "Tool observation:\nNo second report found.\n\n"
        "Assistant:\nPlease supply the second report."
    )
    assert [m.reference for m in result.mappings] == list(refs)
    assert [m.input_index for m in result.mappings] == [0, 1, 2, 3, 4]
    assert [m.kind for m in result.mappings] == [
        "user", "assistant", "instruction", "tool", "assistant",
    ]
    assert [result.text[m.start:m.end] for m in result.mappings] == [
        "User words:\nCompare the reports.",
        "Assistant:\nFirst report checked.",
        "Instructions:\nCite the original sources.",
        "Tool observation:\nNo second report found.",
        "Assistant:\nPlease supply the second report.",
    ]
    assert all(m.omission is None and m.changes == () for m in result.mappings)
    assert result.input_exhausted is True
    assert events[3].text == "No second report found."


def test_partials_are_not_assembled_or_promoted_to_completed_messages():
    ref = SourceRef("provider", "response/7", "turn-1", 7)
    result = format_events([
        FormatEvent(ref, "assistant", "Working on", raw="delta 1"),
        FormatEvent(ref, "assistant", " it", raw="delta 2"),
        FormatEvent(ref, "assistant", "Finished.", True),
    ])
    assert result.text == "Assistant:\nFinished."
    assert [m.omission for m in result.mappings] == ["incomplete", "incomplete", None]
    assert [(m.start, m.end) for m in result.mappings] == [(0, 0), (0, 0), (0, 20)]
    assert [m.complete for m in result.mappings] == [False, False, True]
    assert all(m.reference == ref for m in result.mappings)


def test_duplicate_occurrences_are_preserved_without_cross_origin_deduplication():
    ref = SourceRef("import-a", "event/3", "turn", 3)
    duplicate = FormatEvent(ref, "user", "Again", True)
    other = FormatEvent(SourceRef("import-b", "event/3", "turn", 3), "user", "Again", True)
    result = format_events([duplicate, duplicate, other])
    assert result.text == "User words:\nAgain\n\nUser words:\nAgain\n\nUser words:\nAgain"
    assert [m.input_index for m in result.mappings] == [0, 1, 2]
    assert [m.reference.origin for m in result.mappings] == ["import-a", "import-a", "import-b"]
    assert len({(m.start, m.end) for m in result.mappings}) == 3


def test_unsupported_missing_and_filtered_inputs_have_explicit_omissions():
    ref = SourceRef("import", "event")
    events = [
        FormatEvent(ref, "reasoning", "Do not relabel this.", True),
        FormatEvent(ref, "assistant", None, True),
        FormatEvent(ref, "assistant", "", True),
        FormatEvent(ref, "tool", "Caller-excluded content", True),
    ]
    result = format_events(events, kinds=frozenset({"reasoning", "assistant"}))
    assert result.text == "Assistant:\n"
    assert [m.omission for m in result.mappings] == [
        "unsupported_kind", "missing_text", None, "filtered",
    ]
    assert all(m.reference == ref for m in result.mappings)
    assert [m.input_index for m in result.mappings] == [0, 1, 2, 3]
    assert format_events(events, kinds=frozenset()).text == ""


def test_raw_json_text_and_unknown_partials_are_evidence_not_a_protocol():
    ref = SourceRef("provider", "response/2", "turn-a", 2)
    json_text = '{ "timestamp": 999, "text": "olá", "unfinished": '
    result = format_events([
        FormatEvent(ref, "new-provider-event", raw=json_text, raw_format="json"),
        FormatEvent(SourceRef("tool", "result", "turn-b", 1), "tool", raw="0 matches", complete=True),
        FormatEvent(ref, "assistant", "Readable only", True),
    ], view="raw")
    assert result.text == (
        'Raw JSON (unvalidated) / Unsupported event [incomplete]:\n'
        '{ "timestamp": 999, "text": "olá", "unfinished": \n\n'
        'Raw text / Tool observation:\n0 matches'
    )
    assert result.mappings[0].changes == ("unsupported_kind", "incomplete", "json_unvalidated")
    assert result.mappings[0].reference == ref
    assert result.mappings[1].changes == ()
    assert result.mappings[2].omission == "missing_raw"
    assert result.mappings[2].start == result.mappings[2].end == len(result.text)


def test_unicode_is_preserved_and_terminal_bidi_and_surrogate_controls_are_visible():
    original = "Olá 日本語 e\u0301 👩‍💻\n\x1b[31m\r\t\x00\u0085\u202e\ud800"
    ref = SourceRef("tool", "unicode")
    event = FormatEvent(ref, "tool", original, True)
    result = format_events([event])
    assert result.text == (
        "Tool observation:\nOlá 日本語 e\u0301 👩‍💻\n"
        "\\u001b[31m\\u000d\\u0009\\u0000\\u0085\\u202e\\ud800"
    )
    assert result.mappings[0].changes == ("controls_escaped",)
    assert result.mappings[0].reference is ref
    assert event.text == original
    # Escaped surrogate output can be encoded for a UTF-8 text view.
    result.text.encode("utf-8", errors="strict")


def test_asciidoc_escapes_directives_passthrough_attributes_links_and_delimiters():
    payload = "include::private[]\n++++\n<script>go()</script>\n{docdir}\n....\nhttps://x[a]"
    ref = SourceRef("tool", "unsafe")
    result = format_events([FormatEvent(ref, "tool", payload, True)], view="asciidoc")
    assert result.text == (
        "== Tool observation\n\n"
        "include&#58;&#58;private&#91;&#93; +\n"
        "&#43;&#43;&#43;&#43; +\n"
        "&#60;script&#62;go&#40;&#41;&#60;&#47;script&#62; +\n"
        "&#123;docdir&#125; +\n"
        "&#46;&#46;&#46;&#46; +\n"
        "https&#58;&#47;&#47;x&#91;a&#93;"
    )
    assert result.mappings[0].changes == ("asciidoc_escaped",)
    assert result.mappings[0].reference == ref
    assert (result.mappings[0].start, result.mappings[0].end) == (0, len(result.text))


def test_plain_text_is_not_misrepresented_as_html_sanitization():
    event = FormatEvent(SourceRef("user", "markup"), "user", '<img src="x" onerror="run()">', True)
    result = format_events([event])
    assert result.text == 'User words:\n<img src="x" onerror="run()">'
    assert result.mappings[0].changes == ()


def test_asciidoc_does_not_decode_existing_entities_or_allow_indented_directives():
    event = FormatEvent(SourceRef("user", "entities"), "user", " &lt;\n include::x[]", True)
    result = format_events([event], view="asciidoc")
    assert result.text == (
        "== User words\n\n&#32;&#38;lt&#59; +\n&#32;include&#58;&#58;x&#91;&#93;"
    )


def test_output_budget_maps_truncation_and_later_omission():
    ref = SourceRef("provider", "large")
    result = format_events([
        FormatEvent(ref, "assistant", "abcdef", True),
        FormatEvent(ref, "user", "later", True),
    ], limits=FormatLimits(max_chars=14))
    assert result.text == "Assistant:\nabc"
    first, second = result.mappings
    assert (first.start, first.end, first.changes, first.omission) == (0, 14, ("truncated",), None)
    assert (second.start, second.end, second.omission) == (14, 14, "output_limit")


def test_input_character_cap_is_explicit_even_when_output_has_room():
    ref = SourceRef("provider", "long")
    event = FormatEvent(ref, "assistant", "abcdef", True)
    result = format_events([event], limits=FormatLimits(max_event_chars=3))
    assert result.text == "Assistant:\nabc"
    assert result.mappings[0].changes == ("truncated",)
    assert event.text == "abcdef"


def _measure_large_preview(view, body_kind, budget):
    script = textwrap.dedent(r"""
        from dataclasses import asdict
        import json
        import sys
        import tracemalloc

        sys.path.insert(0, sys.argv[1])
        from plaino.formatting import FormatEvent, FormatLimits, SourceRef, format_events

        view = sys.argv[2]
        character = "\U0001f680" if sys.argv[3] == "supplementary" else "A"
        body = character * 2_000_001
        reference = SourceRef("provider", "event/large", "turn-7", 7)
        event = FormatEvent(reference, "assistant", body, True, raw=body)
        events = [event]
        limits = FormatLimits(max_chars=int(sys.argv[4]), max_event_chars=2_000_000)

        tracemalloc.start()
        result = format_events(events, view=view, limits=limits)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        assert event.text is body and event.raw is body
        assert body == character * 2_000_001
        assert result.mappings[0].reference is reference
        print(json.dumps({"result": asdict(result), "peak_bytes": peak}))
    """)
    process = subprocess.run(
        [sys.executable, "-I", "-c", script,
         str(Path(__file__).resolve().parents[1] / "src"), view, body_kind, str(budget)],
        capture_output=True, text=True, check=True, timeout=30,
    )
    return json.loads(process.stdout)


@pytest.mark.parametrize("view, expected, end, changes", [
    ("messages", "Assistant:\n", 11, ["truncated"]),
    ("raw", "Raw text / Assistant:\n", 22, ["truncated"]),
    ("asciidoc", "== Assistant\n\n", 14, ["asciidoc_escaped", "truncated"]),
])
def test_header_only_preview_does_not_copy_large_supplementary_prefix(view, expected, end, changes):
    observed = _measure_large_preview(view, "supplementary", len(expected))
    assert observed["result"] == {
        "text": expected,
        "mappings": [{
            "input_index": 0,
            "reference": {"origin": "provider", "source": "event/large", "turn": "turn-7", "sequence": 7},
            "kind": "assistant", "complete": True, "start": 0, "end": end,
            "omission": None, "changes": changes,
        }],
        "input_exhausted": True,
    }
    assert observed["peak_bytes"] < 512 * 1024, f"{view}: peak {observed['peak_bytes']} bytes"


@pytest.mark.parametrize("view, expected, end, changes", [
    ("messages", "Assistant:\nAAA", 14, ["truncated"]),
    ("raw", "Raw text / Assistant:\nAAA", 25, ["truncated"]),
    ("asciidoc", "== Assistant\n\nAAA", 17, ["asciidoc_escaped", "truncated"]),
])
def test_nonempty_preview_does_not_copy_large_ascii_prefix(view, expected, end, changes):
    observed = _measure_large_preview(view, "ascii", len(expected))
    assert observed["result"] == {
        "text": expected,
        "mappings": [{
            "input_index": 0,
            "reference": {"origin": "provider", "source": "event/large", "turn": "turn-7", "sequence": 7},
            "kind": "assistant", "complete": True, "start": 0, "end": end,
            "omission": None, "changes": changes,
        }],
        "input_exhausted": True,
    }
    assert observed["peak_bytes"] < 512 * 1024, f"{view}: peak {observed['peak_bytes']} bytes"


@pytest.mark.parametrize("view, expected, end, changes", [
    ("messages", "Assistant:\né\U0001f680e\u0301\\ud800\\u001b<&\nZ", 31, ("controls_escaped",)),
    ("raw", "Raw text / Assistant:\né\U0001f680e\u0301\\ud800\\u001b<&\nZ", 42, ("controls_escaped",)),
    ("asciidoc", "== Assistant\n\né&#128640;e&#769;&#92;ud800&#92;u001b&#60;&#38; +\nZ", 65,
     ("asciidoc_escaped", "controls_escaped")),
])
@pytest.mark.parametrize("short", [0, 1])
def test_repeated_unicode_previews_at_exact_and_one_short_output_limits(view, expected, end, changes, short):
    body = "é\U0001f680e\u0301\ud800\x1b<&\nZ"
    ref = SourceRef("origin-\U0001f680", "source-e\u0301", "turn", 3)
    event = FormatEvent(ref, "assistant", body, True, raw=body)
    result = format_events([event, event], view=view, limits=FormatLimits(max_chars=2 * end + 2 - short))
    assert result.text == expected + "\n\n" + (expected[:-1] if short else expected)
    assert result.mappings == (
        EventMapping(0, ref, "assistant", True, 0, end, changes=changes),
        EventMapping(1, ref, "assistant", True, end + 2, 2 * end + 2 - short,
                     changes=changes + (("truncated",) if short else ())),
    )
    assert all(mapping.reference is ref for mapping in result.mappings)
    assert result.input_exhausted is True
    assert event.text is body and event.raw is body


@pytest.mark.parametrize("view, header, end, changes", [
    ("messages", "Assistant:\n", 11, ()),
    ("raw", "Raw text / Assistant:\n", 22, ()),
    ("asciidoc", "== Assistant\n\n", 14, ("asciidoc_escaped",)),
])
@pytest.mark.parametrize("short", [0, 1])
def test_header_budget_distinguishes_shown_truncation_from_output_omission(view, header, end, changes, short):
    ref = SourceRef("origin", "source")
    event = FormatEvent(ref, "assistant", "\ud800", True, raw="\ud800")
    result = format_events([event, event], view=view, limits=FormatLimits(max_chars=end - short))
    assert result.text == ("" if short else header)
    assert result.mappings == (
        EventMapping(0, ref, "assistant", True, 0, 0, "output_limit") if short else
        EventMapping(0, ref, "assistant", True, 0, end, changes=changes + ("truncated",)),
        EventMapping(1, ref, "assistant", True, 0 if short else end, 0 if short else end, "output_limit"),
    )
    assert result.input_exhausted is True


@pytest.mark.parametrize("view, header, changes", [
    ("messages", "Assistant:\n", ()),
    ("raw", "Raw text / Assistant:\n", ()),
    ("asciidoc", "== Assistant\n\n", ("asciidoc_escaped",)),
])
@pytest.mark.parametrize("cap, prefix", [(0, ""), (1, "e"), (2, "e\u0301")])
def test_source_caps_preserve_zero_and_combining_prefixes_with_uninspected_surrogate_tails(view, header, changes, cap, prefix):
    ref = SourceRef("origin", "source")
    body = "e\u0301\ud800\x1b"
    event = FormatEvent(ref, "assistant", body, True, raw=body)
    result = format_events([event], view=view, limits=FormatLimits(max_event_chars=cap))
    # AsciiDoc encodes combining marks as entities, without normalizing them.
    expected = header + ("e&#769;" if view == "asciidoc" and cap == 2 else prefix)
    assert result.text == expected
    assert result.mappings == (
        EventMapping(0, ref, "assistant", True, 0, len(expected), changes=changes + ("truncated",)),
    )
    assert result.input_exhausted is True
    assert event.text is body and event.raw is body


@pytest.mark.parametrize("view, expected, end, changes", [
    ("messages", "Assistant:\nX", 12, ()),
    ("raw", "Raw text / Assistant:\nX", 23, ()),
    ("asciidoc", "== Assistant\n\nX", 15, ("asciidoc_escaped",)),
])
def test_limits_larger_than_platform_indices_remain_usable(view, expected, end, changes):
    ref = SourceRef("origin", "source")
    limits = FormatLimits(max_events=10**100, max_chars=10**100, max_event_chars=10**100)
    result = format_events([FormatEvent(ref, "assistant", "X", True, raw="X")], view=view, limits=limits)
    assert result.text == expected
    assert result.mappings == (EventMapping(0, ref, "assistant", True, 0, end, changes=changes),)
    assert result.input_exhausted is True


@pytest.mark.parametrize("view, budget, expected, changes", [
    ("messages", 16, "Assistant:\n", ("truncated",)),
    ("messages", 17, "Assistant:\n\\u001b", ("controls_escaped", "truncated")),
    ("asciidoc", 17, "== Assistant\n\n", ("asciidoc_escaped", "truncated")),
    ("asciidoc", 19, "== Assistant\n\n&#60;", ("asciidoc_escaped", "truncated")),
])
def test_budgets_never_split_a_control_escape_or_asciidoc_entity(view, budget, expected, changes):
    text = "\x1bZ" if view == "messages" else "<Z"
    result = format_events(
        [FormatEvent(SourceRef("a", "b"), "assistant", text, True)],
        view=view, limits=FormatLimits(max_chars=budget),
    )
    assert result.text == expected
    assert result.mappings[0].changes == changes


@pytest.mark.parametrize("view", ["messages", "raw", "asciidoc"])
@pytest.mark.parametrize("budget", [0, 1, 11, 30, 200])
def test_bounded_outputs_and_spans_with_expanding_unsafe_input(view, budget):
    events = [FormatEvent(SourceRef("a", str(i)), "assistant", "<&\x1b" * 1000, True, raw="<&\x1b" * 1000)
              for i in range(5)]
    result = format_events(events, view=view, limits=FormatLimits(max_chars=budget, max_event_chars=20))
    assert len(result.text) <= budget
    assert len(result.mappings) == 5
    assert all(0 <= m.start <= m.end <= len(result.text) for m in result.mappings)
    assert all(m.omission == "output_limit" or "truncated" in m.changes for m in result.mappings)
    assert [m.reference.source for m in result.mappings] == ["0", "1", "2", "3", "4"]


def test_event_limit_does_not_pull_a_hidden_lookahead_or_claim_exhaustion():
    consumed = []

    def endless_events():
        index = 0
        while True:
            consumed.append(index)
            yield FormatEvent(SourceRef("stream", str(index)), "assistant", "X", True)
            index += 1

    stream = endless_events()
    limits = FormatLimits(max_events=2)
    result = format_events(stream, limits=limits)
    assert consumed == [0, 1]
    assert result.text == "Assistant:\nX\n\nAssistant:\nX"
    assert result.input_exhausted is False
    assert next(stream).reference.source == "2"
    exact_batch = format_events([FormatEvent(SourceRef("a", "b"), "user", "X", True)], limits=FormatLimits(max_events=1))
    assert exact_batch.input_exhausted is False
    assert format_events([]).input_exhausted is True


def test_iterator_failure_is_visible_and_not_retried():
    def broken_events():
        yield FormatEvent(SourceRef("a", "b"), "assistant", "first", True)
        raise RuntimeError("source unavailable")

    with pytest.raises(RuntimeError, match="source unavailable"):
        format_events(broken_events())


@pytest.mark.parametrize("kwargs, error", [
    ({"kind": "", "reference": SourceRef("a", "b")}, ValueError),
    ({"kind": "user", "reference": "not a reference"}, TypeError),
    ({"kind": "user", "reference": SourceRef("a", "b"), "complete": 1}, TypeError),
    ({"kind": "user", "reference": SourceRef("a", "b"), "text": {"not": "text"}}, TypeError),
    ({"kind": "user", "reference": SourceRef("a", "b"), "raw": b"bytes"}, TypeError),
    ({"kind": "user", "reference": SourceRef("a", "b"), "raw_format": "xml"}, ValueError),
])
def test_malformed_view_inputs_fail_without_coercion(kwargs, error):
    with pytest.raises(error):
        FormatEvent(**kwargs)


@pytest.mark.parametrize("kwargs", [
    {"origin": "", "source": "x"},
    {"origin": "a", "source": "x" * 513},
    {"origin": "a", "source": "x", "turn": ""},
    {"origin": "a", "source": "x", "sequence": -1},
    {"origin": "a", "source": "x", "sequence": True},
])
def test_invalid_original_references_are_rejected(kwargs):
    with pytest.raises(ValueError):
        SourceRef(**kwargs)


@pytest.mark.parametrize("kwargs", [
    {"max_events": 0}, {"max_chars": -1}, {"max_event_chars": -1}, {"max_events": True},
])
def test_invalid_limits_are_rejected(kwargs):
    with pytest.raises(ValueError):
        FormatLimits(**kwargs)


def test_invalid_selection_and_items_fail_without_exposing_payloads():
    with pytest.raises(ValueError, match="view must"):
        format_events([], view="html")
    with pytest.raises(ValueError, match="kinds must"):
        format_events([], kinds="assistant")
    with pytest.raises(TypeError, match="limits must"):
        format_events([], limits=None)
    with pytest.raises(TypeError, match="event at input index 0 must be a FormatEvent") as error:
        format_events([{"private": "do not interpolate arbitrary objects"}])
    assert "private" not in str(error.value)


def test_calls_do_not_share_history_or_mutate_evidence():
    event = FormatEvent(SourceRef("user", "original"), "user", "Evidence", True)
    first = format_events([event])
    assert format_events([]).text == ""
    assert format_events([event]) == first
    with pytest.raises(FrozenInstanceError):
        event.text = "Changed"
    with pytest.raises(FrozenInstanceError):
        first.mappings[0].reference.source = "Changed"


def test_documented_report_example():
    event = FormatEvent(
        reference=SourceRef("tool/search", "invocation/9/result", "turn-3", 7),
        kind="tool", text="Found 2 reports.", complete=True,
        raw='{"count":2}', raw_format="json",
    )
    readable = format_events([event])
    assert readable.text == "Tool observation:\nFound 2 reports."
    assert readable.mappings[0].reference == event.reference
    assert format_events([event], view="raw").text == (
        'Raw JSON (unvalidated) / Tool observation:\n{"count":2}'
    )
