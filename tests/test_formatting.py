"""Standalone formatter behavior and installed durable chat inspection."""

from contextlib import closing
from dataclasses import FrozenInstanceError, asdict
import inspect
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import textwrap
import traceback
import weakref

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from test_cli import (
    KEY, installed_cli, provider, saved_state_snapshot, sse_reply, sse_wire, stream_events,
)
from plaino.cancellation import CancellationRequested, CancellationToken  # noqa: E402
from plaino.formatting import (  # noqa: E402
    EventMapping,
    FormatEvent,
    FormatLimits,
    SourceRange,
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

    token = CancellationToken(turn_id="active-preview")
    before = token.snapshot()
    active = format_events(
        events, view=view, kinds=frozenset({"assistant", unknown, "tool", "user"}),
        cancellation=token,
    )
    assert active == result
    assert all(mapping.reference is ref for mapping in active.mappings)
    assert token.snapshot() == before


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


def test_source_range_rejects_non_body_and_partial_selections():
    reference = SourceRef("archive", "reply")
    reply = FormatEvent(reference, "assistant", "A\tB\\u0009C", True)
    events = [reply, FormatEvent(reference, "assistant", "partial"), reply]
    plain = format_events(events)
    with pytest.raises(ValueError, match="trace_ranges=True"):
        plain.source_range(12, 18)
    with pytest.raises(TypeError, match="trace_ranges"):
        format_events(events, trace_ranges=1)
    result = format_events(events, trace_ranges=True)
    assert (result.text, result.mappings, result.input_exhausted) == (
        plain.text, plain.mappings, plain.input_exhausted,
    )
    assert result.mappings[1].omission == "incomplete"
    assert result.text[12:18] == result.text[19:25] == r"\u0009"
    selected = result.source_range(12, 18)
    assert selected == SourceRange(0, reference, "text", 1, 2)
    with pytest.raises(FrozenInstanceError):
        selected.start = 0
    assert result.source_range(20, 24) == SourceRange(0, reference, "text", 4, 8)
    assert result.source_range(39, 54) == SourceRange(2, reference, "text", 0, 10)
    for start, end in [(-1, 12), (12, 12), (18, 12), (53, 55), (0, 1), (10, 12),
                       (26, 28), (25, 40), (13, 18), (12, 17), (13, 15)]:
        with pytest.raises(ValueError):
            result.source_range(start, end)
    for start, end in [(True, 12), (12, 18.0), (None, 18)]:
        with pytest.raises(TypeError):
            result.source_range(start, end)


def test_trace_only_reads_bounded_prefix_and_does_not_retain_body():
    reads = []

    class Original(str):
        def __getitem__(self, index):
            reads.append(index)
            return super().__getitem__(index)

    body = Original("A\t" + "x" * 1_000_000)
    original = weakref.ref(body)
    reference = SourceRef("archive", "large")
    reader = iter([FormatEvent(reference, "assistant", body, True), "unread"])
    result = format_events(reader, limits=FormatLimits(max_events=1, max_chars=13), trace_ranges=True)
    assert result.text == "Assistant:\nA" and result.mappings[0].changes == ("truncated",)
    assert not result.input_exhausted and next(reader) == "unread"
    del reader, body
    assert original() is None
    assert result.source_range(11, 12) == SourceRange(0, reference, "text", 0, 1)
    assert reads == [0, 1]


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

    continued = format_events(stream, limits=limits, cancellation=CancellationToken())
    assert consumed == [0, 1, 2, 3, 4]
    assert continued.text == "Assistant:\nX\n\nAssistant:\nX"
    assert continued.input_exhausted is False
    assert next(stream).reference.source == "5"


def test_iterator_failure_is_visible_and_not_retried():
    def broken_events():
        yield FormatEvent(SourceRef("a", "b"), "assistant", "first", True)
        raise RuntimeError("source unavailable")

    with pytest.raises(RuntimeError, match="source unavailable"):
        format_events(broken_events())


@pytest.mark.parametrize("manage_iterator", [False, True])
def test_file_preview_releases_only_owned_reader_without_lookahead(tmp_path, manage_iterator):
    archive = tmp_path / "original.txt"
    original = "Use Python 3.14\nKeep the next event\n"
    archive.write_text(original, encoding="utf-8")
    ref = SourceRef("archive", "original.txt", "turn-7", 4)
    handles, pulls = [], []

    def read_events():
        with archive.open(encoding="utf-8") as handle:
            handles.append(handle)
            for index, line in enumerate(handle):
                pulls.append(index)
                yield FormatEvent(ref, "assistant", line.rstrip("\n"), True)

    stream = read_events()  # Strongly retained through all handle-state checks.
    assert handles == pulls == []
    try:
        result = format_events(
            stream, limits=FormatLimits(max_events=1), manage_iterator=manage_iterator,
        )
        assert result.text == "Assistant:\nUse Python 3.14"
        assert result.mappings == (EventMapping(0, ref, "assistant", True, 0, 26),)
        assert result.mappings[0].reference is ref
        assert result.input_exhausted is False
        assert pulls == [0]
        assert len(handles) == 1
        assert handles[0].closed is manage_iterator
        assert archive.read_text(encoding="utf-8") == original
        if not manage_iterator:
            assert next(stream).text == "Keep the next event"
            assert pulls == [0, 1]
    finally:
        if not manage_iterator:
            stream.close()


def test_managed_file_reader_reports_observed_exhaustion(tmp_path):
    archive = tmp_path / "original.txt"
    archive.write_text("Use Python 3.14", encoding="utf-8")
    handles, pulls = [], []
    ref = SourceRef("archive", "original.txt")

    def read_events():
        with archive.open(encoding="utf-8") as handle:
            handles.append(handle)
            pulls.append(0)
            yield FormatEvent(ref, "assistant", handle.read(), True)

    stream = read_events()
    result = format_events(stream, manage_iterator=True)
    assert handles[0].closed
    assert pulls == [0]
    assert result.input_exhausted is True
    assert result.text == "Assistant:\nUse Python 3.14"
    assert result.mappings == (EventMapping(0, ref, "assistant", True, 0, 26),)


@pytest.mark.parametrize("options, error", [
    ({"manage_iterator": 1}, TypeError),
    ({"manage_iterator": None}, TypeError),
    ({"manage_iterator": "yes"}, TypeError),
    ({"manage_iterator": True, "view": "html"}, ValueError),
    ({"manage_iterator": True, "limits": None}, TypeError),
    ({"manage_iterator": True, "kinds": "assistant"}, ValueError),
])
def test_invalid_managed_options_do_not_acquire_or_close_reader(options, error):
    class Unopened:
        def __iter__(self):
            pytest.fail("invalid options must not acquire a reader")

        def close(self):
            pytest.fail("invalid options must not close the iterable")

    with pytest.raises(error):
        format_events(Unopened(), **options)


@pytest.mark.parametrize("ending", ["bounded", "exhausted", "malformed", "failure"])
def test_managed_call_acquires_once_and_closes_only_acquired_iterator_once(ending):
    ref = SourceRef("archive", "entry")
    event = FormatEvent(ref, "assistant", "X", True)
    failure = RuntimeError("read failed")
    calls = []

    class Reader:
        def __next__(self):
            calls.append("pull")
            if ending == "malformed":
                return object()
            if calls.count("pull") == 1:
                return event
            if ending == "failure":
                raise failure
            raise StopIteration

        def __iter__(self):
            pytest.fail("the acquired iterator must not be reacquired")

        def close(self):
            calls.append("close")

    reader = Reader()

    class Archive:
        def __iter__(self):
            calls.append("acquire")
            return reader

        def close(self):
            pytest.fail("only the acquired reader is owned")

    limits = FormatLimits(max_events=1 if ending == "bounded" else 3)
    if ending in ("malformed", "failure"):
        with pytest.raises(TypeError if ending == "malformed" else RuntimeError) as caught:
            format_events(Archive(), limits=limits, manage_iterator=True)
        if ending == "failure":
            assert caught.value is failure
        else:
            assert str(caught.value) == "event at input index 0 must be a FormatEvent"
    else:
        result = format_events(Archive(), limits=limits, manage_iterator=True)
        assert result.input_exhausted is (ending == "exhausted")
        assert result.text == "Assistant:\nX"
    expected_pulls = 1 if ending in ("bounded", "malformed") else 2
    assert calls == ["acquire"] + ["pull"] * expected_pulls + ["close"]


def test_failed_acquisition_does_not_close_iterable():
    failure = RuntimeError("cannot acquire reader")

    class Archive:
        def __iter__(self):
            raise failure

        def close(self):
            pytest.fail("failed acquisition must not transfer ownership")

    with pytest.raises(RuntimeError) as caught:
        format_events(Archive(), manage_iterator=True)
    assert caught.value is failure


@pytest.mark.parametrize("view, expected, changes", [
    ("messages", "Assistant:\n<", ("truncated",)),
    ("raw", "Raw JSON (unvalidated) / Assistant:\n{", ("json_unvalidated", "truncated")),
    ("asciidoc", "== Assistant\n\n&#60;", ("asciidoc_escaped", "truncated")),
])
def test_managed_iterators_without_close_keep_view_selection_and_budgets(view, expected, changes):
    ref = SourceRef("archive", "entry")
    events = [
        FormatEvent(ref, "assistant", "<A", True, raw="{A", raw_format="json"),
        FormatEvent(ref, "tool", "exclude", True, raw="exclude"),
    ]
    result = format_events(
        events, view=view, kinds=frozenset({"assistant"}),
        limits=FormatLimits(max_event_chars=1), manage_iterator=True,
    )
    assert result.text == expected
    assert result.mappings == (
        EventMapping(0, ref, "assistant", True, 0, len(expected), changes=changes),
        EventMapping(1, ref, "tool", True, len(expected), len(expected), "filtered"),
    )
    assert result.input_exhausted is True
    assert events[0].text == "<A" and events[0].raw == "{A"
    for cancellation in (None, CancellationToken()):
        assert format_events(
            events, view=view, kinds=frozenset({"assistant"}),
            limits=FormatLimits(max_event_chars=1), manage_iterator=True,
            cancellation=cancellation,
        ) == result
        assert events[0].text == "<A" and events[0].raw == "{A"


@pytest.mark.parametrize("cancellation", [False, 1, "stop", object()])
def test_invalid_cancellation_does_not_acquire_or_close_events(cancellation):
    class Unopened:
        def __iter__(self):
            pytest.fail("invalid cancellation must not acquire events")

        def close(self):
            pytest.fail("no reader was acquired")

    with pytest.raises(TypeError, match="^cancellation must be a CancellationToken or None$"):
        format_events(Unopened(), cancellation=cancellation, manage_iterator=True)


def test_requested_cancellation_precedes_acquisition_even_with_zero_budget():
    token = CancellationToken(turn_id="preview-7")
    token.request("  Stop preview \U0001f6d1  ")
    before = token.snapshot()

    class Unopened:
        def __iter__(self):
            pytest.fail("requested preview must not acquire events")

        def close(self):
            pytest.fail("no reader was acquired")

    with pytest.raises(CancellationRequested) as caught:
        format_events(
            Unopened(), cancellation=token, manage_iterator=True,
            limits=FormatLimits(max_chars=0, max_event_chars=0),
        )
    assert (caught.value.reason, caught.value.turn_id) == ("  Stop preview \U0001f6d1  ", "preview-7")
    assert token.snapshot() == before


@pytest.mark.parametrize("manage_iterator", [False, True])
def test_cancelled_file_preview_preserves_original_and_explicit_reader_ownership(tmp_path, manage_iterator):
    archive = tmp_path / "original.txt"
    original = "Use Python 3.14\nKeep the next event: caf\u00e9\n".encode("utf-8")
    archive.write_bytes(original)
    refs = (
        SourceRef("archive", "original.txt", "turn-7", 0),
        SourceRef("archive", "original.txt", "turn-7", 1),
    )
    token = CancellationToken(turn_id="preview-7")
    handles, pulls, closes = [], [], []

    def read_events():
        with archive.open(encoding="utf-8") as handle:
            handles.append(handle)
            for index, line in enumerate(handle):
                pulls.append(index)
                if index == 0:
                    token.request("host stopped original preview")
                yield FormatEvent(refs[index], "assistant", line.rstrip("\n"), True)

    stream = read_events()  # Retain it so GC cannot release the file for the formatter.

    class Reader:
        def __iter__(self):
            return self

        def __next__(self):
            return next(stream)

        def close(self):
            closes.append("reader")
            stream.close()

    reader = Reader()

    class Archive:
        def __iter__(self):
            return reader

        def close(self):
            pytest.fail("the distinct iterable is never owned")

    try:
        with pytest.raises(CancellationRequested) as caught:
            format_events(Archive(), manage_iterator=manage_iterator, cancellation=token)
        assert (caught.value.reason, caught.value.turn_id) == ("host stopped original preview", "preview-7")
        assert pulls == [0]
        assert closes == (["reader"] if manage_iterator else [])
        assert len(handles) == 1 and handles[0].closed is manage_iterator
        assert archive.read_bytes() == original
        assert not token.snapshot().stopped and not token.snapshot().closed
        assert not token.snapshot().external_outcome_unknown
        if not manage_iterator:
            resumed = format_events(reader, limits=FormatLimits(max_events=1))
            assert resumed.text == "Assistant:\nKeep the next event: caf\u00e9"
            assert resumed.mappings == (EventMapping(0, refs[1], "assistant", True, 0, 36),)
            assert resumed.mappings[0].reference is refs[1]
            assert resumed.input_exhausted is False
            assert pulls == [0, 1] and closes == []
    finally:
        stream.close()
    assert handles[0].closed
    assert archive.read_bytes() == original


@pytest.mark.parametrize("stage", ["acquire", "exhaustion", "close"])
@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_cancellation_at_reader_boundaries_prevents_completed_preview(stage, cleanup_fails):
    token = CancellationToken(turn_id="boundary-preview")
    calls = []
    cleanup = OSError("reader close failed")

    class Reader:
        def __next__(self):
            calls.append("pull")
            if stage == "exhaustion":
                token.request(stage)
            raise StopIteration

        def close(self):
            calls.append("close")
            if stage == "close":
                token.request(stage)
            if cleanup_fails:
                raise cleanup

    reader = Reader()

    class Archive:
        def __iter__(self):
            calls.append("acquire")
            if stage == "acquire":
                token.request(stage)
            return reader

        def close(self):
            pytest.fail("only the acquired reader may be closed")

    with pytest.raises(CancellationRequested) as caught:
        format_events(Archive(), cancellation=token, manage_iterator=True)
    assert (caught.value.reason, caught.value.turn_id) == (stage, "boundary-preview")
    assert caught.value.__cause__ is (cleanup if cleanup_fails else None)
    assert calls == (["acquire", "close"] if stage == "acquire" else ["acquire", "pull", "close"])
    assert not token.snapshot().stopped and not token.snapshot().closed


@pytest.mark.parametrize("manage_iterator", [False, True])
def test_exhaustion_cancellation_keeps_reader_return_out_of_traceback(manage_iterator):
    token = CancellationToken(turn_id="saved-preview")
    metadata = "archive-only footer"

    def saved_events():
        yield FormatEvent(SourceRef("archive", "item"), "assistant", "Saved answer", True)
        token.request("dismiss preview")
        return metadata

    with pytest.raises(CancellationRequested) as caught:
        format_events(
            saved_events(), kinds=frozenset(), limits=FormatLimits(max_chars=0),
            manage_iterator=manage_iterator, cancellation=token,
        )
    assert (caught.value.reason, caught.value.turn_id) == ("dismiss preview", "saved-preview")
    assert caught.value.__cause__ is None
    assert caught.value.__context__ is None
    assert metadata not in "".join(traceback.format_exception(caught.value))


def test_failed_acquisition_preserves_failure_and_closes_no_unacquired_resource():
    token = CancellationToken()
    failure = RuntimeError("acquisition failed after request")

    class Archive:
        def __iter__(self):
            token.request("stop acquisition")
            raise failure

        def close(self):
            pytest.fail("failed acquisition transfers no ownership")

    with pytest.raises(RuntimeError) as caught:
        format_events(Archive(), cancellation=token, manage_iterator=True)
    assert caught.value is failure
    assert caught.value.__cause__ is None


@pytest.mark.parametrize("view", ["messages", "raw", "asciidoc"])
@pytest.mark.parametrize("request_index", [0, 4096])
@pytest.mark.parametrize("trace_ranges", [False, True])
def test_body_cancellation_stops_within_4096_original_characters(view, request_index, trace_ranges):
    token = CancellationToken(turn_id="body-preview")
    reads, calls = [], []

    class Original(str):
        def __getitem__(self, index):
            reads.append(index)
            if index == request_index:
                token.request("stop escaping original")
            return super().__getitem__(index)

    body = Original("<\x1b" * 5000)
    event = FormatEvent(SourceRef("archive", "long-event", "turn-1", 7), "assistant", body, True, raw=body)

    class Reader:
        def __iter__(self):
            return self

        def __next__(self):
            calls.append("pull")
            return event

        def close(self):
            calls.append("close")

    with pytest.raises(CancellationRequested) as caught:
        format_events(Reader(), view=view, cancellation=token, manage_iterator=True, trace_ranges=trace_ranges)
    assert (caught.value.reason, caught.value.turn_id) == ("stop escaping original", "body-preview")
    assert request_index < len(reads) <= request_index + 4096
    assert reads == list(range(len(reads)))
    assert calls == ["pull", "close"]
    assert event.text is body and event.raw is body
    assert not token.snapshot().stopped and not token.snapshot().closed


def test_final_checkpoint_prevents_return_of_bounded_borrowed_preview():
    reads = []

    class StopAtCompletion(CancellationToken):
        def checkpoint(self):
            # The body-end checkpoint sees no request. Request immediately after
            # it; only the final checkpoint can stop this max_events=1 preview.
            super().checkpoint()
            if reads and not self.requested:
                self.request("stop before returning")

    token = StopAtCompletion(turn_id="final-preview")

    class Original(str):
        def __getitem__(self, index):
            reads.append(index)
            return super().__getitem__(index)

    event = FormatEvent(SourceRef("archive", "entry"), "assistant", Original("X"), True)
    reader = iter([event, event])
    with pytest.raises(CancellationRequested) as caught:
        format_events(reader, cancellation=token, limits=FormatLimits(max_events=1))
    assert (caught.value.reason, caught.value.turn_id) == ("stop before returning", "final-preview")
    assert reads == [0]
    assert next(reader) is event


@pytest.mark.parametrize("fail_iteration", [False, True])
@pytest.mark.parametrize("cancel_during_close", [False, True])
def test_token_request_during_failing_close_respects_iteration_failure(fail_iteration, cancel_during_close):
    primary = RuntimeError("iteration failed")
    cleanup = OSError("close failed")
    calls = []
    token = CancellationToken(turn_id="closing-preview")

    class Reader:
        def __iter__(self):
            return self

        def __next__(self):
            calls.append("pull")
            if fail_iteration:
                raise primary
            return FormatEvent(SourceRef("archive", "entry"), "assistant", "X", True)

        def close(self):
            calls.append("close")
            if cancel_during_close:
                token.request("stop at failing close")
            raise cleanup

    expected_type = CancellationRequested if cancel_during_close else OSError
    if fail_iteration:
        expected_type = RuntimeError
    with pytest.raises(expected_type) as caught:
        format_events(Reader(), limits=FormatLimits(max_events=1), manage_iterator=True, cancellation=token)
    if fail_iteration:
        assert caught.value is primary
    elif not cancel_during_close:
        assert caught.value is cleanup
    else:
        assert caught.value.reason == "stop at failing close"
        assert caught.value.turn_id == "closing-preview"
    assert caught.value.__cause__ is (cleanup if fail_iteration or cancel_during_close else None)
    assert calls == ["pull", "close"]


@pytest.mark.parametrize("fail_iteration", [False, True])
def test_cleanup_failure_blocks_preview_and_preserves_exact_primary(fail_iteration):
    primary = RuntimeError("iteration failed")
    cleanup = OSError("close failed")
    calls = []

    class Reader:
        def __iter__(self):
            return self

        def __next__(self):
            calls.append("pull")
            if fail_iteration:
                raise primary
            return FormatEvent(SourceRef("archive", "entry"), "assistant", "X", True)

        def close(self):
            calls.append("close")
            raise cleanup

    with pytest.raises(RuntimeError if fail_iteration else OSError) as caught:
        format_events(Reader(), limits=FormatLimits(max_events=1), manage_iterator=True)
    assert caught.value is (primary if fail_iteration else cleanup)
    assert caught.value.__cause__ is (cleanup if fail_iteration else None)
    assert calls == ["pull", "close"]


@pytest.mark.parametrize("deferred_kind", ["coroutine", "generator", "awaitable", "iterator", "async_generator"])
def test_deferred_close_is_rejected_without_running_or_scheduling(deferred_kind):
    calls = []

    async def coroutine():
        calls.append("deferred body")

    def generator():
        calls.append("deferred body")
        yield

    async def async_generator():
        calls.append("deferred body")
        yield

    class Awaitable:
        def __await__(self):
            pytest.fail("deferred close must not be awaited")

    class DeferredIterator:
        def __iter__(self):
            pytest.fail("deferred close must not be iterated")

        def __next__(self):
            pytest.fail("deferred close must not be advanced")

    make_deferred = {
        "coroutine": coroutine, "generator": generator, "awaitable": Awaitable,
        "iterator": DeferredIterator, "async_generator": async_generator,
    }[deferred_kind]
    deferred = make_deferred()

    class Reader:
        def __iter__(self):
            return self

        def __next__(self):
            calls.append("pull")
            raise StopIteration

        def close(self):
            calls.append("close")
            return deferred

    with pytest.raises(TypeError, match="iterator close must complete synchronously"):
        format_events(Reader(), manage_iterator=True)
    assert calls == ["pull", "close"]
    if deferred_kind == "coroutine":
        assert inspect.getcoroutinestate(deferred) == inspect.CORO_CLOSED
    elif deferred_kind == "generator":
        assert inspect.getgeneratorstate(deferred) == inspect.GEN_CLOSED

    class CancellingReader(Reader):
        def close(self):
            token.request("stop at deferred close")
            return super().close()

    for cancel_during_close in (False, True):
        calls = []
        deferred = make_deferred()
        token = CancellationToken(turn_id="deferred-preview")
        reader = CancellingReader() if cancel_during_close else Reader()
        with pytest.raises(CancellationRequested if cancel_during_close else TypeError) as caught:
            format_events(reader, manage_iterator=True, cancellation=token)
        if cancel_during_close:
            assert caught.value.reason == "stop at deferred close"
            assert caught.value.turn_id == "deferred-preview"
            assert isinstance(caught.value.__cause__, TypeError)
            assert str(caught.value.__cause__) == "iterator close must complete synchronously"
        else:
            assert str(caught.value) == "iterator close must complete synchronously"
        assert calls == ["pull", "close"]
        if deferred_kind == "coroutine":
            assert inspect.getcoroutinestate(deferred) == inspect.CORO_CLOSED
        elif deferred_kind == "generator":
            assert inspect.getgeneratorstate(deferred) == inspect.GEN_CLOSED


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


def _check_installed_ranges():
    from unittest import TestCase

    from plaino.formatting import FormatEvent, FormatLimits, SourceRange, SourceRef, format_events

    reference = SourceRef("saved", "message", "turn", 2)
    body = "A\tB\\u0009C"
    reply = FormatEvent(reference, "assistant", body, True)
    mixed = "\U0001f680e\u0301\u96ea"
    raw = '{"label":"' + mixed + '",\t"id":1}'
    other = FormatEvent(reference, "assistant", mixed, True, raw, "json")
    messages = format_events([reply, other, reply], trace_ranges=True)
    assert messages.text[12:18] == messages.text[19:25] == r"\u0009"
    for start, end, expected in [(12, 18, "\t"), (19, 25, r"\u0009")]:
        selection = messages.source_range(start, end)
        assert selection.reference is reference and selection.input_index == 0
        assert body[selection.start:selection.end] == expected
    assert messages.source_range(39, 42) == SourceRange(1, reference, "text", 0, 3)
    assert messages.text[39:42] == mixed[:3]
    assert messages.source_range(57, 63) == SourceRange(2, reference, "text", 1, 2)
    serialized = format_events([reply, other], view="raw", trace_ranges=True)
    assert serialized.mappings[0].omission == "missing_raw"
    position = serialized.text.index(mixed)
    chosen = serialized.source_range(position, position + len(mixed) + 8)
    assert chosen == SourceRange(1, reference, "raw", 10, 17)
    assert raw[chosen.start:chosen.end] == mixed + '",\t'

    original = "<\n\t&"
    document = format_events(
        [FormatEvent(reference, "assistant", original, True), reply], view="asciidoc",
        limits=FormatLimits(max_chars=36), trace_ranges=True,
    )
    assert document.text == "== Assistant\n\n&#60; +\n&#92;u0009"
    assert "truncated" in document.mappings[0].changes
    assert document.mappings[1].omission == "output_limit"
    check = TestCase()
    for start, end, expected in [(14, 19, "<"), (19, 22, "\n"), (22, 32, "\t"), (14, 32, "<\n\t")]:
        selected = document.source_range(start, end)
        assert selected.field == "text" and original[selected.start:selected.end] == expected
        with check.assertRaises(ValueError):
            document.source_range(start, end - 1)
    with check.assertRaises(ValueError):
        document.source_range(32, 33)


def _inspect_installed_preview():
    from plaino.event_output import adapt_response_events
    from plaino.formatting import SourceRef, format_events
    from plaino.store import TurnStore

    with TurnStore("history.sqlite") as store:
        page = store.recovery_page("chat", limit=2, max_effects=5, max_bytes=100_000)
    assert page["exhausted"]
    published, interrupted = page["rows"]
    assert published["status"] == "published"
    assert interrupted["status"] == "needs_reconciliation"
    assert [effect["tool_call"]["type"] for effect in interrupted["effects"]
            if effect["status"] == "unknown"] == ["model_request", "stream_publication"]

    def retained_events(turn):
        effects = {effect["tool_call"]["type"]: effect for effect in turn["effects"]}
        model = effects["model_request"]
        observation = model["result"]
        if observation is None:
            evidence = effects["stream_evidence"]["tool_call"]["arguments"]
            assert evidence["model_effect_id"] == model["effect_id"]
            observation = evidence["observation"]
        adapted = adapt_response_events(
            observation["raw_evidence"], response_id=observation["response_id"],
            origin=model["effect_id"], turn=turn["turn_id"],
        )
        return [output.event for output in adapted]

    earlier = retained_events(published)
    later = retained_events(interrupted)
    delta, = [event for event in later if event.kind == "assistant"]
    assert delta.text == "unfinished" and not delta.complete
    assert format_events(later, trace_ranges=True).text == ""
    preview = format_events(earlier + later, trace_ranges=True)
    assert preview.text == "Assistant:\nA\\u0009B\\u0009C"
    assert preview.text[12:18] == preview.text[19:25] == r"\u0009"
    tab, literal = preview.source_range(12, 18), preview.source_range(19, 25)
    source = earlier[tab.input_index]
    assert source.complete and source.kind == "assistant" and source.text == "A\tB\\u0009C"
    assert tab.reference is literal.reference is source.reference
    assert source.reference == SourceRef(
        published["effects"][0]["effect_id"], "events/2/response/output/0/content/0", published["turn_id"], 2,
    )
    assert tab.input_index == literal.input_index and tab.field == literal.field == "text"
    assert source.text[tab.start:tab.end] == "\t"
    assert source.text[literal.start:literal.end] == r"\u0009"
    print(f"{tab.field}[{tab.start}:{tab.end}] {literal.field}[{literal.start}:{literal.end}]",
          interrupted["status"])


def test_installed_preview_ranges_survive_interrupted_chat_restart(tmp_path, installed_cli, provider):
    _, target = installed_cli
    root = Path(__file__).resolve().parents[1]
    assert not target.resolve().is_relative_to(root) and not tmp_path.resolve().is_relative_to(root)
    bootstrap = (
        f"import sys, runpy, pathlib; sys.path.insert(0, {str(target)!r})\n"
        "import plaino.formatting\n"
        "assert pathlib.Path(plaino.formatting.__file__).resolve().is_relative_to(pathlib.Path(sys.path[0]).resolve())\n"
    )
    base, requests, replies = provider
    state = tmp_path / "history.sqlite"
    body = "A\tB\\u0009C"
    complete = stream_events(body)
    partial = stream_events("unfinished")[:-1]
    partial[0]["response"]["id"] = "resp_interrupted"
    for events in (complete, partial):
        for sequence, event in enumerate(events):
            event["sequence_number"] = sequence
        replies.append(sse_reply(sse_wire(events)))

    def run(program, *args):
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-W", "error", "-c", bootstrap + program, *args],
            cwd=tmp_path, env={**os.environ, "CHAT_KEY": KEY}, input="", capture_output=True,
            encoding="utf-8", timeout=20,
        )
        assert KEY not in result.stdout + result.stderr
        return result

    def prompt(text):
        return run(
            "runpy.run_module('plaino.cli', run_name='__main__')", "--durable-stream", "--state", state,
            "--model", "fixture-model", "--api-key-env", "CHAT_KEY",
            "--base-url", base.removesuffix("/v1") + "/preview/v1", text,
        )

    first = prompt("First?")
    assert (first.returncode, first.stdout, first.stderr) == (0, body + "\n", "")
    second = prompt("Next?")
    assert (second.returncode, second.stdout) == (1, "unfinished"), second.stderr
    assert "displayed text is partial" in second.stderr
    assert state.is_file()
    before = saved_state_snapshot(state)
    with closing(sqlite3.connect(state)) as database:
        assert database.execute("SELECT COUNT(*) FROM effects WHERE result_json IS NULL").fetchone() == (2,)
        assert database.execute("SELECT COUNT(*) FROM turns WHERE response_json IS NOT NULL").fetchone() == (1,)
        (role, content), = database.execute("SELECT role, content FROM messages").fetchall()
        publication = json.loads(content)
        assert role == "assistant" and publication["schema"] == "plaino.session.turn/1"
        assert publication["messages"] == [
            {"role": "user", "content": "First?"}, {"role": "assistant", "content": body},
        ]
        rows = database.execute("SELECT tool_call_json, result_json FROM effects ORDER BY rowid").fetchall()
        assert json.loads(rows[0][1])["raw_evidence"] == complete
        assert json.loads(rows[-1][0])["arguments"]["observation"]["raw_evidence"] == partial

    host = run(inspect.getsource(_check_installed_ranges) + inspect.getsource(_inspect_installed_preview)
               + "\n_check_installed_ranges()\n_inspect_installed_preview()")
    assert (host.returncode, host.stderr) == (0, "")
    assert host.stdout == "text[1:2] text[3:9] needs_reconciliation\n"
    assert saved_state_snapshot(state) == before
    blocked = prompt("Do not resend")
    assert (blocked.returncode, blocked.stdout) == (1, "")
    assert "retained outcomes require inspection" in blocked.stderr
    assert saved_state_snapshot(state) == before
    assert [request["path"] for request in requests] == ["/preview/v1/responses"] * 2
    context = [{"role": "user", "content": "First?"}]
    assert [request["body"]["input"] for request in requests] == [
        context, context + [{"role": "assistant", "content": body}, {"role": "user", "content": "Next?"}],
    ]
    assert all(request["body"]["stream"] is True for request in requests)
    print(host.stdout, end="")


@pytest.fixture
def installed_preview_host(tmp_path, installed_cli):
    _, target = installed_cli
    root = Path(__file__).resolve().parents[1]
    assert not target.resolve().is_relative_to(root) and not tmp_path.resolve().is_relative_to(root)
    bootstrap = (
        f"import sys, runpy, pathlib; sys.path.insert(0, {str(target)!r})\n"
        "import plaino.formatting\n"
        "assert pathlib.Path(plaino.formatting.__file__).resolve().is_relative_to(pathlib.Path(sys.path[0]).resolve())\n"
    )

    def run(program, *args):
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-W", "error", "-c", bootstrap + program, *args],
            cwd=tmp_path, env={**os.environ, "CHAT_KEY": KEY}, input="", capture_output=True,
            encoding="utf-8", timeout=20,
        )
        assert KEY not in result.stdout + result.stderr
        return result

    return run


class _HostLabel(str):
    def __eq__(self, other):
        return self.casefold() == other.casefold()

    def __hash__(self):
        return hash(self.casefold())

    def __str__(self):
        return self.casefold()


def _check_literal_references():
    from unittest import TestCase

    from plaino.formatting import FormatEvent, SourceRef, format_event_page, format_events

    labels = ("CI", "Path/e\u0301", "Turn/\U0001f680")
    original = SourceRef(*map(_HostLabel, labels), 2)
    plain = SourceRef(*labels, 2)
    assert (original.origin, original.source, original.turn) == labels
    assert all(type(value) is str for value in (original.origin, original.source, original.turn))
    assert original == plain and hash(original) == hash(plain)
    assert {plain: "answer"}[original] == {original: "answer"}[plain] == "answer"
    assert original != SourceRef(*labels, 3)
    assert original != SourceRef("CI", "Path/\u00e9", labels[2], 2)
    missing = SourceRef(_HostLabel("CI"), _HostLabel("Path"))
    assert missing.turn is missing.sequence is None
    for invalid in ("", "x" * 513, "\ud800"):
        with TestCase().assertRaises(ValueError):
            SourceRef(_HostLabel(invalid), "Path")

    for index in range(3):
        changed = list(labels)
        changed[index] = changed[index].lower()
        other = SourceRef(*map(_HostLabel, changed), 2)
        assert other != original and other == SourceRef(*changed, 2)
        first = FormatEvent(original, "assistant", "one", True)
        second = FormatEvent(other, "assistant", "two", True)
        batch = format_events([first, second, first], trace_ranges=True)
        for order in ((first, second), (second, first)):
            originals = {event.reference: event.text for event in order}
            assert len(originals) == 2
            assert originals[plain] == "one" and originals[SourceRef(*changed, 2)] == "two"
            for position, event in enumerate((first, second, first)):
                end = batch.mappings[position].end
                selected = batch.source_range(end - 3, end)
                assert selected.input_index == position
                assert originals[selected.reference] == batch.text[end - 3:end] == event.text
                page = format_event_page(event)
                choice = page.output.source_range(11, 14)
                assert choice.input_index == 0 and originals[choice.reference] == event.text


def test_source_refs_use_literal_origin_path_and_turn(installed_preview_host):
    host = installed_preview_host(inspect.getsource(_HostLabel) + inspect.getsource(_check_literal_references)
                                  + "\n_check_literal_references()")
    assert (host.returncode, host.stderr) == (0, ""), host.stderr


def _reopen_answers():
    import sys

    from plaino.event_output import adapt_response_events
    from plaino.formatting import FormatLimits, SourceRange, SourceRef, format_event_page, format_events
    from plaino.store import TurnStore

    def recover(store, session):
        page = store.recovery_page(session, limit=2, max_effects=5, max_bytes=100_000)
        assert page["exhausted"]
        return page["rows"]

    def adapt(observation, session):
        outputs = adapt_response_events(
            observation["raw_evidence"], response_id=observation["response_id"], origin=_HostLabel(session),
        )
        return [output.event for output in outputs]

    with TurnStore("review.sqlite", read_only=True) as store:
        upper, = recover(store, "CI")
        lower, interrupted = recover(store, "ci")

    entries = []
    selections = []
    for session, published in (("CI", upper), ("ci", lower)):
        assert published["status"] == "published"
        model, = [effect for effect in published["effects"] if effect["tool_call"]["type"] == "model_request"]
        observation = model["result"]
        answer, = [event for event in adapt(observation, session) if event.kind == "assistant" and event.complete]
        content = observation["raw_evidence"][2]["response"]["output"][0]["content"][0]
        entries.append((answer.reference, content))
        preview = format_event_page(answer, limits=FormatLimits(max_chars=15))
        assert preview.output.text == "Assistant:\n" + content["text"]
        selected = preview.output.source_range(11, 15)
        expected = SourceRef(session, "events/2/response/output/0/content/0", "resp_fixture", 2)
        assert selected == SourceRange(0, expected, "text", 0, 4)
        selections.append(selected)

    assert interrupted["status"] == "needs_reconciliation"
    model, publication, evidence = interrupted["effects"]
    assert [model["tool_call"]["type"], publication["tool_call"]["type"]] == ["model_request", "stream_publication"]
    assert model["status"] == publication["status"] == "unknown"
    assert [interrupted["turn_id"], model["effect_id"], publication["effect_id"]] == sys.argv[1:]
    arguments = evidence["tool_call"]["arguments"]
    assert arguments["model_effect_id"] == model["effect_id"]
    assert arguments["observation"]["response_id"] == "pending"
    partial = adapt(arguments["observation"], "ci")
    assert format_events(partial).text == ""
    assert "draft" in format_events(partial, view="raw").text

    for order in (entries, reversed(entries)):
        originals = dict(order)
        resolved = [originals[item.reference][item.field][item.start:item.end] for item in selections]
        assert resolved == ["3.14", "3.13"], resolved
    print(" | ".join(f"{item.reference.origin} -> {text}" for item, text in zip(selections, resolved)))
    print("ci:", interrupted["status"])


def test_installed_reopened_preview_references_keep_distinct_origins(tmp_path, installed_preview_host, provider):
    base, requests, replies = provider
    state = tmp_path / "review.sqlite"
    partial = stream_events("draft")[:-1]
    partial[0]["response"]["id"] = "pending"
    for events in (stream_events("3.14"), stream_events("3.13"), partial):
        for sequence, event in enumerate(events):
            event["sequence_number"] = sequence
        replies.append(sse_reply(sse_wire(events)))

    def prompt(session, text):
        return installed_preview_host(
            "runpy.run_module('plaino.cli', run_name='__main__')", "--anonymous", "--durable-stream",
            "--model", "fixture", "--base-url", base.removesuffix("/v1") + f"/{session}/v1",
            "--state", state, "--session-id", session, text,
        )

    question = {"role": "user", "content": "Which release?"}
    for session, answer in (("CI", "3.14"), ("ci", "3.13")):
        result = prompt(session, question["content"])
        assert (result.returncode, result.stdout, result.stderr) == (0, answer + "\n", "")
    stopped = prompt("ci", "Any change?")
    assert (stopped.returncode, stopped.stdout) == (1, "draft"), stopped.stderr
    assert "displayed text is partial" in stopped.stderr
    ci_history = [question, {"role": "assistant", "content": "3.13"}]
    assert [request["body"]["input"] for request in requests] == [
        [question], [question], ci_history + [{"role": "user", "content": "Any change?"}],
    ]
    assert all(request["body"]["stream"] is True and request["authorization"] is None for request in requests)
    before = saved_state_snapshot(state)
    with closing(sqlite3.connect(state.as_uri() + "?mode=ro", uri=True)) as database:
        rows = database.execute("SELECT session_id, content FROM messages ORDER BY session_id")
        saved = [(session, json.loads(content)["messages"]) for session, content in rows]
        assert saved == [("CI", [question, {"role": "assistant", "content": "3.14"}]), ("ci", ci_history)]
        unknown = database.execute(
            "SELECT turn_id, effect_id, json_extract(tool_call_json, '$.type') FROM effects JOIN turns USING(turn_id) "
            "WHERE session_id='ci' AND response_json IS NULL AND result_json IS NULL ORDER BY effects.rowid"
        ).fetchall()
    (turn_id, model_id, model_kind), (publication_turn, publication_id, publication_kind) = unknown
    assert turn_id == publication_turn
    assert (model_kind, publication_kind) == ("model_request", "stream_publication")
    host = installed_preview_host(
        inspect.getsource(_HostLabel) + inspect.getsource(_reopen_answers) + "\n_reopen_answers()",
        turn_id, model_id, publication_id,
    )
    assert (host.returncode, host.stderr) == (0, ""), host.stderr
    expected = " | ".join(f"{session} -> {messages[1]['content']}" for session, messages in saved)
    assert host.stdout == expected + "\nci: needs_reconciliation\n"
    assert saved_state_snapshot(state) == before
    blocked = prompt("ci", "Do not repeat")
    assert (blocked.returncode, blocked.stdout) == (1, "")
    assert "retained outcomes require inspection" in blocked.stderr
    assert turn_id in blocked.stderr and model_id in blocked.stderr
    assert saved_state_snapshot(state) == before
    assert [request["path"] for request in requests] == ["/CI/v1/responses", "/ci/v1/responses", "/ci/v1/responses"]
    print(host.stdout, end="")
