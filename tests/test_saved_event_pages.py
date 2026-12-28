"""Local, bounded inspection of a retained publication and an unresolved stream."""

from contextlib import closing
import inspect
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys

import pytest

from plaino.cancellation import CancellationRequested, CancellationToken
from plaino.formatting import FormatEvent, FormatLimits, SourceRange, SourceRef, format_event_page
from test_cli import (
    KEY, installed_cli, provider, saved_state_snapshot, sse_reply, sse_wire, stream_events,
)


def test_end_omission_and_no_progress_are_distinct():
    reference = SourceRef("archive", "one")
    reply = FormatEvent(reference, "assistant", "abc", True)
    empty = FormatEvent(reference, "assistant", "", True)
    for event, start in ((empty, 0), (reply, 3)):
        page = format_event_page(event, start=start)
        assert page.status == "end" and page.next_start is None
        assert page.source == SourceRange(0, reference, "text", start, start)
        assert page.output.text == "Assistant:\n" and not page.output.mappings[0].changes

    for event, view, reason in (
        (reply, "raw", "missing_raw"),
        (FormatEvent(reference, "assistant", complete=True), "messages", "missing_text"),
        (FormatEvent(reference, "metadata", "abc", True), "asciidoc", "unsupported_kind"),
        (FormatEvent(reference, "assistant", "abc"), "messages", "incomplete"),
    ):
        page = format_event_page(event, view=view)
        assert page.status == "omitted" and page.next_start is None
        assert page.output.text == "" and page.output.mappings[0].omission == reason

    for limits, expected in (
        (FormatLimits(max_event_chars=0), "Assistant:\n"), (FormatLimits(max_chars=10), ""),
    ):
        page = format_event_page(reply, start=1, limits=limits)
        assert page.status == "blocked" and page.next_start is None
        assert page.source == SourceRange(0, reference, "text", 1, 1)
        assert page.output.text == expected
    for invalid in (True, False, 1.0, "1", None):
        with pytest.raises(TypeError):
            format_event_page(reply, start=invalid)
    for invalid in (-1, 4):
        with pytest.raises(ValueError):
            format_event_page(reply, start=invalid)
    with pytest.raises(ValueError):
        format_event_page(reply, view="raw", start=1)


def test_late_page_reads_only_the_requested_window_and_honors_cancellation():
    reads = []
    token = CancellationToken()
    start = 1_000_001

    class Original(str):
        def __getitem__(self, index):
            assert type(index) is int and start <= index < start + 4096
            reads.append(index)
            if index == start + 3:
                token.request("stop paging")
            return super().__getitem__(index)

    body = Original("x" * start + "🚀é" + "y" * start)
    event = FormatEvent(SourceRef("archive", "long"), "assistant", body, True)
    for limits in (FormatLimits(max_event_chars=2), FormatLimits(max_chars=13)):
        page = format_event_page(event, start=start, limits=limits)
        assert page.output.text == "Assistant:\n🚀é" and page.next_start == start + 2
        assert reads == [start, start + 1]
        reads.clear()
    with pytest.raises(CancellationRequested, match="stop paging"):
        format_event_page(event, start=start, cancellation=token)
    assert 4 <= len(reads) <= 4096 and reads == list(range(start, start + len(reads)))
    reads.clear()
    with pytest.raises(CancellationRequested):
        format_event_page(event, start=start, cancellation=token)
    assert not reads


def _check_rendering(reply):
    from plaino.formatting import FormatEvent, FormatLimits, SourceRange, format_event_page, format_events

    reference = reply.reference
    limits = FormatLimits(max_chars=18)
    first = format_event_page(reply, limits=limits)
    assert first.output.text == "Assistant:\nA\\u0009"
    assert first.source == SourceRange(0, reference, "text", 0, 2)
    assert first.status == "more" and first.next_start == 2
    assert first.output.mappings[0].changes == ("controls_escaped", "truncated")
    last = format_event_page(reply, start=first.next_start, limits=limits)
    assert last.output.text == "Assistant:\n3.14"
    assert last.source == SourceRange(0, reference, "text", 2, 6)
    assert last.status == "end" and last.next_start is None
    digit = last.output.source_range(14, 15)
    assert digit == SourceRange(0, reference, "text", 5, 6)
    assert reply.text[digit.start:digit.end] == "4"
    for page in (first, last):
        mapping, = page.output.mappings
        assert mapping.reference is page.source.reference is digit.reference is reference
        assert mapping.complete and mapping.kind == "assistant" and mapping.omission is None
        print(page.output.text)

    repeated = format_events([reply, reply], trace_ranges=True)
    for index, mapping in enumerate(repeated.mappings):
        assert repeated.source_range(mapping.end - 1, mapping.end) == SourceRange(
            index, reference, "text", 5, 6,
        )
    assert len(repeated.mappings) == 2
    assert format_event_page(reply, limits=limits) == first
    blocked = format_event_page(reply, start=1, limits=FormatLimits(max_chars=16))
    assert blocked.output.text == "Assistant:\n" and blocked.source.start == blocked.source.end == 1
    assert blocked.status == "blocked" and blocked.next_start is None
    assert blocked.output.mappings[0].changes == ("truncated",)
    tab = format_event_page(reply, start=1, limits=FormatLimits(max_chars=17))
    assert tab.output.text == "Assistant:\n\\u0009" and tab.next_start == 2
    assert tab.output.source_range(11, 17) == SourceRange(0, reference, "text", 1, 2)

    markup = FormatEvent(reference, "assistant", "x&\nz", True)
    page = format_event_page(markup, start=1, view="asciidoc", limits=FormatLimits(max_chars=21))
    assert page.output.text == "== Assistant\n\n&#38;" and page.next_start == 2
    assert page.output.source_range(14, 19) == SourceRange(0, reference, "text", 1, 2)
    line = format_event_page(markup, start=page.next_start, view="asciidoc", limits=FormatLimits(max_chars=17))
    assert line.output.text == "== Assistant\n\n +\n" and line.next_start == 3
    assert line.output.source_range(14, 17) == SourceRange(0, reference, "text", 2, 3)
    for selection in (page, line):
        try:
            selection.output.source_range(14, 16)
        except ValueError:
            continue
        raise AssertionError("partial AsciiDoc unit was selectable")


def _inspect_saved_events(state):
    from plaino.event_output import adapt_response_events
    from plaino.formatting import FormatLimits, SourceRange, SourceRef, format_event_page
    from plaino.store import TurnStore

    with TurnStore(state, read_only=True) as store:
        records = store.recovery_page("release", limit=2, max_effects=5, max_bytes=100_000)
    assert records["exhausted"]
    published, interrupted = records["rows"]
    assert published["status"] == "published" and interrupted["status"] == "needs_reconciliation"

    def assistants(turn):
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
        return [item.event for item in adapted if item.event.kind == "assistant"]

    reply, = [event for event in assistants(published) if event.complete]
    assert reply.text == "A\t3.14"
    assert reply.reference == SourceRef(
        published["effects"][0]["effect_id"], "events/2/response/output/0/content/0", published["turn_id"], 2,
    )
    _check_rendering(reply)
    delta, = assistants(interrupted)
    assert delta.text == "draft 3.13 only" and not delta.complete
    assert delta.reference == SourceRef(
        interrupted["effects"][0]["effect_id"], "events/1", interrupted["turn_id"], 1,
    )
    hidden = format_event_page(delta)
    assert hidden.output.text == "" and hidden.output.mappings[0].omission == "incomplete"
    header = "Raw JSON (unvalidated) / Assistant [incomplete]:\n"
    limits = FormatLimits(max_chars=len(header) + 12)
    bodies = []
    start = 0
    while True:
        page = format_event_page(delta, start=start, view="raw", limits=limits)
        assert page.output.text.startswith(header) and len(page.output.text) <= limits.max_chars
        mapping, = page.output.mappings
        assert mapping.reference is delta.reference and not mapping.complete
        assert mapping.changes[:2] == ("incomplete", "json_unvalidated")
        body = page.output.text[len(header):]
        assert body and page.source == SourceRange(0, delta.reference, "raw", start, start + len(body))
        assert page.output.source_range(len(header), len(page.output.text)) == page.source
        bodies.append(body)
        if page.next_start is None:
            assert page.status == "end"
            break
        assert start < page.next_start == page.source.end <= len(delta.raw)
        start = page.next_start
    diagnostic = "".join(bodies)
    assert len(bodies) > 1 and diagnostic == delta.raw and "draft 3.13 only" in diagnostic
    print(header + diagnostic)


def test_installed_page_saved_answer_and_partial_diagnostic(tmp_path, installed_cli, provider):
    _, target = installed_cli
    root = Path(__file__).resolve().parents[1]
    assert not target.resolve().is_relative_to(root) and not tmp_path.resolve().is_relative_to(root)
    state = tmp_path / "saved-event-pages.sqlite"
    base, requests, replies = provider
    complete = stream_events("A\t3.14")
    partial = stream_events("draft 3.13 only")[:-1]
    partial[0]["response"]["id"] = "resp_partial"
    for events in (complete, partial):
        for sequence, event in enumerate(events):
            event["sequence_number"] = sequence
        replies.append(sse_reply(sse_wire(events)))

    def run(program, *args):
        bootstrap = (
            f"import sys, runpy, pathlib; sys.path.insert(0, {str(target)!r})\n"
            "import plaino.formatting\n"
            "assert pathlib.Path(plaino.formatting.__file__).resolve().is_relative_to(pathlib.Path(sys.path[0]).resolve())\n"
        )
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-W", "error", "-c", bootstrap + program, *args],
            cwd=tmp_path, env={**os.environ, "CHAT_KEY": KEY}, input="", capture_output=True,
            encoding="utf-8", timeout=20,
        )
        assert KEY not in result.stdout + result.stderr
        return result

    def cli(*args):
        return run(
            "runpy.run_module('plaino.cli', run_name='__main__')", "--state", state,
            "--durable-stream", "--session-id", "release", "--model", "fixture-model",
            "--api-key-env", "CHAT_KEY", "--base-url", base.removesuffix("/v1") + "/pages/v1", *args,
        )

    first = cli("Release?")
    assert (first.returncode, first.stdout, first.stderr) == (0, "A\t3.14\n", "")
    second = cli("Draft?")
    assert (second.returncode, second.stdout) == (1, "draft 3.13 only"), second.stderr
    assert "displayed text is partial" in second.stderr
    before = saved_state_snapshot(state)
    with closing(sqlite3.connect(state.as_uri() + "?mode=ro", uri=True)) as database:
        assert database.execute(
            "SELECT count(*) FROM effects AS e JOIN turns AS t ON t.turn_id=e.turn_id "
            "WHERE t.session_id='release' AND t.response_json IS NULL AND e.result_json IS NULL"
        ).fetchone() == (2,)
        publication, = database.execute("SELECT content FROM messages WHERE session_id='release'")
        assert json.loads(publication[0])["messages"] == [
            {"role": "user", "content": "Release?"}, {"role": "assistant", "content": "A\t3.14"},
        ]
        rows = database.execute("SELECT tool_call_json, result_json FROM effects ORDER BY rowid").fetchall()
        assert json.loads(rows[0][1])["raw_evidence"] == complete
        assert json.loads(rows[-1][0])["arguments"]["observation"]["raw_evidence"] == partial

    host = run(inspect.getsource(_check_rendering) + inspect.getsource(_inspect_saved_events)
               + "\n_inspect_saved_events(sys.argv[1])", state)
    assert (host.returncode, host.stderr) == (0, ""), host.stderr
    print(host.stdout, end="")
    assert saved_state_snapshot(state) == before
    status = cli("--state-status")
    assert (status.returncode, status.stderr) == (0, "")
    report = json.loads(status.stdout)
    assert report["session_id"] == "release"
    assert [turn["status"] for turn in report["turns"]] == ["published", "needs_reconciliation"]
    print(report["turns"][1]["status"])
    blocked = cli("Do not replay")
    assert (blocked.returncode, blocked.stdout) == (1, "")
    assert "retained outcomes require inspection" in blocked.stderr
    assert [request["path"] for request in requests] == ["/pages/v1/responses"] * 2
    assert all(request["body"]["stream"] is True for request in requests)
    assert saved_state_snapshot(state) == before
    evidence = root / ".state" / state.name
    evidence.parent.mkdir(exist_ok=True)
    shutil.copyfile(state, evidence)
    assert saved_state_snapshot(evidence) == before
