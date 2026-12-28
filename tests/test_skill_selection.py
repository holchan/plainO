"""Whole original selection and an installed host's explicit governed handoff."""

from contextlib import closing
from dataclasses import replace
import inspect
import json
import sqlite3
import subprocess
import sys

import pytest

from plaino.cancellation import CancellationRequested, CancellationToken
from plaino.context import Record, Source
from plaino.context_selection import MissingSourceError, StaleSourceError
from plaino.governing_state import GoverningStore
from plaino.skills import (
    InapplicableSkillError, MemorySkillProvider, Skill, SkillDescriptor, select_skill_records,
)
from test_cli import adopt_cli_rule, installed_cli, provider, sse_reply, sse_wire, stream_events
from test_cli_reentry import terminal


PROCEDURE = Record(Source("é", "check", "1", "document"), "Check 🧰")
NOTE = Record(Source("notes", "例", "2", "user"), "旧版")
OTHER = Record(Source("notes", "more", "3", "assistant"), "é")
DESCRIPTOR = SkillDescriptor("book", PROCEDURE.source, ("build", "démo"))
GUIDE = Skill(DESCRIPTOR, PROCEDURE, (OTHER, NOTE))
LIMITS = dict(applicability="build", supporting=(NOTE.source,), max_scanned=2,
              max_metadata_bytes=128, max_records=3, max_bytes=128)


def test_exact_utf8_scan_and_result_allowances_are_independent():
    provider = MemorySkillProvider("book", (GUIDE,))
    scan = len("notesmore3assistantnotes例2user".encode())
    main = len("bookécheck1documentbuilddémoCheck 🧰".encode())
    result = main + len("notes例2user旧版".encode())
    exact = dict(LIMITS, max_metadata_bytes=scan, max_bytes=result, max_records=2)
    procedure, note = select_skill_records(provider, DESCRIPTOR, **exact)
    assert procedure is PROCEDURE and note is NOTE
    for short in (dict(max_scanned=1), dict(max_metadata_bytes=scan - 1), dict(max_bytes=result - 1)):
        with pytest.raises(ValueError):
            select_skill_records(provider, DESCRIPTOR, **(exact | short))
    only = dict(exact, supporting=(), max_records=1, max_bytes=main)
    assert select_skill_records(provider, DESCRIPTOR, **only) == (PROCEDURE,)
    empty = MemorySkillProvider("book", (Skill(DESCRIPTOR, PROCEDURE),))
    assert select_skill_records(empty, DESCRIPTOR, **dict(only, max_scanned=0, max_metadata_bytes=0)) == (PROCEDURE,)
    both = dict(LIMITS, supporting=(NOTE.source, OTHER.source))
    assert select_skill_records(provider, DESCRIPTOR, cancellation=CancellationToken(), **both) == (
        PROCEDURE, NOTE, OTHER,
    )


class Reader:
    identity = "book"

    def __init__(self, skill=GUIDE, *, cancel=None):
        self.skill = skill
        self.reads = []
        self.cancel = cancel

    def read(self, source):
        self.reads.append(source)
        if self.cancel:
            self.cancel.request("stop after read")
        return self.skill


def test_invalid_or_impossible_requests_never_read():
    reader = Reader()
    for override in (
        dict(max_scanned=True), dict(max_metadata_bytes=-1), dict(max_bytes=1), dict(max_records=1),
        dict(max_scanned=0), dict(max_metadata_bytes=1), dict(supporting=(PROCEDURE.source,)),
        dict(supporting=(NOTE.source, replace(NOTE.source, role="document"))),
        dict(supporting=(replace(NOTE.source, revision="\ud800"),)),
    ):
        with pytest.raises(ValueError):
            select_skill_records(reader, DESCRIPTOR, **(LIMITS | override))
    for override in (dict(supporting=[NOTE.source]), dict(supporting=(NOTE,)), dict(cancellation=True)):
        with pytest.raises(TypeError):
            select_skill_records(reader, DESCRIPTOR, **(LIMITS | override))
    with pytest.raises(InapplicableSkillError):
        select_skill_records(reader, DESCRIPTOR, **dict(LIMITS, applicability="other"))
    with pytest.raises(ValueError, match="provider identity"):
        select_skill_records(reader, replace(DESCRIPTOR, provider="other"), **LIMITS)
    token = CancellationToken()
    token.request("before read")
    with pytest.raises(CancellationRequested, match="before read"):
        select_skill_records(reader, DESCRIPTOR, cancellation=token, **LIMITS)
    assert reader.reads == []


def test_one_read_never_substitutes_or_returns_a_partial_result():
    for pin, error in (
        (replace(NOTE.source, scope="other"), MissingSourceError),
        (replace(NOTE.source, revision="1"), StaleSourceError),
        (replace(NOTE.source, role="assistant"), StaleSourceError),
    ):
        reader = Reader()
        with pytest.raises(error):
            select_skill_records(reader, DESCRIPTOR, **dict(LIMITS, supporting=(pin,)))
        assert reader.reads == [PROCEDURE.source]
    changed = Reader(replace(GUIDE, descriptor=replace(DESCRIPTOR, applicability=("build",))))
    with pytest.raises(StaleSourceError):
        select_skill_records(changed, DESCRIPTOR, **LIMITS)
    assert changed.reads == [PROCEDURE.source]
    token = CancellationToken()
    reader = Reader(cancel=token)
    with pytest.raises(CancellationRequested, match="stop after read"):
        select_skill_records(reader, DESCRIPTOR, cancellation=token, **LIMITS)
    assert reader.reads == [PROCEDURE.source]


def test_complete_scan_rejects_ambiguous_or_invalid_excluded_tail():
    for source in (PROCEDURE.source, NOTE.source, OTHER.source):
        conflict = Record(replace(source, role="developer"), "not selected")
        reader = Reader(replace(GUIDE, supporting=(NOTE, OTHER, conflict)))
        with pytest.raises(ValueError, match="ambiguous"):
            select_skill_records(reader, DESCRIPTOR, **dict(LIMITS, max_scanned=3))
    invalid = Record(replace(OTHER.source, key="\udfff"), "not selected")
    with pytest.raises(ValueError, match="Unicode"):
        select_skill_records(Reader(replace(GUIDE, supporting=(NOTE, invalid))), DESCRIPTOR, **LIMITS)


def installed_host(directory, base, stale):
    from dataclasses import replace
    from pathlib import Path

    from plaino.context import Record, Source, select
    from plaino.context_budget import OptionalEvidence
    from plaino.context_selection import StaleSourceError
    from plaino.conversation_context import ConversationBinding, prepare_conversation_context
    from plaino.governing_state import GoverningStore
    from plaino.responses import ResponsesClient
    from plaino.skills import (
        MemorySkillProvider, Skill, SkillDescriptor, TranscriptSkillProvider,
        acquire_skill, select_skill_records, skill_evidence,
    )
    from plaino.store import TurnStore
    from plaino.streaming_store import DurableStreamingTurnRunner
    from plaino.transcript import Limits, export_jsonl

    root = Path(directory)
    procedure = Record(Source("manual", "procedure", "1", "document"), "Check the version.")
    exception = Record(Source("manual", "exception", "2", "user"), "Legacy only")
    descriptor = SkillDescriptor("book", procedure.source, ("check",))
    options = dict(applicability="check", supporting=(exception.source,), max_scanned=2,
                   max_metadata_bytes=64, max_records=2, max_bytes=128)
    path = root / "book.jsonl"
    limits = Limits(max_records=1, max_bytes=8192, max_record_bytes=8192)

    def check_provider(provider):
        records = select_skill_records(provider, descriptor, **options)
        assert records == (procedure, exception)
        try:
            acquire_skill(provider, descriptor, applicability="check", max_bytes=128)
        except ValueError as error:
            assert "max_selected_bytes" in str(error)
        else:
            raise AssertionError("full bundle exceeded the result allowance")
        return records

    if stale:
        appendix = Record(Source("manual", "appendix", "1", "document"), "UNSELECTED_APPENDIX".ljust(4096, "x"))
        skill = Skill(descriptor, procedure, (appendix, exception))
        check_provider(MemorySkillProvider("book", (skill,)))
        export_jsonl((skill_evidence(skill, identity="guide"),), path, limits=limits, include_hashes=True)
    original_bytes = path.read_bytes()
    archive = TranscriptSkillProvider("book", path, limits=limits)
    authority = GoverningStore(root / "rules.sqlite").load("catalogue")
    assert authority.revision == 2
    with TurnStore(root / "guide.sqlite") as store:
        before = store.recover("guide"), store.messages("guide")
        assert len(before[1]) == 1
        if stale:
            outdated = replace(exception.source, revision="1")
            try:
                select_skill_records(archive, descriptor, **dict(options, supporting=(outdated,)))
            except StaleSourceError:
                assert (store.recover("guide"), store.messages("guide")) == before
                assert path.read_bytes() == original_bytes
                return
            raise AssertionError("stale pin accepted")

        records = check_provider(archive)
        evidence = tuple(OptionalEvidence(select(record, start=0, end=len(record.text))) for record in records)
        question = Record(Source("guide", "question", "1", "user"), "Which builds qualify?")
        prepared = prepare_conversation_context(
            ConversationBinding("catalogue", "guide", 2), authority=authority, model="fixture-model",
            current_input=select(question, start=0, end=len(question.text)), selected=evidence, recent=(),
            max_items=4, max_bytes=256, max_request_bytes=4096,
        )
        assert not prepared.plan.omitted
        assert prepared.origins == ("governing", "selected", "selected", "current_input")
        assert [item.passage for item in prepared.plan.items[1:3]] == [entry.passage for entry in evidence]
        assert (store.recover("guide"), store.messages("guide")) == before
        client = ResponsesClient(base, api_key="fixture-key", timeout=5)
        runner = DurableStreamingTurnRunner(client, store)
        runner.run("guide", question.text, model="fixture-model", prepared_context=prepared, authority=authority)


def test_selected_support_under_fixed_budget_in_reopened_chat(terminal, installed_cli, provider, tmp_path):
    destination, target = installed_cli
    state, rules = tmp_path / "guide.sqlite", tmp_path / "rules.sqlite"
    base, posts, replies = provider
    base = base.removesuffix("/v1") + "/guide/v1"
    replies.extend(sse_reply(sse_wire(stream_events(text))) for text in (
        "Initial answer.", "Host answer.", "The exception is for legacy builds only.",
    ))

    def host(stale):
        script = ("import sys\nsys.path.insert(0, sys.argv[1])\n" + inspect.getsource(installed_host)
                  + f"\ninstalled_host(sys.argv[2], sys.argv[3], {stale})")
        result = subprocess.run([sys.executable, "-I", "-S", "-B", "-W", "error", "-c", script,
                                 target, tmp_path, base], cwd=destination, capture_output=True, text=True, timeout=15)
        assert (result.returncode, result.stderr) == (0, ""), result.stderr

    def requests():
        with closing(sqlite3.connect(state)) as database:
            return [row[0] for row in database.execute(
                "SELECT request_json FROM turns WHERE session_id='guide' ORDER BY rowid"
            )]

    def history():
        store = GoverningStore(rules)
        return store.load("catalogue"), store.load_revision("catalogue", 1), store.proposals("catalogue")

    adopt_cli_rule(rules, "Use Python 3.13.")
    first = terminal(state, "--session-id", "guide", prompt="Start?", rules=rules)
    assert (first.returncode, first.stdout, first.stderr) == (0, "Initial answer.\n", "")
    assert posts[0]["body"]["instructions"] == "Use Python 3.13."
    adopt_cli_rule(rules, "Use Python 3.14.")
    original, governing = requests(), history()
    host(stale=True)
    assert len(posts) == len(original) == 1 and requests() == original
    archive = tmp_path / "book.jsonl"
    raw = archive.read_bytes()
    host(stale=False)
    assert len(posts) == len(requests()) == 2
    final = terminal(state, "--session-id", "guide", prompt="Remind me?", rules=rules)
    assert (final.returncode, final.stdout, final.stderr) == (0, "The exception is for legacy builds only.\n", "")
    assert [post["path"] for post in posts] == ["/guide/v1/responses"] * 3
    assert archive.read_bytes() == raw and history() == governing

    def message(role, text):
        return {"role": role, "content": [{"type": "input_text", "text": text}]}

    envelopes = [
        {"kind": "evidence", "source": {"scope": "manual", "key": "procedure", "revision": "1", "role": "document"},
         "start": 0, "end": 18, "text": "Check the version."},
        {"kind": "evidence", "source": {"scope": "manual", "key": "exception", "revision": "2", "role": "user"},
         "start": 0, "end": 11, "text": "Legacy only"},
    ]
    quotes = [json.dumps(envelope, separators=(",", ":")) for envelope in envelopes]
    framing = {"model": "fixture-model", "stream": True, "instructions": "Use Python 3.14."}
    question = message("user", "Which builds qualify?")
    assert posts[1]["body"] == {**framing, "input": [message("user", text) for text in quotes] + [question]}
    assert posts[2]["body"] == {**framing, "input": [
        message("user", "Start?"), message("assistant", "Initial answer."), question,
        message("assistant", "Host answer."), message("user", "Remind me?"),
    ]}
    rows = requests()
    assert "UNSELECTED_APPENDIX" not in json.dumps(posts) + "".join(rows)
    assert all("tools" not in post["body"] for post in posts)
    with closing(sqlite3.connect(state)) as database:
        effects = database.execute("SELECT json_extract(tool_call_json, '$.type'), count(*) FROM effects GROUP BY 1")
        assert dict(effects) == {"model_request": 3, "stream_publication": 3}
    initial, submitted, reopened = [json.loads(row)["context"] for row in rows]
    assert [context["binding"]["authority_revision"] for context in (initial, submitted, reopened)] == [1, 2, 2]
    assert submitted["request"] == {key: value for key, value in posts[1]["body"].items() if key != "stream"}
    assert submitted["origins"] == ["governing", "selected", "selected", "current_input"]
    assert submitted["provenance"][1:3] == [
        {"item_index": index + 1, "kind": "evidence", "source": envelope["source"], "start": 0,
         "end": envelope["end"], "request_path": ["input", index, "content", 0, "text"],
         "request_start": 0, "request_end": len(quotes[index])}
        for index, envelope in enumerate(envelopes)
    ]
    assert reopened["origins"] == ["governing", "recent", "recent", "recent", "recent", "current_input"]
