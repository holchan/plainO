"""Original, bounded archive quotes through a replaceable phrase provider."""

from contextlib import closing
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys

import pytest

from plaino.caseless_history import CaselessOccurrenceIndex
from plaino.context import Passage, Record, Source
from plaino.retrieval import Candidate, RetrievalLimits, RetrievalQuery, retrieve
from test_cli import KEY, installed_cli, provider, sse_reply, sse_wire, stream_events


LIMITS = RetrievalLimits(10, 4096, 10, 10, 128)
NOTES = Source("old", "notes", "r1", "user")


def test_expansions_require_both_original_boundaries_and_charge_original_bytes():
    original = Record(NOTES, "Stra\u00dfe")
    limits = replace(LIMITS, max_context_bytes=7)
    index = CaselessOccurrenceIndex()
    index.rebuild([original], limits=limits)
    query = RetrievalQuery("STRASSE", ("old",), "all", limits)
    result = retrieve([original], query, index)
    assert result.passages == (Passage(NOTES, 0, 6, "Stra\u00dfe"),)
    assert result.metrics.context_bytes == 7
    assert result.hits[0].sha256 == hashlib.sha256(b"Stra\xc3\x9fe").hexdigest()
    short = replace(query, limits=replace(limits, max_context_bytes=6))
    omitted = retrieve([original], short, index)
    assert omitted.hits == () and omitted.metrics.context_omissions == 1

    index.rebuild([Record(NOTES, "\u00df")], limits=limits)
    assert not list(index.search(replace(query, text="s")))
    index.rebuild([Record(NOTES, "\ufb03\u00dfSS\u00df")], limits=limits)
    assert [(hit.start, hit.end) for hit in index.search(replace(query, text="ss"))] == [
        (1, 2), (2, 4), (4, 5),
    ]


def test_literal_spacing_combining_marks_and_record_boundaries():
    records = [Record(NOTES, "\u00df \u00c9 E\u0301.*  A\nB"), Record(replace(NOTES, key="other"), "C")]
    index = CaselessOccurrenceIndex()
    index.rebuild(records, limits=LIMITS)
    query = RetrievalQuery("e\u0301.*  a\nb", ("old",), "all", LIMITS)
    result = retrieve(records, query, index)
    assert result.passages == (Passage(NOTES, 4, 13, "E\u0301.*  A\nB"),)
    for phrase in ("\u00e9.*", "e\u0301.* a", "a.b", "bc"):
        assert not list(index.search(replace(query, text=phrase)))
    for blank in ("", " \r\n"):
        with pytest.raises(ValueError, match="nonblank"):
            list(index.search(replace(query, text=blank)))


def test_source_order_overlap_and_exact_filters_before_cutoff():
    earlier = replace(NOTES, revision="r0")
    assistant = replace(NOTES, key="answer", role="assistant")
    foreign = replace(NOTES, scope="OLD")
    later = replace(NOTES, key="summary")
    records = [Record(source, "bAnAnA") for source in (later, NOTES, earlier, assistant, foreign)]
    index = CaselessOccurrenceIndex()
    index.rebuild(records, limits=LIMITS)
    query = RetrievalQuery("ana", ("old",), "all", replace(LIMITS, max_candidates=3), allowed_roles=("user",))
    digest = hashlib.sha256(b"bAnAnA").hexdigest()
    assert list(index.search(query)) == [
        Candidate(earlier, 1, 4, digest, 1), Candidate(earlier, 3, 6, digest, 1),
        Candidate(NOTES, 1, 4, digest, 1),
    ]
    for policy in ("pinned", "current"):
        selected = replace(query, revision_policy=policy, pins=(later, NOTES, assistant),
                           limits=replace(LIMITS, max_candidates=1))
        assert list(index.search(selected)) == [Candidate(NOTES, 1, 4, digest, 1)]
    assert not list(index.search(replace(query, limits=replace(LIMITS, max_candidates=0))))
    assert not list(index.search(replace(query, allowed_roles=("USER",))))


def test_failed_rebuild_releases_reader_preserves_index_and_stale_claim_is_omitted():
    index = CaselessOccurrenceIndex()
    original = Record(NOTES, "Past word")
    index.rebuild([original], limits=LIMITS)
    changed = Record(NOTES, "Same word")
    closed = []

    def replacements():
        try:
            yield changed
            yield Record(replace(NOTES, revision="r2"), "Extra")
            pytest.fail("read past record overflow")
        finally:
            closed.append(True)

    with pytest.raises(ValueError, match="max_records"):
        index.rebuild(replacements(), limits=replace(LIMITS, max_records=1))
    assert closed == [True]
    with pytest.raises(ValueError, match="max_archive_bytes"):
        index.rebuild([changed], limits=replace(LIMITS, max_archive_bytes=10))
    with pytest.raises(ValueError, match="max_query_bytes"):
        RetrievalQuery("WORD", ("old",), "all", replace(LIMITS, max_query_bytes=6))
    query = RetrievalQuery("WORD", ("old",), "all", LIMITS)
    assert retrieve([original], query, index).passages == (Passage(NOTES, 5, 9, "word"),)
    stale = retrieve([changed], query, index)
    assert not stale.hits and stale.metrics.stale_candidates == 1


def test_installed_caseless_history_in_governed_cli(tmp_path, installed_cli, provider):
    _, target = installed_cli
    checkout = Path(__file__).resolve().parents[1]
    assert not tmp_path.resolve().is_relative_to(checkout)
    assert not target.resolve().is_relative_to(checkout)

    def installed(*arguments):
        result = subprocess.run(
            [sys.executable, "-B", "-P", "-S", "-W", "error", *arguments], cwd=tmp_path,
            env={**os.environ, "PYTHONPATH": str(target), "CHAT_KEY": KEY},
            capture_output=True, encoding="utf-8", timeout=30,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert result.stderr == ""
        return result.stdout

    installed("-c", '''
from plaino.authority import propose
from plaino.context import Record, Source, select
from plaino.evidence_store import EvidenceStore
from plaino.governing_state import GoverningStore

archive = EvidenceStore("history.sqlite", allowed_scopes=("old",))
archive.archive((
    Record(Source("old", "answer", "r1", "assistant"), "Python 3.13 or Python 3.130?"),
    Record(Source("old", "notes", "r1", "user"), "Release note: PYTHON 3.13 was tested. More details follow."),
    Record(Source("old", "notes", "r2", "user"), "Later revision: Python 3.13 retired."),
))
governing = GoverningStore("rules.sqlite")
for revision, rule in (("1", "Use Python 3.13."), ("2", "Use Python 3.14.")):
    current = governing.load("project")
    source = Record(Source("project", "runtime", revision, "user"), rule)
    approval = Record(Source("project", "decision", revision, "user"), "Adopt.")
    proposal = propose(current, "runtime", select(source, start=0, end=len(rule)))
    governing.record_proposal(revision, proposal, original_record=source)
    governing.adopt("project", revision, expected_revision=current.revision,
                    decision=select(approval, start=0, end=len(approval.text)), current_record=source)
''')

    def archive_rows():
        with closing(sqlite3.connect(tmp_path / "history.sqlite")) as database:
            return database.execute(
                "SELECT scope, source_key, revision, role, CAST(original_text AS BLOB) "
                "FROM plaino_evidence_records ORDER BY source_key, revision"
            ).fetchall()

    before = archive_rows()
    assert len(before) == 3
    original = b"Release note: PYTHON 3.13 was tested. More details follow."
    assert before[1] == ("old", "notes", "r1", "user", original)
    lookup = installed("-c", '''
from dataclasses import asdict, replace
import json
from plaino.caseless_history import CaselessOccurrenceIndex
from plaino.context import Source
from plaino.evidence_store import EvidenceStore
from plaino.governing_state import GoverningStore
from plaino.memory_context import MemoryContext
from plaino.retrieval import LexicalIndex, LiteralIndex, RetrievalLimits, RetrievalQuery

archive = EvidenceStore("history.sqlite", allowed_scopes=("old",))
memory = MemoryContext(GoverningStore("rules.sqlite"), archive)
records = archive.records("old", max_records=3, max_archive_bytes=512)
limits = RetrievalLimits(3, 512, 1, 1, 11)
pin = Source("old", "notes", "r1", "user")
query = RetrievalQuery("Python 3.13", ("old",), "pinned", limits, (pin,), allowed_roles=("user",))
results = []
for index in (LiteralIndex(unit="occurrence"), LexicalIndex(), CaselessOccurrenceIndex()):
    index.rebuild(records, limits=limits)
    results.append(asdict(memory.acquire_pinned(query, index).result))
short = replace(query, limits=replace(limits, max_context_bytes=10))
results.append(asdict(memory.acquire_pinned(short, index).result))
print(json.dumps(results))
''')
    exact, lexical, folded, short = json.loads(lookup)
    assert exact["hits"] == [] and exact["metrics"]["candidates_examined"] == 0
    for omitted in (lexical, short):
        assert omitted["hits"] == [] and omitted["metrics"]["context_bytes"] == 0
        assert omitted["metrics"]["candidates_examined"] == omitted["metrics"]["context_omissions"] == 1
    hit, = folded["hits"]
    source = {"scope": "old", "key": "notes", "revision": "r1", "role": "user"}
    expected = {"source": source, "start": 14, "end": 25, "text": "PYTHON 3.13"}
    chosen = hit["passage"]
    assert chosen == expected and chosen["text"].encode("utf-8") == before[1][-1][14:25]
    assert hit["sha256"] == hashlib.sha256(original).hexdigest() and hit["score"] == 1
    assert folded["metrics"]["context_bytes"] == 11 and folded["metrics"]["candidates_examined"] == 1

    selection = {**chosen["source"], "start": chosen["start"], "end": chosen["end"]}
    base_url, posts, replies = provider
    answer = "Historical version noted."
    current = "Current Python 3.14."
    replies.extend(sse_reply(sse_wire(stream_events(text))) for text in (answer, current))
    chat = ["-m", "plaino.cli", "--state", "folded.sqlite", "--session-id", "release", "--durable-stream",
            "--governing-state", "rules.sqlite", "--project-scope", "project", "--model", "fixture",
            "--base-url", base_url.removesuffix("/v1") + "/history/v1", "--api-key-env", "CHAT_KEY"]
    first = installed(*chat, "--evidence-archive", "history.sqlite", "--evidence-scope", "old",
                      "--max-evidence-bytes", "11", "--archive-evidence", json.dumps(selection), "What was tested?")
    second = installed(*chat, "Current target?")
    print(first + second, end="")
    assert (first, second) == (answer + "\n", current + "\n")
    assert [post["path"] for post in posts] == ["/history/v1/responses"] * 2

    def message(role, text):
        return {"role": role, "content": [{"type": "input_text", "text": text}]}

    question = message("user", "What was tested?")
    envelope = json.dumps({"kind": "evidence", **expected}, separators=(",", ":"))
    common = {"stream": True, "model": "fixture", "instructions": "Use Python 3.14."}
    assert posts[0]["body"] == {**common, "input": [message("user", envelope), question]}
    assert posts[1]["body"] == {
        **common, "input": [question, message("assistant", answer), message("user", "Current target?")],
    }
    with closing(sqlite3.connect(tmp_path / "folded.sqlite")) as database:
        turns = database.execute(
            "SELECT request_json, response_json FROM turns WHERE session_id='release' ORDER BY rowid"
        ).fetchall()
        assert database.execute(
            "SELECT count(*), count(DISTINCT turn_id) FROM events WHERE session_id='release' AND kind='published'"
        ).fetchone() == (2, 2)
    for (request, response), post, reply in zip(turns, posts, (answer, current), strict=True):
        assert json.loads(request)["request"] == post["body"]
        assert json.loads(response)["messages"][-1] == {"role": "assistant", "content": reply}
    initial, reopened = (json.loads(request)["context"] for request, _ in turns)
    assert initial["binding"] == reopened["binding"] == {
        "project_scope": "project", "session_scope": "release", "authority_revision": 2,
    }
    assert initial["origins"] == ["governing", "selected", "current_input"]
    assert initial["provenance"][1] == {
        "item_index": 1, "kind": "evidence", "source": source, "start": 14, "end": 25,
        "request_path": ["input", 0, "content", 0, "text"], "request_start": 0, "request_end": len(envelope),
    }
    assert reopened["origins"] == ["governing", "recent", "recent", "current_input"]
    assert archive_rows() == before
