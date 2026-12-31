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

    reader = replacements()
    with pytest.raises(ValueError, match="max_records"):
        index.rebuild(reader, limits=replace(LIMITS, max_records=1))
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


class Label(str):
    def __eq__(self, other):
        return self.casefold() == other.casefold()

    def __hash__(self):
        return hash(self.casefold())

    def __str__(self):
        return self.swapcase()


@pytest.mark.parametrize("policy, first", [
    ("current", replace(NOTES, key="NOTES", revision="r2")),
    ("pinned", replace(NOTES, revision="R1")),
])
def test_indexed_host_labels_preserve_literal_candidate_prefix(policy, first):
    records = [Record(NOTES, "Word later"), Record(first, "Word first")]
    query = RetrievalQuery("word", ("old",), policy, replace(LIMITS, max_candidates=1), (NOTES, first))
    plain, host = CaselessOccurrenceIndex(), CaselessOccurrenceIndex()
    plain.rebuild(records, limits=LIMITS)
    host.rebuild((Record(replace(record.source, key=Label(record.source.key),
                                 revision=Label(record.source.revision)), record.text)
                  for record in records), limits=LIMITS)
    assert host.search(query) == plain.search(query) == [
        Candidate(first, 0, 4, hashlib.sha256(b"Word first").hexdigest(), 1)
    ]
    both = replace(query, limits=replace(LIMITS, max_candidates=2))
    assert host.search(both) == plain.search(both)
    assert [hit.source for hit in host.search(both)] == [first, NOTES]


@pytest.mark.parametrize("field", ["scope", "key", "revision", "role"])
def test_host_label_comparisons_cannot_admit_a_different_source(field):
    literal = getattr(NOTES, field)
    pin = replace(NOTES, **{field: Label(literal)})
    alias = replace(NOTES, **{field: literal.upper()})
    query = RetrievalQuery("word", (pin.scope,), "pinned", LIMITS, (pin,), (pin.role,))
    index = CaselessOccurrenceIndex()
    index.rebuild([Record(alias, "Word")], limits=LIMITS)
    assert index.search(query) == []
    if field in ("scope", "role"):
        assert index.search(replace(query, revision_policy="all", pins=())) == []
    if field == "scope":
        assert index.search(replace(query, pins=(alias,))) == []
    indexed_alias = replace(NOTES, **{field: Label(literal.upper())})
    index.rebuild([Record(indexed_alias, "Word")], limits=LIMITS)
    assert index.search(replace(query, allowed_scopes=("old",), pins=(NOTES,), allowed_roles=("user",))) == []
    index.rebuild([Record(NOTES, "Word")], limits=LIMITS)
    assert index.search(query) == [Candidate(NOTES, 0, 4, hashlib.sha256(b"Word").hexdigest(), 1)]


@pytest.fixture
def installed(tmp_path, installed_cli):
    _, target = installed_cli
    checkout = Path(__file__).resolve().parents[1]
    assert not tmp_path.resolve().is_relative_to(checkout)
    assert not target.resolve().is_relative_to(checkout)

    def run(*arguments):
        result = subprocess.run(
            [sys.executable, "-B", "-P", "-S", "-W", "error", *arguments], cwd=tmp_path,
            env={**os.environ, "PYTHONPATH": str(target), "CHAT_KEY": KEY},
            capture_output=True, encoding="utf-8", timeout=30,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert result.stderr == ""
        return result.stdout

    return run


def adopt_rule(installed, revision, rule):
    installed("-c", '''
import sys
from plaino.authority import propose
from plaino.context import Record, Source, select
from plaino.governing_state import GoverningStore

revision, rule = sys.argv[1:]
governing = GoverningStore("rules.sqlite")
source = Record(Source("project", "runtime", revision, "user"), rule)
approval = Record(Source("project", "decision", revision, "user"), "Adopt.")
proposal = propose(governing.load("project"), "runtime", select(source, start=0, end=len(rule)))
governing.record_proposal(revision, proposal, original_record=source)
governing.adopt("project", revision, expected_revision=int(revision) - 1,
                decision=select(approval, start=0, end=len(approval.text)), current_record=source)
''', revision, rule)


_LOOKUP_CI = '''
from dataclasses import asdict, replace
import hashlib
import json

from plaino.caseless_history import CaselessOccurrenceIndex
from plaino.context import Passage, Source
from plaino.evidence_store import EvidenceStore
from plaino.governing_state import GoverningStore
from plaino.memory_context import MemoryContext
from plaino.retrieval import Candidate, RetrievalLimits, RetrievalQuery

class Label(str):
    def __eq__(self, other):
        return self.casefold() == other.casefold()

    def __hash__(self):
        return hash(self.casefold())

archive = EvidenceStore("history.sqlite", allowed_scopes=("old",))
memory = MemoryContext(GoverningStore("rules.sqlite"), archive)
limits = RetrievalLimits(2, 512, 1, 1, 11)
ci = Source("old", "notes", "r1", "user")
docs = replace(ci, revision="R1")
control = RetrievalQuery("python 3.13", ("old",), "pinned", limits, (ci,), ("user",))
records = memory.records(control)
assert {record.source: record.text for record in records} == {
    docs: "PYTHON 3.13 for docs.", ci: "Python 3.13 for CI.",
}
shared = CaselessOccurrenceIndex()
shared.rebuild(records, limits=limits)
assert shared.search(replace(control, pins=(docs,))) == [
    Candidate(docs, 0, 11, hashlib.sha256(b"PYTHON 3.13 for docs.").hexdigest(), 1),
]
incomplete = CaselessOccurrenceIndex()
incomplete.rebuild([archive.get(docs)], limits=limits)
digest = hashlib.sha256(b"Python 3.13 for CI.").hexdigest()
for policy in ("pinned", "current"):
    plain = replace(control, revision_policy=policy)
    host = replace(plain, pins=(replace(ci, revision=Label("r1")),))
    assert incomplete.search(host) == []
    assert shared.search(host) == shared.search(plain) == [Candidate(ci, 0, 11, digest, 1)]
    for acquire in (memory.acquire, memory.acquire_pinned):
        miss = acquire(host, incomplete).result
        assert not miss.hits and miss.metrics.candidates_examined == miss.metrics.stale_candidates == 0
        result = acquire(host, shared).result
        assert result == acquire(plain, shared).result
        hit, = result.hits
        assert hit.passage == Passage(ci, 0, 11, "Python 3.13") and hit.sha256 == digest
        assert result.metrics.candidates_examined == 1 and result.metrics.stale_candidates == 0
        assert result.metrics.context_bytes == 11
        short = replace(host, limits=replace(limits, max_context_bytes=10))
        omitted = acquire(short, shared).result
        assert not omitted.hits and omitted.metrics.context_bytes == 0
        assert omitted.metrics.candidates_examined == omitted.metrics.context_omissions == 1
quote = hit.passage
print(json.dumps({**asdict(quote.source), "start": quote.start, "end": quote.end}))
'''


def test_installed_reopened_chat_keeps_caseless_revision_pin(tmp_path, installed, provider):
    installed("-c", '''
from plaino.context import Record, Source
from plaino.evidence_store import EvidenceStore

archive = EvidenceStore("history.sqlite", allowed_scopes=("old",))
archive.archive((
    Record(Source("old", "notes", "R1", "user"), "PYTHON 3.13 for docs."),
    Record(Source("old", "notes", "r1", "user"), "Python 3.13 for CI."),
))
''')

    def snapshot(name):
        with closing(sqlite3.connect((tmp_path / name).as_uri() + "?mode=ro", uri=True)) as database:
            return tuple(database.iterdump())

    base_url, posts, replies = provider
    chat = ["-m", "plaino.cli", "--state", "chat.sqlite", "--session-id", "release", "--durable-stream",
            "--governing-state", "rules.sqlite", "--project-scope", "project", "--model", "fixture",
            "--base-url", base_url.removesuffix("/v1") + "/history/v1", "--api-key-env", "CHAT_KEY"]
    old, current = "Use Python 3.13.", "Use Python 3.14."
    archive = snapshot("history.sqlite")
    adopt_rule(installed, "1", old)
    replies.append(sse_reply(sse_wire(stream_events("Ready."))))
    first = installed(*chat, "Start release.")
    adopt_rule(installed, "2", current)
    rules, journal = snapshot("rules.sqlite"), snapshot("chat.sqlite")
    selection = installed("-c", _LOOKUP_CI).strip()
    assert len(posts) == 1 and snapshot("chat.sqlite") == journal
    assert snapshot("history.sqlite") == archive and snapshot("rules.sqlite") == rules

    def quote_reply(handler):
        evidence = json.loads(posts[-1]["body"]["input"][0]["content"][0]["text"])
        answer = f"Source: {evidence['source']['revision']} / {evidence['text']}"
        sse_reply(sse_wire(stream_events(answer)))(handler)

    def rule_reply(handler):
        sse_reply(sse_wire(stream_events(posts[-1]["body"]["instructions"])))(handler)

    replies.extend((quote_reply, rule_reply))
    second = installed(*chat, "--evidence-archive", "history.sqlite", "--evidence-scope", "old",
                       "--max-evidence-bytes", "11", "--archive-evidence", selection, "Earlier CI version?")
    third = installed(*chat, "Current target?")
    print(first + second + third, end="")
    answer = "Source: r1 / Python 3.13"
    assert (first, second, third) == ("Ready.\n", answer + "\n", current + "\n")
    assert [post["path"] for post in posts] == ["/history/v1/responses"] * 3

    def message(role, text):
        return {"role": role, "content": [{"type": "input_text", "text": text}]}

    source = {"scope": "old", "key": "notes", "revision": "r1", "role": "user"}
    envelope = json.dumps({"kind": "evidence", "source": source, "start": 0, "end": 11,
                           "text": "Python 3.13"}, separators=(",", ":"))
    start = message("user", "Start release.")
    history = [start, message("assistant", "Ready.")]
    question = message("user", "Earlier CI version?")
    inputs = [[start], [message("user", envelope), *history, question],
              [*history, question, message("assistant", answer), message("user", "Current target?")]]
    assert [post["body"] for post in posts] == [
        {"model": "fixture", "stream": True, "instructions": rule, "input": messages}
        for rule, messages in zip((old, current, current), inputs, strict=True)
    ]

    with closing(sqlite3.connect(tmp_path / "chat.sqlite")) as database:
        turns = database.execute(
            "SELECT turn_id, request_json, response_json FROM turns WHERE session_id='release' ORDER BY rowid"
        ).fetchall()
        publications = database.execute(
            "SELECT turn_id FROM events WHERE session_id='release' AND kind='published' ORDER BY rowid"
        ).fetchall()
    assert publications == [(turn[0],) for turn in turns]
    origins = [[], ["selected", "recent", "recent"], ["recent"] * 4]
    for turn, post, reply, revision, middle in zip(turns, posts, ("Ready.", answer, current),
                                                   (1, 2, 2), origins, strict=True):
        request = json.loads(turn[1])
        assert request["request"] == post["body"]
        assert json.loads(turn[2])["messages"][-1] == {"role": "assistant", "content": reply}
        context = request["context"]
        assert context["binding"] == {"project_scope": "project", "session_scope": "release",
                                      "authority_revision": revision}
        assert context["origins"] == ["governing", *middle, "current_input"]
    assert json.loads(turns[1][1])["context"]["provenance"][1] == {
        "item_index": 1, "kind": "evidence", "source": source, "start": 0, "end": 11,
        "request_path": ["input", 0, "content", 0, "text"], "request_start": 0, "request_end": len(envelope),
    }
    assert snapshot("history.sqlite") == archive and snapshot("rules.sqlite") == rules
