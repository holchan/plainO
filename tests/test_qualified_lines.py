"""Same-line historical qualifier retrieval and governed evidence handoff."""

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

from plaino.cancellation import CancellationRequested, CancellationToken
from plaino.context import Passage, Record, Source
from plaino.evidence_store import EvidenceStore
from plaino.governing_state import GoverningStore
from plaino.retrieval import RetrievalLimits, RetrievalQuery, retrieve
from plaino.qualified_lines import QualifiedLineIndex
from test_cli import KEY, adopt_cli_rule, installed_cli, provider, sse_reply, sse_wire, stream_events


ARCHIVE_LIMITS = RetrievalLimits(10, 2_000, 10, 10, 100)


class HostLabel(str):
    def __eq__(self, other):
        return isinstance(other, str) and self.casefold() == other.casefold()

    def __hash__(self):
        return hash(self.casefold())

    def __str__(self):
        return "display-only"


@pytest.mark.parametrize("field", ["scope", "key", "revision", "role"])
@pytest.mark.parametrize("host_side", ["query", "original"])
def test_source_labels_are_literal_before_candidate_cap(field, host_side):
    target = Source("old-chat", "plan", "r1", "user")
    denied = replace(target, **{field: getattr(target, field).upper()})
    if field == "role":
        denied = replace(denied, key="a")
    selected = replace(target, **{field: HostLabel(getattr(target, field))})
    denied_pin = replace(denied, role=selected.role) if field == "role" else selected
    sources = (target, denied)
    if host_side == "original":
        sources = tuple(replace(source, **{field: HostLabel(getattr(source, field))}) for source in sources)
        selected, denied_pin = target, replace(denied_pin, **{field: getattr(target, field)})
    originals = tuple(Record(source, "CI: Python 3.13\r\n") for source in sources)
    limits = replace(ARCHIVE_LIMITS, max_candidates=1)
    for ignore_case in (False, True):
        index = QualifiedLineIndex(("CI",), ignore_case=ignore_case)
        index.rebuild(originals, limits=limits)
        policies = ("pinned", "current", "all") if field in ("scope", "role") else ("pinned", "current")
        for policy in policies:
            pins = (selected, denied_pin) if field == "role" else (selected,)
            if policy == "all":
                pins = ()
            request = RetrievalQuery("Python 3.13", (selected.scope,), policy, limits, pins, (selected.role,))
            match, = index.search(request)
            assert match.source == target
            assert all(type(getattr(match.source, name)) is str for name in ("scope", "key", "revision", "role"))
            assert (match.start, match.end) == (0, 17)


def record(key, text, *, revision="r1", role="user"):
    return Record(Source("old-chat", key, revision, role), text)


def query(*, text="Python 3.13", pins=(), roles=None, candidates=10, context=100):
    return RetrievalQuery(
        text, ("old-chat",), "pinned", RetrievalLimits(
            10, 2_000, candidates, 10, context,
        ), pins, roles,
    )


def test_qualified_index_finds_same_line_after_unrelated_candidate():
    original = record(
        "plan", "CI uses Python 3-13.\nPython 3.13 for docs.\n"
        "CI: pin Python 3.13 until Friday.\n" + "x" * 500,
    )
    index = QualifiedLineIndex(("CI",), max_qualifiers=2, max_qualifier_bytes=8)
    index.rebuild((original,), limits=ARCHIVE_LIMITS)
    found = retrieve(
        (original,), query(pins=(original.source,), candidates=1, context=40), index,
    )
    assert len(found.hits) == 1
    assert found.hits[0].passage.start == 43
    assert found.hits[0].passage.end == 77
    assert found.hits[0].passage.text == "CI: pin Python 3.13 until Friday.\n"
    assert found.metrics.context_bytes == 34


def test_line_ranges_keep_crlf_unicode_and_digest_is_whole_record():
    original = record("notes", "prefix\r\nCI: café Python 3.13\r\n")
    index = QualifiedLineIndex(("CI",))
    index.rebuild((original,), limits=ARCHIVE_LIMITS)
    candidates = index.search(query(pins=(original.source,)))
    assert [(item.start, item.end) for item in candidates] == [(8, 30)]
    assert candidates[0].sha256 == hashlib.sha256(original.text.encode()).hexdigest()
    result = retrieve((original,), query(pins=(original.source,)), index)
    assert result.passages[0].text == "CI: café Python 3.13\r\n"


def test_filters_apply_before_one_candidate_cap_and_split_lines_do_not_match():
    stale = record("plan", "CI: Python 3.13", revision="old", role="assistant")
    current = record("plan", "CI: Python 3.13", revision="new")
    split = record("split", "CI: historical\nPython 3.13")
    index = QualifiedLineIndex(("CI",))
    index.rebuild((stale, current, split), limits=ARCHIVE_LIMITS)
    found = index.search(query(
        pins=(stale.source, current.source, split.source), roles=("user",), candidates=1,
    ))
    assert [(item.source.revision, item.start, item.end) for item in found] == [("new", 0, 15)]
    assert index.search(query(pins=(current.source,), roles=("assistant",))) == []


@pytest.mark.parametrize("bad", ["", "  ", "CI\n", "CI\r"])
def test_qualifiers_and_query_are_literal_nonempty_single_line(bad):
    with pytest.raises(ValueError):
        QualifiedLineIndex((bad,))
    index = QualifiedLineIndex(("CI",))
    with pytest.raises(ValueError):
        index.search(query(text=bad, pins=(record("x", "CI: Python 3.13").source,)))


def test_qualifier_limits_and_context_overflow_are_explicit():
    with pytest.raises(ValueError):
        QualifiedLineIndex(("CI", "release"), max_qualifiers=1, max_qualifier_bytes=20)
    with pytest.raises(ValueError):
        QualifiedLineIndex(("é",), max_qualifiers=1, max_qualifier_bytes=1)
    original = record("plan", "CI: pin Python 3.13 until Friday.\n")
    index = QualifiedLineIndex(("CI",))
    index.rebuild((original,), limits=ARCHIVE_LIMITS)
    assert retrieve((original,), query(pins=(original.source,), context=33), index).passages == ()


def test_rebuild_failure_leaves_previous_index_and_closes_reader():
    original = record("plan", "CI: Python 3.13")
    index = QualifiedLineIndex(("CI",))
    index.rebuild((original,), limits=ARCHIVE_LIMITS)
    closed = []

    def reader():
        try:
            yield record("other", "CI: Python 3.14")
        finally:
            closed.append(True)
            raise OSError("reader failed")

    with pytest.raises(OSError):
        index.rebuild(reader(), limits=ARCHIVE_LIMITS)
    assert closed == [True]
    assert index.search(query(pins=(original.source,)))


def test_configuration_is_distinct_and_charges_aggregate_utf8():
    for invalid in ((), ("CI", "CI"), ("\ud800",)):
        with pytest.raises(ValueError):
            QualifiedLineIndex(invalid)
    for invalid_limit in (True, -1, float("inf")):
        with pytest.raises(ValueError):
            QualifiedLineIndex(("CI",), max_qualifiers=invalid_limit)
    with pytest.raises(ValueError, match="max_qualifier_bytes"):
        QualifiedLineIndex(("CI", "é"), max_qualifier_bytes=3)
    assert QualifiedLineIndex(("CI", "é"), max_qualifier_bytes=4).qualifiers == ("CI", "é")


def test_all_literals_on_one_body_once_in_source_order():
    first = record("a", "é\rCI Python 3.13\r[prod]\nPython 3.13 [prod] CI CI\rCI [prod] Python 3.13")
    last = record("z", "CI [prod] Python 3.13\n")
    others = (record("b", "ci [prod] Python 3.13\nCI p Python 3.13\nCI [prod] Python 3-13"),
              record("c", "CI [prod]"), record("d", "Python 3.13"))
    records = (last, *others, first)
    index = QualifiedLineIndex(("[prod]", "CI"))
    index.rebuild(records, limits=ARCHIVE_LIMITS)
    request = RetrievalQuery("Python 3.13", ("old-chat",), "all", ARCHIVE_LIMITS)
    assert retrieve(records, request, index).passages == (
        Passage(first.source, 24, 49, "Python 3.13 [prod] CI CI\r"),
        Passage(first.source, 49, 70, "CI [prod] Python 3.13"),
        Passage(last.source, 0, 22, "CI [prod] Python 3.13\n"),
    )


def test_eligibility_and_staleness_have_different_owners():
    target = record("plan", "CI Python 3.13\ntail")
    denied = (Record(Source("a", "plan", "r1", "user"), target.text),
              record("a", target.text, role="assistant"), record("plan", target.text, revision="r0"))
    index = QualifiedLineIndex(("CI",))
    index.rebuild((*denied, target), limits=ARCHIVE_LIMITS)
    request = query(pins=(target.source,), roles=("user",), candidates=1)
    for policy in ("current", "pinned"):
        match, = index.search(replace(request, revision_policy=policy))
        assert match.source == target.source
    permitted = replace(request, revision_policy="all", pins=())
    match, = index.search(permitted)
    assert match.source == denied[2].source
    changed = replace(target, text="CI Python 3.13\nedit")
    result = retrieve((changed,), request, index)
    assert not result.hits and result.metrics.stale_candidates == 1


def test_bounded_cancelled_rebuild_closes_iterator_and_keeps_snapshot():
    token = CancellationToken()
    index = QualifiedLineIndex(("CI",), cancellation=token)
    original = record("first", "Python 3.13 CI")
    request = query(pins=(original.source,))
    index.rebuild((original,), limits=ARCHIVE_LIMITS)
    replacement = Record(Source("p", "k", "r", "u"), "é")
    extra = replace(replacement, source=Source("p", "j", "r", "u"))
    for limits in (replace(ARCHIVE_LIMITS, max_archive_bytes=11), replace(ARCHIVE_LIMITS, max_records=1)):
        with pytest.raises(ValueError, match="archive exceeds"):
            index.rebuild((replacement, extra), limits=limits)
        assert index.search(request)[0].source == original.source
    events = []

    def interrupted():
        try:
            token.request("stop rebuild")
            yield replacement
            pytest.fail("read after stop")
        finally:
            events.append("closed")

    with pytest.raises(CancellationRequested, match="stop rebuild"):
        index.rebuild(interrupted(), limits=ARCHIVE_LIMITS)
    assert events == ["closed"]
    with pytest.raises(CancellationRequested):
        index.search(request)
    assert index.search(request, cancellation=None)[0].source == original.source
    index.rebuild((), limits=ARCHIVE_LIMITS, cancellation=None)
    assert index.search(request, cancellation=None) == []


@pytest.mark.parametrize("cleanup_fails", (False, True))
def test_cancellation_during_reader_acquisition_closes_once(tmp_path, cleanup_fails):
    original = record("plan", "CI: Python 3.13\n")
    index = QualifiedLineIndex(("CI",), ignore_case=True)
    index.rebuild((original,), limits=ARCHIVE_LIMITS)
    request = query(pins=(original.source,))
    previous = index.search(request)
    token = CancellationToken()
    path = tmp_path / "original.txt"
    path.write_bytes(original.text.encode("utf-8"))

    class ArchiveReader:
        def __init__(self):
            self.handle = None
            self.acquisitions = 0
            self.close_calls = 0
            self.pulls = 0

        def __iter__(self):
            self.acquisitions += 1
            self.handle = path.open("rb")
            token.request("cancel during reader acquisition")
            return self

        def __next__(self):
            self.pulls += 1
            pytest.fail("cancelled reader must not be pulled")

        def close(self):
            self.close_calls += 1
            self.handle.close()
            if cleanup_fails:
                raise OSError("reader close failed")

    reader = ArchiveReader()
    try:
        with pytest.raises(CancellationRequested, match="cancel during reader acquisition") as caught:
            index.rebuild(reader, limits=ARCHIVE_LIMITS, cancellation=token)
        assert reader.close_calls == 1
        assert reader.handle.closed
        assert reader.acquisitions == 1 and reader.pulls == 0
        if cleanup_fails:
            assert isinstance(caught.value.__cause__, OSError)
            assert str(caught.value.__cause__) == "reader close failed"
        else:
            assert caught.value.__cause__ is None
        assert index.search(request) == previous
    finally:
        if reader.handle is not None and not reader.handle.closed:
            reader.handle.close()


def test_one_candidate_governed_cli(installed_cli, provider, tmp_path):
    destination, target = installed_cli
    archive = tmp_path / "originals.sqlite"
    state = tmp_path / "session.sqlite"
    governing = tmp_path / "rules.sqlite"
    adopt_cli_rule(governing, "Use Python 3.13")
    original = record(
        "plan", "CI uses Python 3-13.\nPython 3.13 for docs.\n"
        "CI: pin Python 3.13 until Friday.\n" + "x" * 500,
    )
    assert EvidenceStore(archive, allowed_scopes=("old-chat",)).archive((original,)) == 1
    adopt_cli_rule(governing, "Use Python 3.14")
    authority = GoverningStore(governing, read_only=True).load("catalogue")
    assert authority.revision == 2
    bootstrap = f"import sys, runpy; sys.path.insert(0, {str(target)!r})\n"

    def installed(script, *args):
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-W", "error", "-c", bootstrap + script, *args],
            cwd=destination, env={**os.environ, "CHAT_KEY": KEY},
            capture_output=True, encoding="utf-8", timeout=30,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert result.stderr == ""
        return result.stdout

    lookup = """
from dataclasses import asdict, replace
import json
from plaino.context import Source
from plaino.evidence_store import EvidenceStore
from plaino.governing_state import GoverningStore
from plaino.memory_context import MemoryContext
from plaino.qualified_lines import QualifiedLineIndex
from plaino.retrieval import LiteralIndex, RetrievalLimits, RetrievalQuery

store = EvidenceStore(sys.argv[1], allowed_scopes=("old-chat",))
memory = MemoryContext(GoverningStore(sys.argv[2], read_only=True), store)
limits = RetrievalLimits(1, 2000, 1, 1, 40)
pin = Source("old-chat", "plan", "r1", "user")
query = RetrievalQuery("Python 3.13", ("old-chat",), "pinned", limits, (pin,), ("user",))
originals = (store.get(pin),)
literal, qualified = LiteralIndex(unit="line"), QualifiedLineIndex(("CI",))
for index in (literal, qualified):
    index.rebuild(originals, limits=limits)
short = replace(query, limits=replace(limits, max_context_bytes=33))
print(json.dumps([asdict(memory.acquire_pinned(request, index).result)
                  for request, index in ((query, literal), (query, qualified), (short, qualified))]))
"""
    literal, qualified, short = json.loads(installed(lookup, archive, governing))
    source = {"scope": "old-chat", "key": "plan", "revision": "r1", "role": "user"}
    docs, = literal["hits"]
    assert docs["passage"] == {"source": source, "start": 21, "end": 43, "text": "Python 3.13 for docs.\n"}
    assert literal["metrics"]["context_bytes"] == 22
    hit, = qualified["hits"]
    chosen = hit["passage"]
    assert chosen == {"source": source, "start": 43, "end": 77, "text": "CI: pin Python 3.13 until Friday.\n"}
    assert hit["sha256"] == hashlib.sha256(original.text.encode()).hexdigest()
    assert qualified["metrics"]["context_bytes"] == 34
    assert qualified["metrics"]["candidates_examined"] == 1
    assert short["hits"] == [] and short["metrics"]["context_bytes"] == 0
    assert short["metrics"]["context_omissions"] == 1
    pin = {**chosen["source"], "start": chosen["start"], "end": chosen["end"]}

    base_url, posts, replies = provider
    replies.extend(sse_reply(sse_wire(stream_events(text))) for text in (
        "CI then: 3.13; now: 3.14", "Current: Python 3.14",
    ))
    cli = "runpy.run_module('plaino.cli', run_name='__main__')"
    session = ["--state", str(state), "--session-id", "returning"]
    chat = [*session, "--durable-stream", "--governing-state", str(governing),
            "--project-scope", "catalogue", "--base-url", base_url, "--model", "fixture",
            "--api-key-env", "CHAT_KEY"]

    first = installed(
        cli, *chat, "--evidence-archive", str(archive), "--evidence-scope", "old-chat",
        "--archive-evidence", json.dumps(pin), "Historical target?",
    )
    assert first == "CI then: 3.13; now: 3.14\n"
    print(first, end="")
    assert installed(cli, *chat, "Current target?") == "Current: Python 3.14\n"
    assert [post["path"] for post in posts] == ["/v1/responses", "/v1/responses"]
    initial, reopened = (post["body"] for post in posts)
    assert initial["instructions"] == reopened["instructions"] == "Use Python 3.14"
    assert initial["stream"] is reopened["stream"] is True

    def message(role, text):
        return {"role": role, "content": [{"type": "input_text", "text": text}]}

    quote, question = initial["input"]
    envelope = quote["content"][0]["text"]
    assert quote == message("user", envelope)
    assert json.loads(envelope) == {"kind": "evidence", **chosen}
    assert question == message("user", "Historical target?")
    assert reopened["input"] == [question, message("assistant", first.rstrip("\n")), message("user", "Current target?")]
    with closing(sqlite3.connect(state)) as database:
        saved, later = (json.loads(row[0]) for row in database.execute(
            "SELECT request_json FROM turns WHERE session_id='returning' ORDER BY rowid"))
        assert database.execute(
            "SELECT count(*) FROM turns WHERE session_id='returning' AND response_json IS NOT NULL"
        ).fetchone() == (2,)
        assert database.execute(
            "SELECT json_extract(request_json,'$.request.instructions') FROM turns "
            "WHERE session_id='returning' ORDER BY rowid LIMIT 1"
        ).fetchone() == ("Use Python 3.14",)
    for proposal, wire in ((saved, initial), (later, reopened)):
        assert proposal["context"]["binding"]["authority_revision"] == 2
        assert proposal["request"]["input"] == wire["input"]
        assert proposal["request"]["instructions"] == "Use Python 3.14"
    assert saved["context"]["origins"] == ["governing", "selected", "current_input"]
    assert saved["context"]["provenance"][1] == {
        "item_index": 1, "kind": "evidence", "source": source, "start": 43, "end": 77,
        "request_path": ["input", 0, "content", 0, "text"], "request_start": 0, "request_end": len(envelope),
    }
    assert later["context"]["origins"] == ["governing", "recent", "recent", "current_input"]
    assert GoverningStore(governing, read_only=True).load("catalogue") == authority


def test_ignore_case_requires_an_explicit_boolean_and_preserves_literal_spacing():
    for invalid in (None, 0, 1, "true"):
        with pytest.raises(TypeError, match="ignore_case"):
            QualifiedLineIndex(("CI",), ignore_case=invalid)
    with pytest.raises(TypeError):
        QualifiedLineIndex(("CI",), True)
    original = record("plan", "ci python  3.13\nCI PYTHON 3.13\nci Python 3.13")
    request = query(pins=(original.source,))
    exact = QualifiedLineIndex(("CI",))
    exact.rebuild((original,), limits=ARCHIVE_LIMITS)
    assert exact.search(request) == []
    folded = QualifiedLineIndex(("CI",), ignore_case=True)
    folded.rebuild((original,), limits=ARCHIVE_LIMITS)
    assert [item.text for item in retrieve((original,), request, folded).passages] == [
        "CI PYTHON 3.13\n", "ci Python 3.13",
    ]


def test_folded_qualifiers_and_query_require_whole_scalars_on_one_line():
    original = record("plan", "ß ci\r\nßs CI\r\nStraße ci\r\n")
    for qualifier, phrase in (("s", "ci"), ("ci", "s")):
        index = QualifiedLineIndex((qualifier,), ignore_case=True)
        index.rebuild((original,), limits=ARCHIVE_LIMITS)
        request = query(text=phrase, pins=(original.source,), candidates=1)
        assert retrieve((original,), request, index).passages == (Passage(original.source, 6, 13, "ßs CI\r\n"),)
    for qualifier, phrase in (("STRASSE", "CI"), ("CI", "STRASSE")):
        index = QualifiedLineIndex((qualifier, "SSE"), ignore_case=True)
        index.rebuild((original,), limits=ARCHIVE_LIMITS)
        request = query(text=phrase, pins=(original.source,), context=12)
        result = retrieve((original,), request, index)
        assert result.passages == (Passage(original.source, 13, 24, "Straße ci\r\n"),)
        assert result.metrics.context_bytes == 12


def test_casefold_does_not_normalize_or_charge_expanded_bytes():
    original = record("plan", "ci İ e\u0301\nci É\nİ É\nci İ É")
    index = QualifiedLineIndex(("CI", "i\u0307"), ignore_case=True)
    index.rebuild((original,), limits=ARCHIVE_LIMITS)
    request = query(text="é", pins=(original.source,), candidates=1, context=8)
    result = retrieve((original,), request, index)
    assert result.passages == (Passage(original.source, 17, 23, "ci İ É"),)
    assert result.metrics.context_bytes == 8


def test_folded_lookup_keeps_pin_role_and_scope_exact_before_cutoff():
    target = record("plan", "ci PYTHON 3.13")
    other_role = record("answer", target.text, role="USER")
    split = record("docs", "ci\rPYTHON 3.13")
    earlier = record("plan", target.text, revision="R1")
    other_scope = Record(replace(target.source, scope="OLD-CHAT"), target.text)
    index = QualifiedLineIndex(("CI",), ignore_case=True)
    index.rebuild((target, split, earlier, other_role, other_scope), limits=ARCHIVE_LIMITS)
    request = query(pins=(target.source, split.source, other_role.source), roles=("user",), candidates=1)
    match, = index.search(request)
    assert match.source == target.source
    match, = index.search(replace(request, revision_policy="all", pins=()))
    assert match.source == earlier.source


def test_cancelled_folded_rebuild_preserves_prior_matches():
    token = CancellationToken()
    index = QualifiedLineIndex(("CI",), ignore_case=True, cancellation=token)
    previous = record("plan", "ci PYTHON 3.13")
    request = query(pins=(previous.source,))
    index.rebuild((previous,), limits=ARCHIVE_LIMITS)

    def interrupted():
        yield record("other", "ci Python 3.14")
        token.request("stop rebuild")

    with pytest.raises(CancellationRequested, match="stop rebuild"):
        index.rebuild(interrupted(), limits=ARCHIVE_LIMITS)
    with pytest.raises(CancellationRequested):
        index.search(request)
    assert index.search(request, cancellation=None)[0].source == previous.source


@pytest.fixture
def installed(installed_cli, tmp_path):
    _, target = installed_cli
    checkout = Path(__file__).resolve().parents[1]
    assert not tmp_path.resolve().is_relative_to(checkout)
    assert not target.resolve().is_relative_to(checkout)
    bootstrap = (f"import sys, runpy; from pathlib import Path; sys.path.insert(0, {str(target)!r})\n"
                 f"import plaino; assert Path(plaino.__file__).resolve().parent == Path({str(target / 'plaino')!r})\n")

    def run(script, *args, refused=False):
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-W", "error", "-c", bootstrap + script, *args],
            cwd=tmp_path, env={**os.environ, "CHAT_KEY": KEY},
            capture_output=True, encoding="utf-8", timeout=30,
        )
        if refused:
            assert result.returncode == 1 and not result.stdout
            assert "selected archive evidence rejected" in result.stderr
            assert "No work sent" in result.stderr
        else:
            assert result.returncode == 0, result.stdout + result.stderr
            assert result.stderr == ""
        return result.stdout

    return run


def test_installed_caseless_qualified_line_in_governed_chat(installed, provider, tmp_path):
    original = "CI: docs only.\r\nDocs use Python 3.13.\r\nci: pin PYTHON 3.13 until Friday.\r\n"
    installed('''
import json
from plaino import Record, Source, select
from plaino.authority import propose
from plaino.evidence_store import EvidenceStore
from plaino.governing_state import GoverningStore

rules = GoverningStore("rules.sqlite")
for revision, text in (("1", "Use Python 3.13"), ("2", "Use Python 3.14")):
    current = rules.load("catalogue")
    rule = Record(Source("catalogue", "runtime", revision, "user"), text)
    decision = Record(Source("catalogue", "approval", revision, "user"), "Adopt.")
    proposal = propose(current, "runtime", select(rule, start=0, end=len(text)))
    rules.record_proposal(revision, proposal, original_record=rule)
    rules.adopt("catalogue", revision, expected_revision=current.revision,
                decision=select(decision, start=0, end=len(decision.text)), current_record=rule)
archive = EvidenceStore("originals.sqlite", allowed_scopes=("old-chat",))
assert archive.archive((Record(Source("old-chat", "plan", "r1", "user"), json.loads(sys.argv[1])),)) == 1
''', json.dumps(original))
    lookup = '''
from dataclasses import asdict, replace
import json
from plaino import Source
from plaino.evidence_store import EvidenceStore
from plaino.governing_state import GoverningStore
from plaino.memory_context import MemoryContext
from plaino.qualified_lines import QualifiedLineIndex
from plaino.retrieval import RetrievalLimits, RetrievalQuery, retrieve

store = EvidenceStore("originals.sqlite", allowed_scopes=("old-chat",))
memory = MemoryContext(GoverningStore("rules.sqlite", read_only=True), store)
pin = Source("old-chat", "plan", "r1", "user")
limits = RetrievalLimits(1, 512, 1, 1, 35)
query = RetrievalQuery("Python 3.13", ("old-chat",), "pinned", limits, (pin,), ("user",))
original = store.get(pin)
index = QualifiedLineIndex(("CI",), ignore_case=True)
index.rebuild((original,), limits=limits)
claim, = index.search(query)
assert not index.search(replace(query, allowed_roles=("assistant",)))
assert not index.search(replace(query, pins=(replace(pin, revision="R1"),)))
short = replace(query, limits=replace(limits, max_context_bytes=34))
changed = replace(original, text=original.text + "edit")
print(json.dumps([asdict(claim), asdict(memory.acquire_pinned(query, index).result),
                  asdict(memory.acquire_pinned(short, index).result), asdict(retrieve((changed,), query, index))]))
'''
    claim, result, short, stale = json.loads(installed(lookup))
    source = {"scope": "old-chat", "key": "plan", "revision": "r1", "role": "user"}
    digest = hashlib.sha256(original.encode()).hexdigest()
    assert claim == {"source": source, "start": 39, "end": 74, "sha256": digest, "score": 1}
    hit, = result["hits"]
    chosen = hit["passage"]
    assert chosen == {"source": source, "start": 39, "end": 74, "text": "ci: pin PYTHON 3.13 until Friday.\r\n"}
    assert hit["sha256"] == digest
    assert result["metrics"]["candidates_examined"] == 1 and result["metrics"]["context_bytes"] == 35
    assert not short["hits"] and short["metrics"]["context_omissions"] == 1 and short["metrics"]["context_bytes"] == 0
    assert not stale["hits"] and stale["metrics"]["stale_candidates"] == 1
    authority = GoverningStore(tmp_path / "rules.sqlite", read_only=True).load("catalogue")
    assert authority.revision == 2
    check_governed_chat(installed, provider, tmp_path, chosen, authority)


def test_installed_reopened_chat_keeps_qualified_revision_pin(installed, provider, tmp_path):
    adopt = """
from plaino import Record, Source, select
from plaino.authority import propose
from plaino.governing_state import GoverningStore
rules = GoverningStore("rules.sqlite")
current = rules.load("catalogue")
revision = str(current.revision + 1)
rule = Record(Source("catalogue", "runtime", revision, "user"), sys.argv[1])
decision = Record(Source("catalogue", "approval", revision, "user"), "Adopt.")
rules.record_proposal(revision, propose(current, "runtime", select(rule, start=0, end=len(rule.text))), original_record=rule)
rules.adopt("catalogue", revision, expected_revision=current.revision,
            decision=select(decision, start=0, end=len(decision.text)), current_record=rule)
"""
    installed(adopt, "Use Python 3.13")
    original = "ci: pin PYTHON 3.13 until Friday.\r\n"
    installed("""
import json
from plaino import Record, Source
from plaino.evidence_store import EvidenceStore
store = EvidenceStore("originals.sqlite", allowed_scopes=("old-chat",))
assert store.archive(tuple(Record(Source("old-chat", "plan", revision, "user"), text)
                           for revision, text in json.loads(sys.argv[1]))) == 2
""", json.dumps([["R1", "CI: Python 3.13 for docs.\n"], ["r1", original]]))
    base_url, posts, replies = provider
    cli = "runpy.run_module('plaino.cli', run_name='__main__')"
    state, rules, archive = (tmp_path / name for name in ("chat.sqlite", "rules.sqlite", "originals.sqlite"))
    chat = ["--durable-stream", "--state", str(state), "--session-id", "release",
            "--governing-state", str(rules), "--project-scope", "catalogue",
            "--base-url", base_url.replace("/v1", "/qualified/v1"), "--model", "fixture",
            "--api-key-env", "CHAT_KEY"]

    def relay(handler):
        body = posts[-1]["body"]
        if len(posts) == 2:
            envelope = json.loads(body["input"][0]["content"][0]["text"])
            text = f"Source: {envelope['source']['revision']} / {envelope['text'].rstrip(chr(13) + chr(10))}"
        else:
            text = body["instructions"]
        sse_reply(sse_wire(stream_events(text)))(handler)

    replies.extend((relay, relay, relay))
    assert installed(cli, *chat, "Start release.") == "Use Python 3.13\n"
    installed(adopt, "Use Python 3.14")

    def snapshot():
        snapshots = []
        for path in (archive, rules, state):
            with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as database:
                snapshots.append(tuple(database.iterdump()))
        return snapshots

    before = snapshot()
    trials = json.loads(installed("""
from dataclasses import asdict, replace
import json
from plaino import Source
from plaino.evidence_store import EvidenceStore
from plaino.governing_state import GoverningStore
from plaino.memory_context import MemoryContext
from plaino.qualified_lines import QualifiedLineIndex
from plaino.retrieval import RetrievalLimits, RetrievalQuery
class HostLabel(str):
    def __eq__(self, other):
        return isinstance(other, str) and self.casefold() == other.casefold()
    def __hash__(self):
        return hash(self.casefold())
    def __str__(self):
        return "display-only"
store = EvidenceStore("originals.sqlite", allowed_scopes=("old-chat",))
memory = MemoryContext(GoverningStore("rules.sqlite", read_only=True), store)
limits = RetrievalLimits(2, 512, 1, 1, 35)
originals = store.records("old-chat", max_records=2, max_archive_bytes=512)
index = QualifiedLineIndex(("CI",), ignore_case=True)
index.rebuild(originals, limits=limits)
wrong = QualifiedLineIndex(("CI",), ignore_case=True)
wrong.rebuild((store.get(Source("old-chat", "plan", "R1", "user")),), limits=limits)
trials = []
for policy in ("pinned", "current"):
    for revision in ("r1", HostLabel("r1")):
        query = RetrievalQuery("Python 3.13", ("old-chat",), policy, limits,
                               (Source("old-chat", "plan", revision, "user"),), ("user",))
        short = replace(query, limits=replace(limits, max_context_bytes=34))
        trials.append({
            "claims": [asdict(claim) for claim in index.search(query)],
            "results": [asdict(acquire(query, index).result) for acquire in (memory.acquire, memory.acquire_pinned)],
            "short": [asdict(acquire(short, index).result) for acquire in (memory.acquire, memory.acquire_pinned)],
            "wrong_claims": [asdict(claim) for claim in wrong.search(query)],
            "wrong": [asdict(acquire(query, wrong).result) for acquire in (memory.acquire, memory.acquire_pinned)],
        })
print(json.dumps(trials))
"""))
    assert len(trials) == 4
    assert trials[0] == trials[1] == trials[2] == trials[3]
    source = {"scope": "old-chat", "key": "plan", "revision": "r1", "role": "user"}
    chosen = {"source": source, "start": 0, "end": 35, "text": original}
    digest = hashlib.sha256(original.encode("utf-8")).hexdigest()
    for trial in trials:
        assert trial["claims"] == [{"source": source, "start": 0, "end": 35, "sha256": digest, "score": 1}]
        for result in trial["results"]:
            assert len(result["hits"]) == 1
            assert result["hits"][0]["passage"] == chosen
            assert result["hits"][0]["sha256"] == digest
            assert result["metrics"]["candidates_examined"] == 1
            assert result["metrics"]["context_bytes"] == 35
            assert result["metrics"]["stale_candidates"] == 0
        for result in trial["short"]:
            assert result["hits"] == [] and result["metrics"]["context_bytes"] == 0
            assert result["metrics"]["context_omissions"] == 1
        assert trial["wrong_claims"] == []
        for result in trial["wrong"]:
            assert result["hits"] == [] and result["metrics"]["candidates_examined"] == 0
            assert result["metrics"]["stale_candidates"] == result["metrics"]["context_bytes"] == 0
    assert snapshot() == before and len(posts) == 1
    selected = trials[1]["results"][1]["hits"][0]["passage"]
    pin = {**selected["source"], "start": selected["start"], "end": selected["end"]}
    selection = ["--evidence-archive", str(archive), "--evidence-scope", "old-chat", "--archive-evidence", json.dumps(pin)]
    installed(cli, *chat, *selection, "--max-evidence-bytes", "34", "Historical target?", refused=True)
    assert snapshot() == before and len(posts) == 1
    answer = installed(cli, *chat, *selection, "--max-evidence-bytes", "35", "Historical target?")
    assert answer == "Source: r1 / ci: pin PYTHON 3.13 until Friday.\n"
    print(answer, end="")
    current = installed(cli, *chat, "Current target?")
    assert current == "Use Python 3.14\n"
    print(current, end="")
    assert [post["path"] for post in posts] == ["/qualified/v1/responses"] * 3
    assert not replies
    first, quoted, reopened = (post["body"] for post in posts)

    def message(role, text):
        return {"role": role, "content": [{"type": "input_text", "text": text}]}

    history = [message("user", "Start release."), message("assistant", "Use Python 3.13")]
    assert first["input"] == history[:1] and first["instructions"] == "Use Python 3.13"
    envelope = quoted["input"][0]["content"][0]["text"]
    assert json.loads(envelope) == {"kind": "evidence", **chosen}
    question = message("user", "Historical target?")
    assert quoted["input"] == [message("user", envelope), *history, question]
    assert reopened["input"] == [*history, question, message("assistant", answer.rstrip("\n")), message("user", "Current target?")]
    assert quoted["instructions"] == reopened["instructions"] == "Use Python 3.14"
    assert all(post["body"]["stream"] is True for post in posts)
    with closing(sqlite3.connect(state)) as database:
        saved = database.execute("SELECT request_json, response_json FROM turns WHERE session_id='release' ORDER BY rowid").fetchall()
        assert len(saved) == 3 and all(response is not None for _, response in saved)
        assert database.execute("SELECT count(*) FROM events WHERE session_id='release' AND kind='published'").fetchone() == (3,)
    for position, ((request, _), post) in enumerate(zip(saved, posts, strict=True)):
        proposal = json.loads(request)
        assert proposal["request"]["input"] == post["body"]["input"]
        assert proposal["request"]["instructions"] == post["body"]["instructions"]
        assert proposal["context"]["binding"] == {
            "project_scope": "catalogue", "session_scope": "release", "authority_revision": 1 if position == 0 else 2,
        }
    context = json.loads(saved[1][0])["context"]
    assert context["origins"] == ["governing", "selected", "recent", "recent", "current_input"]
    assert context["provenance"][1] == {
        "item_index": 1, "kind": "evidence", "source": source, "start": 0, "end": 35,
        "request_path": ["input", 0, "content", 0, "text"], "request_start": 0, "request_end": len(envelope),
    }
    assert json.loads(saved[2][0])["context"]["origins"] == ["governing", *["recent"] * 4, "current_input"]
    assert snapshot()[:2] == before[:2]


def check_governed_chat(installed, provider, tmp_path, chosen, authority):
    archive = tmp_path / "originals.sqlite"
    governing = tmp_path / "rules.sqlite"
    state = tmp_path / "session.sqlite"
    pin = {**chosen["source"], "start": chosen["start"], "end": chosen["end"]}

    base_url, posts, replies = provider
    replies.extend(sse_reply(sse_wire(stream_events(text))) for text in (
        "CI then: 3.13; now: 3.14", "Current: Python 3.14",
    ))
    cli = "runpy.run_module('plaino.cli', run_name='__main__')"
    session = ["--state", str(state), "--session-id", "returning"]
    chat = [*session, "--durable-stream", "--governing-state", str(governing),
            "--project-scope", "catalogue", "--base-url", base_url, "--model", "fixture",
            "--api-key-env", "CHAT_KEY"]

    selection = ["--evidence-archive", str(archive), "--evidence-scope", "old-chat",
                 "--archive-evidence", json.dumps(pin)]
    size = len(chosen["text"].encode())
    assert not posts and not state.exists()
    installed(cli, *chat, *selection, "--max-evidence-bytes", str(size - 1), "Historical target?", refused=True)
    assert not posts
    first = installed(cli, *chat, *selection, "--max-evidence-bytes", str(size), "Historical target?")
    assert first == "CI then: 3.13; now: 3.14\n"
    print(first, end="")
    second = installed(cli, *chat, "Current target?")
    assert second == "Current: Python 3.14\n"
    print(second, end="")
    assert [post["path"] for post in posts] == ["/v1/responses", "/v1/responses"]
    initial, reopened = (post["body"] for post in posts)
    assert initial["instructions"] == reopened["instructions"] == "Use Python 3.14"
    assert initial["stream"] is reopened["stream"] is True

    def message(role, text):
        return {"role": role, "content": [{"type": "input_text", "text": text}]}

    quote, question = initial["input"]
    envelope = quote["content"][0]["text"]
    assert quote == message("user", envelope)
    assert json.loads(envelope) == {"kind": "evidence", **chosen}
    assert question == message("user", "Historical target?")
    assert reopened["input"] == [question, message("assistant", first.rstrip("\n")), message("user", "Current target?")]
    with closing(sqlite3.connect(state)) as database:
        saved, later = (json.loads(row[0]) for row in database.execute(
            "SELECT request_json FROM turns WHERE session_id='returning' ORDER BY rowid"))
        assert database.execute(
            "SELECT count(*) FROM turns WHERE session_id='returning' AND response_json IS NOT NULL"
        ).fetchone() == (2,)
        assert database.execute(
            "SELECT json_extract(request_json,'$.request.instructions') FROM turns "
            "WHERE session_id='returning' ORDER BY rowid LIMIT 1"
        ).fetchone() == ("Use Python 3.14",)
    for proposal, wire in ((saved, initial), (later, reopened)):
        assert proposal["context"]["binding"] == {
            "project_scope": "catalogue", "session_scope": "returning", "authority_revision": 2,
        }
        assert proposal["request"]["input"] == wire["input"]
        assert proposal["request"]["instructions"] == "Use Python 3.14"
    assert saved["context"]["origins"] == ["governing", "selected", "current_input"]
    assert saved["context"]["provenance"][1] == {
        "item_index": 1, "kind": "evidence", "source": chosen["source"],
        "start": chosen["start"], "end": chosen["end"],
        "request_path": ["input", 0, "content", 0, "text"], "request_start": 0, "request_end": len(envelope),
    }
    assert later["context"]["origins"] == ["governing", "recent", "recent", "current_input"]
    assert GoverningStore(governing, read_only=True).load("catalogue") == authority
