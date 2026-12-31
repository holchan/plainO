from contextlib import closing
from dataclasses import asdict, dataclass, replace
import hashlib
import inspect
import json
import os
import sqlite3
import subprocess
import sys

import pytest

from plaino.authority import propose
from plaino.context import Record, Source, select
from plaino.governing_state import GoverningStore, ProposalSummary
from plaino.proposal_search import find_proposal_lines
from plaino.retrieval import RetrievalLimits
from test_cli import KEY, installed_cli, installed_quote_host, provider, sse_reply, sse_wire, stream_events


NOTES = Record(Source("catalogue", "notes", "v1", "assistant"),
               "Use Python 3.13\nTemporary for plugins.\nNo installs.")
LIMITS = RetrievalLimits(1, 76, 2, 1, 23, max_query_bytes=16)


def archive(store, pin, record, key="runtime", *, start=0, end=None, adopt=False):
    authority = store.load(record.source.scope)
    passage = select(record, start=start, end=len(record.text) if end is None else end)
    store.record_proposal(pin, propose(authority, key, passage), original_record=record)
    if adopt:
        decision = Record(Source(authority.scope, "approval", pin, "user"), "Adopt.")
        store.adopt(authority.scope, pin, expected_revision=authority.revision,
                    decision=select(decision, start=0, end=6), current_record=record)


def search(store, **changes):
    options = dict(scope="catalogue", proposal_ids=("p1", "p2"), text="plugins",
                   limits=LIMITS, max_proposals=2, max_metadata_bytes=16)
    return find_proposal_lines(store, **(options | changes))


class HostID(str):
    def __conform__(self, protocol):
        return self.lower() if protocol is sqlite3.PrepareProtocol else None

    def __hash__(self):
        return ~str.__hash__(self)


@dataclass(frozen=True, slots=True)
class HostLimits(RetrievalLimits):
    max_previews: int = 2


@pytest.mark.parametrize(("field", "value"), [
    ("max_records", -1), ("max_archive_bytes", float("nan")),
    ("max_candidates", -1), ("max_results", -1),
    ("max_context_bytes", float("nan")), ("max_query_bytes", float("nan")),
])
def test_inherited_limits_are_validated_before_any_original_is_read(field, value):
    class Unread:
        def proposal(self, scope, proposal_id):
            pytest.fail("invalid limits reached the store")

    limits = HostLimits(**{**asdict(LIMITS), field: value})
    with pytest.raises(ValueError, match=field):
        search(Unread(), limits=limits)


def test_inherited_limits_snapshot_survives_host_changes_during_reads(tmp_path):
    limits = HostLimits(**asdict(LIMITS))

    class ChangingStore(GoverningStore):
        def proposal(self, scope, proposal_id):
            for field in ("max_archive_bytes", "max_candidates", "max_results", "max_context_bytes"):
                object.__setattr__(limits, field, 0)
            return super().proposal(scope, proposal_id)

    path = tmp_path / "limits.sqlite"
    writer = GoverningStore(path)
    archive(writer, "p1", NOTES, end=15)
    archive(writer, "p2", NOTES, "setup", start=39)
    expected = search(GoverningStore(path, read_only=True))
    actual = search(ChangingStore(path, read_only=True), limits=limits)
    assert actual == expected
    assert len(actual.matches) == 1 and actual.metrics.context_bytes == 23
    assert limits.max_context_bytes == 0


def test_preflight_before_any_original_is_read():
    class Unread:
        def proposal(self, scope, proposal_id):
            pytest.fail("invalid selection reached the store")

    for invalid in (
        {"scope": " "}, {"max_proposals": True}, {"max_proposals": 1},
        {"max_metadata_bytes": float("inf")}, {"max_metadata_bytes": -1},
        {"proposal_ids": ["p1"]}, {"proposal_ids": ("p1", "p1")},
        {"proposal_ids": ("p1", HostID("p1"))}, {"proposal_ids": ("p1", 2)},
        {"proposal_ids": ("p1", " ")}, {"proposal_ids": ("p1", "\ud800")},
        {"proposal_ids": ("p1", "\u00e9"), "max_metadata_bytes": 3},
        {"text": "\t"}, {"text": "\udfff"}, {"text": "plugin\u00e9"}, {"limits": None},
    ):
        with pytest.raises((ValueError, TypeError)):
            search(Unread(), **invalid)


def test_adaptable_host_ids_keep_case_distinct_originals_after_serialization(tmp_path):
    path = tmp_path / "ids.sqlite"
    writer = GoverningStore(path)
    shipping = Record(Source("team", "note-A", "v1", "assistant"),
                      "Ship by air.\nReason: arrival date.")
    billing = Record(Source("team", "note-a", "v1", "assistant"),
                     "Invoice monthly.\nReason: accounting.")
    archive(writer, "A", shipping, "shipping", end=12)
    archive(writer, "a", billing, "billing", end=16)
    reader = GoverningStore(path, read_only=True)
    result = find_proposal_lines(
        reader, scope="team", proposal_ids=(HostID("A"), "a"), text="Reason",
        limits=RetrievalLimits(2, 180, 4, 4, 128), max_proposals=2, max_metadata_bytes=20,
    )
    assert [(match.hit.passage.text, match.proposals) for match in result.matches] == [
        ("Reason: arrival date.", (ProposalSummary("A", "shipping", 0),)),
        ("Reason: accounting.", (ProposalSummary("a", "billing", 0),)),
    ]
    reopened = GoverningStore(path, read_only=True)
    for match, original in zip(result.matches, (shipping, billing), strict=True):
        link, = match.proposals
        assert type(link.proposal_id) is str
        saved = json.loads(json.dumps(asdict(link)))
        evidence = reopened.proposal("team", saved["proposal_id"])
        assert evidence.original_record == original
        assert match.hit.passage.source == original.source


def test_mismatched_returned_id_aborts_selection(tmp_path):
    class RedirectedStore(GoverningStore):
        def proposal(self, scope, proposal_id):
            return super().proposal(scope, "p1")

    path = tmp_path / "redirected.sqlite"
    archive(GoverningStore(path), "p1", NOTES, end=15)
    with pytest.raises(ValueError, match="proposal ID"):
        search(RedirectedStore(path, read_only=True), max_metadata_bytes=18)


@pytest.mark.parametrize("redirect", ["both", "proposal", "original_record"])
def test_same_id_from_another_scope_aborts_selection(tmp_path, redirect):
    class FallbackStore(GoverningStore):
        def proposal(self, scope, proposal_id):
            try:
                return super().proposal(scope, proposal_id)
            except KeyError:
                foreign = super().proposal("elsewhere", proposal_id)
                if redirect == "both":
                    return foreign
                local = super().proposal(scope, "p1")
                return replace(local, proposal_id=proposal_id,
                               **{redirect: getattr(foreign, redirect)})

    path = tmp_path / "fallback.sqlite"
    writer = GoverningStore(path)
    archive(writer, "p1", NOTES, end=15)
    archive(writer, "p2", replace(NOTES, source=replace(NOTES.source, scope="elsewhere")),
            "setup", start=39)
    before = path.read_bytes()
    with pytest.raises(ValueError, match="scope"):
        search(FallbackStore(path, read_only=True), limits=RetrievalLimits(2, 200, 3, 2, 100),
               max_metadata_bytes=18)
    assert path.read_bytes() == before


@pytest.mark.parametrize("conflict", [replace(NOTES, text=NOTES.text + "!"),
                                      replace(NOTES, source=replace(NOTES.source, role="user"))])
def test_reject_conflicting_copies_even_without_results(tmp_path, conflict):
    store = GoverningStore(tmp_path / "conflict.sqlite")
    archive(store, "p1", NOTES, end=15)
    archive(store, "p2", conflict, "setup", end=15)
    with pytest.raises(ValueError, match="conflicting"):
        search(store, limits=replace(LIMITS, max_results=0))


class CaselessString(str):
    def __eq__(self, other):
        return self.casefold() == other.casefold()

    def __ne__(self, other):
        return not self == other


@pytest.mark.parametrize("change", [
    {"source": replace(NOTES.source, scope=CaselessString("CATALOGUE"))},
    {"source": replace(NOTES.source, key=CaselessString("NOTES"))},
    {"source": replace(NOTES.source, revision=CaselessString("V1"))},
    {"source": replace(NOTES.source, role="user")},
    {"text": CaselessString("NO INSTALLS.")},
    {"start": 38, "end": 50},
    {"start": 40, "end": 52},
], ids=["scope", "key", "revision", "role", "text", "shifted", "past-end"])
def test_zero_results_still_require_each_passage_to_match_a_shared_original(tmp_path, change):
    path = tmp_path / "shared.sqlite"
    writer = GoverningStore(path)
    archive(writer, "p1", NOTES, end=15)
    archive(writer, "p2", NOTES, "setup", start=39)
    reads = []

    class CachedReader(GoverningStore):
        def proposal(self, scope, proposal_id):
            reads.append(proposal_id)
            evidence = super().proposal(scope, proposal_id)
            if proposal_id == "p1":
                return evidence
            passage = replace(evidence.proposal.passage, **change)
            return replace(evidence, proposal=replace(evidence.proposal, passage=passage))

    with pytest.raises(ValueError):
        search(CachedReader(path, read_only=True), limits=replace(LIMITS, max_results=0))
    assert reads == ["p1", "p2"]


def test_selected_revisions_have_separate_links_and_aggregate_limits(tmp_path):
    path = tmp_path / "rules.sqlite"
    writer = GoverningStore(path)
    archive(writer, "p1", NOTES, end=15)
    second = Record(replace(NOTES.source, revision="v2"), "plugins \u00e9")
    archive(writer, "p2", second, "cl\u00e9")
    archive(writer, "p3", NOTES, "setup", start=39)
    reads = []

    class Reader(GoverningStore):
        def proposal(self, scope, proposal_id):
            reads.append((scope, proposal_id))
            return super().proposal(scope, proposal_id)

    store = Reader(path, read_only=True)
    limits = replace(LIMITS, max_records=2, max_archive_bytes=111, max_results=2,
                     max_context_bytes=33)
    result = search(store, limits=limits, max_metadata_bytes=15)
    assert reads == [("catalogue", "p1"), ("catalogue", "p2")]
    assert [(match.hit.passage.source, match.proposals) for match in result.matches] == [
        (NOTES.source, (ProposalSummary("p1", "runtime", 0),)),
        (second.source, (ProposalSummary("p2", "cl\u00e9", 0),)),
    ]
    assert result.metrics.context_bytes == 33
    truncated = search(store, limits=replace(limits, max_candidates=1))
    assert truncated.matches == result.matches[:1] and not truncated.metrics.provider_exhausted
    limited = search(store, limits=replace(limits, max_results=1))
    assert limited.matches == result.matches[:1] and limited.metrics.result_omissions == 1
    with pytest.raises(KeyError):
        search(store, proposal_ids=("p1", "missing"))
    with pytest.raises(ValueError, match="max_metadata_bytes"):
        search(store, limits=limits, max_metadata_bytes=14)
    for field, value in (("max_records", 1), ("max_archive_bytes", 110)):
        reads.clear()
        with pytest.raises(ValueError, match=field):
            search(store, limits=replace(limits, **{field: value}), max_proposals=3,
                   max_metadata_bytes=22, proposal_ids=("p1", "p2", "p3"))
        assert reads == [("catalogue", "p1"), ("catalogue", "p2")]


CLI = "import runpy; runpy.run_module('plaino.cli', run_name='__main__')"


LOOKUP = '''
from plaino.governing_state import GoverningStore, ProposalSummary
from plaino.proposal_search import find_proposal_lines
from plaino.retrieval import RetrievalLimits

store = GoverningStore(sys.argv[1], read_only=True)
page = store.proposal_page("catalogue", limit=2, max_metadata_bytes=16)
assert [entry.proposal_id for entry in page.entries] == ["p1", "p2"]

def lookup(budget):
    return find_proposal_lines(
        store, scope="catalogue", proposal_ids=("p2", "p1"), text="plugins",
        limits=RetrievalLimits(1, 76, 2, 1, budget, max_query_bytes=16),
        max_proposals=2, max_metadata_bytes=16,
    )

short = lookup(22)
assert not short.matches and short.metrics.context_omissions == 1 and short.metrics.context_bytes == 0
result = lookup(23)
match, = result.matches
assert result.metrics.context_bytes == 23 and result.metrics.candidates_examined == 1
assert match.proposals == (ProposalSummary("p2", "setup", 1), ProposalSummary("p1", "runtime", 0))
'''


FOLLOWUP = '''
import os
from plaino.context import Record, Source, select
from plaino.context_budget import OptionalEvidence
from plaino.conversation_context import ConversationBinding, prepare_conversation_context
from plaino.responses import ResponsesClient
from plaino.store import TurnStore
from plaino.streaming_store import DurableStreamingTurnRunner

scope, session, prompt = sys.argv[4:]
authority = store.load(scope)
question = Record(Source(session, "question", "1", "user"), prompt)
prepared = prepare_conversation_context(
    ConversationBinding(scope, session, authority.revision), authority=authority,
    current_input=select(question, start=0, end=len(question.text)), model="fixture",
    selected=(OptionalEvidence(match.hit.passage),),
    max_items=3, max_bytes=128, max_request_bytes=4096,
)
client = ResponsesClient(sys.argv[3], api_key=os.environ["CHAT_KEY"], timeout=10)
with TurnStore(sys.argv[2]) as turns:
    turns.create_session(session)
    outcome = DurableStreamingTurnRunner(client, turns).run(
        session, question.text, model="fixture", prepared_context=prepared, authority=authority,
    )
    for message in outcome.publication["messages"]:
        if message["role"] == "assistant":
            print(message["content"])
'''


def test_find_shared_rationale_after_cli_reopen(tmp_path, installed_cli, provider):
    destination, target = installed_cli
    base, posts, replies = provider
    endpoint = base.removesuffix("/v1") + "/history/v1"
    state = tmp_path / "rationale.sqlite"
    rules = tmp_path / "rules.sqlite"
    writer = GoverningStore(rules)
    archive(writer, "p1", NOTES, end=15, adopt=True)
    archive(writer, "p2", NOTES, "setup", start=39)
    archive(writer, "other", Record(replace(NOTES.source, key="private"), "Other plugins."))
    archive(writer, "p1", Record(replace(NOTES.source, scope="elsewhere"), "Foreign plugins."))

    def installed(script, *arguments):
        bootstrap = f"import sys, runpy; sys.path.insert(0, {str(target)!r})\n"
        completed = subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-W", "error", "-c", bootstrap + script, *arguments],
            cwd=destination, env={**os.environ, "CHAT_KEY": KEY}, capture_output=True,
            encoding="utf-8", timeout=30,
        )
        assert completed.returncode == 0, completed.stdout + completed.stderr
        assert not completed.stderr
        return completed.stdout

    before = rules.read_bytes()
    found = json.loads(installed(LOOKUP + '''
import json
from dataclasses import asdict
print(json.dumps(asdict(match.hit)))
''', rules))
    source = {"scope": "catalogue", "key": "notes", "revision": "v1", "role": "assistant"}
    passage = {"source": source, "start": 16, "end": 39, "text": "Temporary for plugins.\n"}
    assert found["passage"] == passage
    assert found["sha256"] == hashlib.sha256(NOTES.text.encode()).hexdigest()
    assert rules.read_bytes() == before and not posts and not state.exists()

    replies.append(sse_reply(sse_wire(stream_events("Noted."))))
    first = installed(CLI,
                      "--state", state, "--session-id", "first", "--durable-stream",
                      "--governing-state", rules, "--project-scope", "catalogue",
                      "--base-url", endpoint, "--api-key-env", "CHAT_KEY", "--model", "fixture",
                      "What is the rule?")
    assert first == "Noted.\n" and len(posts) == 1
    assert posts[0]["body"]["instructions"] == "Use Python 3.13"
    archive(writer, "new", Record(Source("catalogue", "rule", "2", "user"), "Use Python 3.14"),
            adopt=True)
    corrected = rules.read_bytes()
    replies.append(sse_reply(sse_wire(stream_events("Temporary for ", "plugins."))))
    answer = installed(LOOKUP + FOLLOWUP, rules, state, endpoint,
                       "catalogue", "followup", "Why the old rule?")
    assert answer == "Temporary for plugins.\n"
    print(answer, end="")
    assert rules.read_bytes() == corrected
    assert [post["path"] for post in posts] == ["/history/v1/responses"] * 2
    request = posts[1]["body"]
    assert request["stream"] is True and request["instructions"] == "Use Python 3.14"
    wire = json.dumps(request)
    assert wire.count("Temporary for plugins.") == 1
    assert not any(text in wire for text in ("3.13", "No installs.", "Other plugins.", "Foreign plugins."))
    quote, question = request["input"]
    envelope = quote["content"][0]["text"]
    assert quote == {"role": "user", "content": [{"type": "input_text", "text": envelope}]}
    assert json.loads(envelope) == {"kind": "evidence", **passage}
    assert question == {"role": "user", "content": [{"type": "input_text", "text": "Why the old rule?"}]}
    with closing(sqlite3.connect(state)) as database:
        row, = database.execute("SELECT request_json FROM turns WHERE session_id='followup'")
    saved = json.loads(row[0])
    assert saved["request"]["instructions"] == "Use Python 3.14"
    assert saved["request"]["input"] == request["input"]
    context = saved["context"]
    assert context["binding"] == {"project_scope": "catalogue", "session_scope": "followup",
                                  "authority_revision": 2}
    assert context["origins"] == ["governing", "selected", "current_input"]
    assert [entry for entry in context["provenance"] if entry["kind"] == "evidence"] == [{
        "item_index": 1, "kind": "evidence", "source": source, "start": 16, "end": 39,
        "request_path": ["input", 0, "content", 0, "text"], "request_start": 0, "request_end": len(envelope),
    }]


CI_LOOKUP = '''
from plaino.context import Passage, Record, Source
from plaino.governing_state import GoverningStore, ProposalSummary
from plaino.proposal_search import find_proposal_lines
from plaino.retrieval import RetrievalLimits

reads = []
class Reader(GoverningStore):
    def proposal(self, scope, proposal_id):
        reads.append((scope, proposal_id))
        return super().proposal(scope, proposal_id)

def lookup(reader, budget):
    reads.clear()
    try:
        return find_proposal_lines(
            reader, scope="release", proposal_ids=("ci",), text="Reason:",
            limits=RetrievalLimits(1, 96, 1, 1, budget), max_proposals=1, max_metadata_bytes=8,
        )
    finally:
        assert reads == [("release", "ci")]
'''


def test_installed_reopen_ci_rationale_after_cache_correction(tmp_path, installed_quote_host, provider):
    installed = installed_quote_host
    base, posts, replies = provider
    rules = tmp_path / "rules.sqlite"
    state = tmp_path / "history.sqlite"
    setup = '''
from plaino.authority import propose
from plaino.context import Record, Source, select
from plaino.governing_state import GoverningStore
store = GoverningStore(sys.argv[1])
''' + inspect.getsource(archive)
    cached = installed(setup + r'''
import json
from dataclasses import asdict
docs = Record(Source("release", "notes", "r0", "user"), "Use Python 3.13\nReason: Docs only.")
ci = Record(Source("release", "notes", "r1", "user"), "Use Python 3.13\nReason: CI plugin.")
archive(store, "docs", docs, "python", end=15)
archive(store, "ci", ci, "python", end=15, adopt=True)
print(json.dumps(asdict(docs)))
''', rules)

    def saved_turns():
        with closing(sqlite3.connect(state.as_uri() + "?mode=ro", uri=True)) as database:
            return database.execute(
                "SELECT session_id, turn_id, request_json, response_json FROM turns ORDER BY session_id"
            ).fetchall()

    replies.append(sse_reply(sse_wire(stream_events("Noted."))))
    answer = installed(CLI, "--state", state, "--session-id", "first", "--durable-stream",
                       "--governing-state", rules, "--project-scope", "release",
                       "--base-url", base, "--model", "fixture", "--api-key-env", "CHAT_KEY",
                       "Which Python should CI use?")
    assert answer == "Noted.\n" and len(posts) == 1
    assert posts[0]["body"]["instructions"] == "Use Python 3.13"
    assert posts[0]["body"]["input"] == [
        {"role": "user", "content": [{"type": "input_text", "text": "Which Python should CI use?"}]}
    ]
    first, = saved_turns()
    initial = json.loads(first[2])
    assert first[0] == "first" and initial["request"] == posts[0]["body"]
    assert initial["context"]["binding"]["authority_revision"] == 1
    assert json.loads(first[3])["messages"][-1] == {"role": "assistant", "content": "Noted."}

    installed(setup + '''
current = Record(Source("release", "notes", "r2", "user"), "Use Python 3.14")
archive(store, "current", current, "python", adopt=True)
''', rules)
    corrected = rules.read_bytes()
    installed(CI_LOOKUP + '''
import json
from dataclasses import replace
cached = json.loads(sys.argv[2])
docs = Record(Source(**cached["source"]), cached["text"])

class CachedReader(Reader):
    def proposal(self, scope, proposal_id):
        evidence = super().proposal(scope, proposal_id)
        original = evidence.original_record
        variants = (docs, replace(original, text=original.text.replace("3.13", "3.12")),
                    replace(original, source=replace(original.source, role="assistant")))
        return replace(evidence, original_record=variants[variant])

for variant in range(3):
    try:
        lookup(CachedReader(sys.argv[1], read_only=True), 18)
    except ValueError:
        pass
    else:
        raise AssertionError("CI proposal linked to an inconsistent original")
''', rules, cached)
    assert rules.read_bytes() == corrected and saved_turns() == [first] and len(posts) == 1

    prompt = "Why did CI use Python 3.13?"
    replies.append(sse_reply(sse_wire(stream_events("Reviewed."))))
    output = installed(CI_LOOKUP + r'''
import hashlib
store = Reader(sys.argv[1], read_only=True)
short = lookup(store, 17)
assert not short.matches and short.metrics.context_omissions == 1 and short.metrics.context_bytes == 0
result = lookup(store, 18)
assert result.metrics.context_bytes == 18 and result.metrics.candidates_examined == 1
match, = result.matches
summary, = match.proposals
assert summary == ProposalSummary("ci", "python", 0)
passage = match.hit.passage
assert passage == Passage(Source("release", "notes", "r1", "user"), 16, 34, "Reason: CI plugin.")
assert match.hit.sha256 == hashlib.sha256(b"Use Python 3.13\nReason: CI plugin.").hexdigest()
print(f"{summary.proposal_id} {passage.source.key}@{passage.source.revision} "
      f"[{passage.start},{passage.end}): {passage.text}")
''' + FOLLOWUP, rules, state, base, "release", "later", prompt)
    assert output == "ci notes@r1 [16,34): Reason: CI plugin.\nReviewed.\n"
    print(output, end="")
    assert [post["path"] for post in posts] == ["/v1/responses"] * 2
    source = {"scope": "release", "key": "notes", "revision": "r1", "role": "user"}
    envelope = json.dumps({"kind": "evidence", "source": source, "start": 16, "end": 34,
                           "text": "Reason: CI plugin."}, separators=(",", ":"))
    expected = {
        "model": "fixture", "stream": True, "instructions": "Use Python 3.14",
        "input": [{"role": "user", "content": [{"type": "input_text", "text": text}]}
                  for text in (envelope, prompt)],
    }
    assert posts[1]["body"] == expected
    original, later = saved_turns()
    assert original == first and later[0] == "later"
    assert "Docs only." not in later[2] and "Docs only." not in later[3]
    saved = json.loads(later[2])
    assert saved["request"] == expected
    context = saved["context"]
    assert context["binding"] == {"project_scope": "release", "session_scope": "later",
                                  "authority_revision": 2}
    assert context["origins"] == ["governing", "selected", "current_input"]
    assert context["provenance"][1] == {
        "item_index": 1, "kind": "evidence", "source": source, "start": 16, "end": 34,
        "request_path": ["input", 0, "content", 0, "text"], "request_start": 0, "request_end": len(envelope),
    }
    assert json.loads(later[3])["messages"] == [
        {"role": "user", "content": prompt}, {"role": "assistant", "content": "Reviewed."},
    ]
    status = json.loads(installed(CLI, "--state-status", "--durable-stream", "--state", state,
                                  "--session-id", "later"))
    turn, = status["turns"]
    assert status["session_id"] == "later" and turn["turn_id"] == later[1] and turn["status"] == "published"
    assert len(posts) == 2 and rules.read_bytes() == corrected
