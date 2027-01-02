"""Reviewed occurrences through planning, installed chat and durable restart."""

from contextlib import closing
from dataclasses import replace
import inspect
import json
import sqlite3

import pytest

from plaino.authority import propose
from plaino.context import Record, Source, select
from plaino.context_selection import StaleSourceError
from plaino.conversation_context import ConversationBinding
from plaino.evidence_store import EvidenceStore
from plaino.governing_state import GoverningStore
from plaino.memory_context import MemoryContext
from plaino.retrieval import LexicalIndex, RetrievalLimits, RetrievalQuery
from test_cli import installed_cli, installed_quote_host, provider, sse_reply, sse_wire, stream_events


def whole(record):
    return select(record, start=0, end=len(record.text))


def adopt(store, version, revision):
    rule = Record(Source("project", "python", str(revision), "user"), f"Use Python {version}")
    proposal = propose(store.load("project"), "python", whole(rule))
    store.record_proposal(str(revision), proposal, original_record=rule)
    store.adopt("project", str(revision), expected_revision=revision,
                decision=whole(rule), current_record=rule)


@pytest.fixture
def searched(tmp_path):
    rules = GoverningStore(tmp_path / "rules.sqlite")
    adopt(rules, "3.13", 0)
    adopt(rules, "3.14", 1)
    archive = EvidenceStore(tmp_path / "archive.sqlite", allowed_scopes=("old",))
    original = Record(Source("old", "release.txt", "r1", "assistant"),
                      "Python draft only.\n\nUse Python 3.13")
    archive.archive((original,))
    limits = RetrievalLimits(4, 10000, 8, 4, 1000)
    query = RetrievalQuery("Python", ("old",), "pinned", limits, (original.source,))
    index = LexicalIndex()
    index.rebuild((original,), limits=limits)
    owner = MemoryContext(rules, archive)
    acquired = owner.acquire_pinned(query, index)
    assert [(hit.passage.start, hit.passage.end) for hit in acquired.result.hits] == [(0, 18), (20, 35)]
    return owner, acquired


def prepare(owner, acquired, **options):
    arguments = dict(current_input=whole(Record(Source("release", "q", "1", "user"), "Now?")),
                     model="fixture", acquisitions=(acquired,), max_items=4,
                     max_bytes=1000, max_request_bytes=8000, max_candidates=8)
    return owner.prepare(ConversationBinding("project", "release", 2), **{**arguments, **options})


@pytest.mark.parametrize("verified", [False, True])
def test_choose_occurrences_in_caller_order_without_changing_receipts(searched, verified):
    owner, acquired = searched
    receipts = (acquired, acquired)
    prepared = prepare(owner, acquired, acquisitions=receipts, hit_choices=((1, 1), (0, 0)),
                       verify_acquisitions=verified)
    assert prepared.acquisitions is receipts
    assert [item.passage for item in prepared.context.plan.items[1:-1]] == [
        acquired.result.hits[1].passage, acquired.result.hits[0].passage,
    ]
    assert prepared.context.request.payload["instructions"] == "Use Python 3.14"
    assert prepared.context.origins == ("governing", "selected", "selected", "current_input")
    assert prepared.acquisitions[0].result.metrics is acquired.result.metrics
    empty = prepare(owner, acquired, hit_choices=(), max_items=2, verify_acquisitions=verified)
    assert empty.context.origins == ("governing", "current_input")
    assert empty.acquisitions == (acquired,)
    assert prepare(owner, acquired, acquisitions=(), hit_choices=(), max_candidates=0,
                   verify_acquisitions=verified).acquisitions == ()


def test_default_omits_but_explicit_selection_is_all_or_nothing(searched):
    owner, acquired = searched
    default = prepare(owner, acquired, max_items=3)
    assert default.context.plan.items[1].passage == acquired.result.hits[0].passage
    assert [(item.passage, item.reason) for item in default.context.plan.omitted] == [
        (acquired.result.hits[1].passage, "item_limit"),
    ]
    selected = prepare(owner, acquired, hit_choices=((0, 1),), max_items=3)
    assert selected.context.plan.items[1].passage == acquired.result.hits[1].passage
    assert selected.context.plan.omitted == ()
    for options, reason in (({"max_items": 3}, "item_limit"),
                            ({"max_bytes": 25}, "byte_limit"),
                            ({"max_request_bytes": 180}, "request_byte_limit"),
                            ({"max_tokens": 20, "tokenizer": len}, "token_limit")):
        with pytest.raises(ValueError, match="chosen hits do not fit context: " + reason):
            prepare(owner, acquired, hit_choices=((0, 0), (0, 1)), **options)


@pytest.mark.parametrize("choices", [False, [], (0,), ((0,),), ((0, 1, 2),), ([0, 1],),
                                    ((True, 0),), ((0, False),), ((-1, 0),), ((0, -1),),
                                    ((0.0, 1),), ((1, 0),), ((0, 2),), ((0, 1), (0, 1))])
def test_bad_choices_fail_before_archive_reads(searched, monkeypatch, choices):
    owner, acquired = searched

    def unexpected(source):
        raise AssertionError("Invalid choices must not read originals")

    monkeypatch.setattr(owner.archive, "get", unexpected)
    with pytest.raises((TypeError, ValueError)):
        prepare(owner, acquired, hit_choices=choices, verify_acquisitions=True)


def test_receipts_and_candidate_choices_remain_bounded(searched):
    owner, acquired = searched
    with pytest.raises(TypeError, match="acquisitions must be a tuple"):
        prepare(owner, acquired, acquisitions=[acquired], hit_choices=())
    with pytest.raises(ValueError, match="acquisitions exceed max_candidates"):
        prepare(owner, acquired, acquisitions=(acquired, acquired), max_candidates=1, hit_choices=())
    with pytest.raises(ValueError, match="hit_choices exceed max_candidates"):
        prepare(owner, acquired, hit_choices=((0, 0), (0, 1)), max_candidates=1)
    for invalid in (True, -1, 1.5):
        with pytest.raises(ValueError, match="max_candidates"):
            prepare(owner, acquired, hit_choices=(), max_candidates=invalid)
    mutable = replace(acquired, result=replace(acquired.result, hits=list(acquired.result.hits)))
    with pytest.raises(TypeError, match="immutable hit tuples"):
        prepare(owner, mutable, hit_choices=((0, 1),))


def test_verification_checks_unchosen_hits_and_reuses_verified_snapshot(searched, monkeypatch):
    owner, acquired = searched
    reads = []
    original_get = owner.archive.get

    def observed(source):
        reads.append(source)
        return original_get(source)

    monkeypatch.setattr(owner.archive, "get", observed)
    prepared = prepare(owner, acquired, hit_choices=((0, 1),), verify_acquisitions=True)
    assert reads == [acquired.result.hits[0].passage.source]
    assert prepared.context.plan.items[1].passage == acquired.result.hits[1].passage
    forged = replace(acquired, result=replace(acquired.result, hits=(
        replace(acquired.result.hits[0], sha256="0" * 64), acquired.result.hits[1],
    )))
    for choices in ((), ((0, 1),)):
        with pytest.raises(StaleSourceError):
            prepare(owner, forged, hit_choices=choices, verify_acquisitions=True)
    hit = acquired.result.hits[1]

    class ChangingHit:
        sha256 = hit.sha256
        reads = 0

        @property
        def passage(self):
            self.reads += 1
            return hit.passage if self.reads == 1 else replace(hit.passage, text="Python 9.99")

    changing = ChangingHit()
    receipt = replace(acquired, result=replace(acquired.result, hits=(acquired.result.hits[0], changing)))
    prepared = prepare(owner, receipt, hit_choices=((0, 1),), verify_acquisitions=True)
    assert changing.reads == 1 and prepared.context.plan.items[1].passage == hit.passage
    with pytest.raises(ValueError, match="scan bound"):
        prepare(owner, acquired, hit_choices=(), verify_acquisitions=True, max_candidates=1)


def test_installed_choose_second_hit_in_reopened_chat(tmp_path, installed_quote_host, provider):
    installed = installed_quote_host
    base_url, posts, replies = provider
    endpoint = base_url.removesuffix("/v1") + "/choice/v1"
    helpers = '''
from plaino.authority import propose
from plaino.context import Record, Source, select
from plaino.governing_state import GoverningStore
''' + inspect.getsource(whole) + inspect.getsource(adopt)
    installed(helpers + '''
from pathlib import Path
Path(".state").mkdir()
adopt(GoverningStore(".state/rules.sqlite"), "3.13", 0)
''')
    cli = "import runpy; runpy.run_module('plaino.cli', run_name='__main__')"
    state = ".state/chosen-memory.sqlite"
    arguments = ("--durable-stream", "--state", state, "--session-id", "release")
    replies.append(sse_reply(sse_wire(stream_events("Earlier: 3.13."))))
    assert installed(cli, *arguments, "--governing-state", ".state/rules.sqlite",
                     "--project-scope", "project", "--model", "fixture", "--base-url", endpoint,
                     "--anonymous", "Start release.") == "Earlier: 3.13.\n"
    replies.append(sse_reply(sse_wire(stream_events("Current: 3.14."))))
    observed = json.loads(installed(helpers + '''
from dataclasses import replace
from pathlib import Path
import json, sys
from plaino.context_selection import StaleSourceError
from plaino.conversation_context import ConversationBinding
from plaino.evidence_store import EvidenceStore
from plaino.governing_state import RevisionConflict
from plaino.memory_context import MemoryContext
from plaino.responses import ResponsesClient
from plaino.retrieval import LexicalIndex, RetrievalLimits, RetrievalQuery
from plaino.session import prepare_conversation_history
from plaino.store import TurnStore
from plaino.streaming_store import DurableStreamingTurnRunner

rules = GoverningStore(".state/rules.sqlite")
adopt(rules, "3.14", 1)
rules = GoverningStore(".state/rules.sqlite")
Path("old").mkdir()
Path("old/release.txt").write_text("Python draft only.\\n\\nUse Python 3.13", encoding="utf-8", newline="")
original = Record(Source("old", "release.txt", "r1", "document"),
                  Path("old/release.txt").read_text(encoding="utf-8"))
archive = EvidenceStore(".state/archive.sqlite", allowed_scopes=("old",))
archive.archive((original,))
owner = MemoryContext(rules, archive)
limits = RetrievalLimits(4, 10000, 8, 4, 1000)
index = LexicalIndex()
index.rebuild((original,), limits=limits)
query = RetrievalQuery("Python", ("old",), "pinned", limits, (original.source,))
acquired = owner.acquire_pinned(query, index)
assert [(hit.passage.start, hit.passage.end) for hit in acquired.result.hits] == [(0,18), (20,35)]
with TurnStore(".state/chosen-memory.sqlite", read_only=True) as journal:
    history = prepare_conversation_history(journal.messages("release"))
assert history == [{"role":"user", "content":"Start release."},
                   {"role":"assistant", "content":"Earlier: 3.13."}]
recent = tuple(whole(Record(Source("release", f"message-{index}", "published", message["role"]),
                            message["content"])) for index, message in enumerate(history))
question = "Which Python applies now?"
binding = ConversationBinding("project", "release", 2)
options = dict(current_input=whole(Record(Source("release", "q", "1", "user"), question)),
               model="fixture", acquisitions=(acquired,), recent=recent,
               max_items=5, max_bytes=1000, max_request_bytes=8000, max_candidates=8,
               verify_acquisitions=True)
automatic = owner.prepare(binding, **options)
assert automatic.context.plan.items[1].passage == acquired.result.hits[0].passage
assert automatic.context.plan.omitted[0].reason == "item_limit"
chosen = owner.prepare(binding, hit_choices=((0,1),), **options)
assert chosen.acquisitions == (acquired,) and not chosen.context.plan.omitted
assert chosen.context.plan.items[1].passage == acquired.result.hits[1].passage
try:
    owner.prepare(binding, hit_choices=((0,1),), **{**options, "max_items":4})
except ValueError as error:
    assert "chosen hits do not fit context: item_limit" in str(error)
else:
    raise AssertionError("Zero remaining quote slots were accepted")
try:
    owner.prepare(replace(binding, authority_revision=1), hit_choices=((0,1),), **options)
except RevisionConflict:
    pass
else:
    raise AssertionError("Stale governing revision was accepted")
replacement = EvidenceStore(".state/replaced.sqlite", allowed_scopes=("old",))
replacement.archive((replace(original, text=original.text.replace("3.13", "3.12")),))
try:
    MemoryContext(rules, replacement).prepare(binding, hit_choices=((0,1),), **options)
except StaleSourceError:
    pass
else:
    raise AssertionError("Replaced original was accepted")
client = ResponsesClient(sys.argv[1], api_key=None, timeout=10)
with TurnStore(".state/chosen-memory.sqlite") as journal:
    runner = DurableStreamingTurnRunner(client, journal)
    before = runner.recover("release")
    assert len(before) == 1 and before[0]["status"] == "published"
    result = runner.run("release", question, model="fixture", prepared_context=chosen.context,
                        authority=rules.load("project"))
    assert result.publication["messages"] == [{"role":"user", "content":question},
                                               {"role":"assistant", "content":"Current: 3.14."}]
quote = chosen.context.plan.items[1].passage
print(json.dumps({"quote":quote.text, "start":quote.start, "end":quote.end,
                  "reply":result.publication["messages"][1]["content"]}))
''', endpoint))
    assert observed == {"quote": "Use Python 3.13", "start": 20, "end": 35, "reply": "Current: 3.14."}
    print(f"{observed['quote']} [{observed['start']},{observed['end']})")
    print(observed["reply"])
    status = json.loads(installed(cli, *arguments, "--state-status"))
    assert len(status["turns"]) == 2
    assert all(turn["status"] == "published" for turn in status["turns"])
    assert all(effect["status"] == "observed" for turn in status["turns"] for effect in turn["effects"])
    assert len(posts) == 2 and all(post["path"] == "/choice/v1/responses" for post in posts)
    assert posts[0]["body"]["instructions"] == "Use Python 3.13"
    source = {"scope":"old", "key":"release.txt", "revision":"r1", "role":"document"}
    envelope = json.dumps({"kind":"evidence", "source":source, "start":20, "end":35,
                           "text":"Use Python 3.13"}, separators=(",", ":"))
    texts = (envelope, "Start release.", "Earlier: 3.13.", "Which Python applies now?")
    assert posts[1]["body"] == {
        "model":"fixture", "instructions":"Use Python 3.14", "stream":True,
        "input":[{"role":role, "content":[{"type":"input_text", "text":text}]}
                 for role, text in zip(("user", "user", "assistant", "user"), texts, strict=True)],
    }
    capture = tmp_path / ".state/choice-requests.json"
    capture.write_text(json.dumps(posts, indent=2), encoding="utf-8")
    snapshot = tmp_path / state
    with closing(sqlite3.connect(snapshot)) as database:
        assert database.execute("SELECT count(*) FROM turns WHERE session_id='release'").fetchone() == (2,)
        assert database.execute('''SELECT count(*) FROM turns WHERE session_id='release'
            AND json_extract(request_json,'$.context.binding.authority_revision')=2
            AND json_extract(request_json,'$.context.provenance[1].start')=20
            AND instr(request_json,'Python draft only.')=0
            AND json_extract(response_json,'$.messages[1].content')='Current: 3.14.' ''').fetchone() == (1,)
    print(f"SQLite snapshot: {snapshot}")
    print(f"Loopback capture: {capture}")
