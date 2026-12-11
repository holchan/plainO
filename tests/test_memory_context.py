"""Public memory composition, real SQLite/restart and fixture wire evidence."""

from contextlib import contextmanager
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import venv

import pytest

from plaino.authority import propose
from plaino.context import ContextItem, Record, Source, select
from plaino.context_cache import ContextCache, ContextKey
from plaino.context_selection import StaleSourceError
from plaino.conversation_context import ConversationBinding
from plaino.evidence_store import EvidenceStore, ScopeDeniedError
from plaino.governing_state import GoverningStore, RevisionConflict
from plaino.memory_context import MemoryContext
from plaino.responses import ResponsesClient
from plaino.retrieval import LexicalIndex, RetrievalLimits, RetrievalQuery
from plaino.session import TurnError, TurnRunner
from plaino.store import TurnStore
from plaino.streaming_turn import compose_streamed_turn


LIMITS = RetrievalLimits(20, 5000, 10, 4, 1000)
BINDING = ConversationBinding("project", "chat-2", 2)


def record(scope, key, revision, text, role="user"):
    return Record(Source(scope, key, revision, role), text)


def whole(value):
    return select(value, start=0, end=len(value.text))


def accept(store, version, revision):
    rule = record("project", "python", str(revision), f"Use Python {version}")
    decision = whole(record("project", "accept", str(revision), "Accept this rule."))
    proposal = propose(store.load("project"), "python", whole(rule))
    store.record_proposal(str(revision), proposal, original_record=rule)
    store.adopt("project", str(revision), expected_revision=revision,
                decision=decision, current_record=rule)
    return rule


@pytest.fixture
def saved(tmp_path):
    path = tmp_path / "memory.sqlite"
    store = GoverningStore(path)
    rules = (accept(store, "3.13", 0), accept(store, "3.14", 1))
    discussions = (
        record("chat-1", "discussion", "r1", "We selected Python 3.13 before the upgrade."),
        record("chat-1", "discussion", "r2", "We corrected the choice to Python 3.14."),
    )
    archive = EvidenceStore(path, allowed_scopes=("project", "chat-1", "private"))
    archive.archive((*rules, *discussions,
                     record("private", "discussion", "r1", "Python secret discussion.")))
    return path, discussions


def memory(path, scopes=("chat-1",)):
    return MemoryContext(GoverningStore(path), EvidenceStore(path, allowed_scopes=scopes))


def prepare(owner, **options):
    arguments = dict(current_input=whole(record("chat-2", "draft", "edit-1", "What applies?")),
                     model="fixture-model", max_items=8, max_bytes=1000,
                     max_request_bytes=8000, max_candidates=8)
    arguments.update(options)
    return owner.prepare(BINDING, **arguments)


def query(policy="all", pins=(), scopes=("chat-1",), text="Python", limits=LIMITS):
    return RetrievalQuery(text, scopes, policy, limits, pins)


def acquire(owner, request):
    index = LexicalIndex()
    index.rebuild(owner.records(request), limits=request.limits)
    return owner.acquire(request, index)


@contextmanager
def wire_provider():
    requests = []
    terminal = {"type": "response.completed", "response": {
        "id": "wire-response", "status": "completed", "output": [],
    }}
    body = ("data: " + json.dumps(terminal) + "\n\n").encode()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            requests.append((self.path, self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
    thread.start()
    try:
        yield ResponsesClient(f"http://127.0.0.1:{server.server_port}", timeout=5), requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)
        assert not thread.is_alive()


def test_reopen_acquire_old_discussion_and_submit_complete_wire_request(saved):
    path, discussions = saved
    owner = memory(path)
    initial = prepare(owner)
    acquired = acquire(owner, query("pinned", (discussions[0].source,)))
    prepared = prepare(owner, acquisitions=(acquired,))
    historical_text = ('{"kind":"evidence","source":{"scope":"chat-1",'
                       '"key":"discussion","revision":"r1","role":"user"},'
                       '"start":0,"end":43,"text":"We selected Python 3.13 before the upgrade."}')
    expected = {
        "model": "fixture-model", "instructions": "Use Python 3.14",
        "input": [
            {"role": "user", "content": [{"type": "input_text", "text": historical_text}]},
            {"role": "user", "content": [{"type": "input_text", "text": "What applies?"}]},
        ],
    }
    assert prepared.context.request.payload == expected
    assert len(initial.context.request.payload["input"]) == 1
    assert prepared.acquisitions == (acquired,)
    assert acquired.result.passages == (whole(discussions[0]),)
    assert prepared.context.binding == BINDING
    assert prepared.context.origins == ("governing", "selected", "current_input")
    provenance = prepared.context.request.provenance
    assert [p.source for p in provenance] == [Source("project", "python", "1", "user"),
                                            discussions[0].source,
                                            Source("chat-2", "draft", "edit-1", "user")]
    for p in provenance:
        target = prepared.context.request.payload
        for part in p.request_path:
            target = target[part]
        assert target[p.request_start:p.request_end] == (
            historical_text if p.kind == "evidence" else
            "Use Python 3.14" if p.kind == "instruction" else "What applies?")
    with wire_provider() as (client, requests):
        result = compose_streamed_turn(client, prepared.context.request.payload)
    assert result.status == "completed"
    assert result.raw_evidence == ({"type": "response.completed", "response": {
        "id": "wire-response", "status": "completed", "output": [],
    }},)
    assert len(requests) == 1
    assert requests[0][0] == "/responses"
    assert json.loads(requests[0][1]) == {**expected, "stream": True}
    assert GoverningStore(path).load("project").revision == 2
    assert EvidenceStore(path, allowed_scopes=("chat-1",)).get(discussions[0].source) == discussions[0]


def test_queries_and_index_misses_cannot_revive_superseded_or_revoked_rules(saved):
    path, discussions = saved
    owner = memory(path)
    index = LexicalIndex()  # Empty derived index, accepted rules are still present.
    miss = owner.acquire(query(), index)
    assert miss.result.passages == ()
    assert prepare(owner, acquisitions=(miss,)).context.request.payload["instructions"] == "Use Python 3.14"
    index.rebuild(owner.records(query()), limits=LIMITS)
    for request in (query(), query("pinned", (discussions[0].source,)),
                    query("current", (discussions[0].source,))):
        acquired = owner.acquire(request, index)
        assert prepare(owner, acquisitions=(acquired,)).context.request.payload["instructions"] == "Use Python 3.14"
    decision = whole(record("project", "revoke", "1", "Revoke the Python requirement."))
    owner.governing.revoke("project", "python", expected_revision=2, decision=decision)
    acquired = owner.acquire(query(), index)
    result = owner.prepare(replace(BINDING, authority_revision=3), acquisitions=(acquired,),
                           current_input=whole(record("chat-2", "q", "1", "Now?")),
                           model="fixture-model", max_items=8, max_bytes=1000,
                           max_request_bytes=8000, max_candidates=8)
    assert result.context.request.payload["instructions"] == ""
    assert len(acquired.result.passages) == 2


def test_retrieving_the_superseded_rule_itself_keeps_it_in_evidence(saved):
    path, _ = saved
    owner = memory(path, ("project",))
    old = acquire(owner, query("pinned", (Source("project", "python", "0", "user"),),
                               scopes=("project",)))
    prepared = prepare(owner, acquisitions=(old,))
    assert prepared.context.request.payload["instructions"] == "Use Python 3.14"
    envelope = json.loads(prepared.context.request.payload["input"][0]["content"][0]["text"])
    assert envelope == {
        "kind": "evidence", "source": {"scope": "project", "key": "python", "revision": "0", "role": "user"},
        "start": 0, "end": 15, "text": "Use Python 3.13",
    }
    assert owner.governing.load("project").revision == 2


def test_current_revision_is_checked_again_after_initial_preparation(saved):
    path, _ = saved
    owner = memory(path)
    initial = prepare(owner)
    accept(GoverningStore(path), "3.15", 2)
    with pytest.raises(RevisionConflict) as caught:
        prepare(owner)
    assert (caught.value.expected, caught.value.actual) == (2, 3)
    assert initial.context.request.payload["instructions"] == "Use Python 3.14"


def test_explicit_scope_access_and_project_binding_are_independent(saved):
    path, _ = saved
    owner = memory(path)
    with pytest.raises(ScopeDeniedError):
        owner.acquire(query(scopes=("private",)), LexicalIndex())
    with pytest.raises(ScopeDeniedError):
        owner.acquire(query(scopes=("chat-1-copy",)), LexicalIndex())
    assert owner.acquire(query(scopes=()), LexicalIndex()).result.passages == ()
    # Similar scope names and identical questions confer no project binding.
    prepared = owner.prepare(ConversationBinding("project-copy", "chat-2", 0),
                             current_input=whole(record("chat-2", "q", "1", "Python?")),
                             model="fixture-model", max_items=2, max_bytes=100,
                             max_request_bytes=1000, max_candidates=0)
    assert prepared.context.request.payload["instructions"] == ""
    with pytest.raises(ValueError, match="bound session"):
        prepare(owner, recent=(whole(record("chat-1", "q", "1", "Other chat")),))
    foreign = acquire(memory(path, ("private",)), query(scopes=("private",)))
    with pytest.raises(ScopeDeniedError):
        prepare(owner, acquisitions=(foreign,))


def test_governing_budget_is_required_and_optional_evidence_is_omitted_whole(saved):
    path, discussions = saved
    owner = memory(path)
    acquired = acquire(owner, query("pinned", (discussions[0].source,)))
    for options in ({"max_items": 1}, {"max_bytes": 14},
                    {"max_tokens": 1, "tokenizer": len}, {"max_request_bytes": 1}):
        with pytest.raises(ValueError):
            prepare(owner, acquisitions=(acquired,), **options)
    prepared = prepare(owner, acquisitions=(acquired,), max_items=2)
    assert prepared.context.request.payload["instructions"] == "Use Python 3.14"
    assert prepared.context.plan.omitted[0].passage == whole(discussions[0])
    assert prepared.context.plan.omitted[0].reason == "item_limit"
    assert len(prepared.context.request.payload["input"]) == 1


def test_source_correction_requires_exact_pins_and_explicit_index_rebuild(saved):
    path, discussions = saved
    owner = memory(path)
    index = LexicalIndex()
    index.rebuild(owner.records(query()), limits=LIMITS)
    corrected = record("chat-1", "discussion", "r3", "Python 3.14 applies only to this project.")
    owner.archive.archive((corrected,))
    current_query = query("current", (corrected.source,))
    assert owner.acquire(current_query, index).result.passages == ()
    index.rebuild(owner.records(current_query), limits=LIMITS)
    assert owner.acquire(current_query, index).result.passages == (whole(corrected),)
    old = owner.acquire(query("pinned", (discussions[0].source,)), index)
    assert old.result.passages == (whole(discussions[0]),)
    with pytest.raises(StaleSourceError):
        owner.acquire(query("pinned", (replace(corrected.source, revision="missing"),)), index)
    assert prepare(owner, acquisitions=(old,)).context.request.payload["instructions"] == "Use Python 3.14"


def test_retrieval_failures_do_not_change_decisions_or_prepared_request(saved):
    path, _ = saved
    owner = memory(path)
    initial = prepare(owner)

    class BrokenIndex:
        def search(self, request):
            raise OSError("fixture index unavailable")

        def rebuild(self, records, *, limits):
            raise AssertionError("No automatic rebuild")

    with pytest.raises(OSError, match="fixture index unavailable"):
        owner.acquire(query(), BrokenIndex())
    assert prepare(owner).context.request.payload == initial.context.request.payload
    assert owner.governing.load("project").revision == 2


def test_archive_budgets_are_aggregate_across_explicit_scopes(saved):
    path, _ = saved
    owner = memory(path, ("chat-1", "project"))
    scopes = ("chat-1", "project")
    originals = owner.records(query(scopes=scopes))
    assert len(originals) == 4
    exact_bytes = sum(len(v.encode()) for r in originals for v in (
        r.source.scope, r.source.key, r.source.revision, r.source.role, r.text))
    exact = replace(LIMITS, max_records=4, max_archive_bytes=exact_bytes)
    assert owner.records(query(scopes=scopes, limits=exact)) == originals
    with pytest.raises(ValueError, match="max_records"):
        owner.records(query(scopes=scopes, limits=replace(exact, max_records=3)))
    with pytest.raises(ValueError, match="max_archive_bytes"):
        owner.records(query(scopes=scopes, limits=replace(exact, max_archive_bytes=exact_bytes - 1)))
    with pytest.raises(ValueError, match="max_candidates"):
        prepare(owner, acquisitions=(acquire(owner, query()),), max_candidates=0)
    with pytest.raises(ValueError, match="max_candidates"):
        prepare(owner, acquisitions=(acquire(owner, query()),), max_candidates=1)


def test_crash_reopen_keeps_rules_evidence_and_unknown_effect_without_replay(saved):
    path, discussions = saved
    consequence = path.parent / "published.txt"
    script = '''
import os, sys
from plaino.store import TurnStore
store = TurnStore(sys.argv[1])
store.create_session("chat-2")
store.begin_turn("chat-2", "interrupted", {"model": "fixture-model", "input": []})
store.record_attempt("interrupted", "effect-1", {
    "name": "publish", "call_id": "publish-1", "arguments": "{}"})
with open(sys.argv[2], "a", encoding="utf-8") as target:
    target.write("published\\n")
os._exit(23)
'''
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"))
    crashed = subprocess.run([sys.executable, "-B", "-c", script, str(path), str(consequence)],
                             env=env, capture_output=True, timeout=30)
    assert crashed.returncode == 23, crashed.stderr
    owner = memory(path)
    acquired = acquire(owner, query("pinned", (discussions[0].source,)))
    cache = ContextCache(max_entries=1, max_bytes=2000)
    key = ContextKey.from_passages("chat-2", instruction_revision="2",
                                   selected=acquired.result.passages)
    assert cache.put(key, (ContextItem("evidence", acquired.result.passages[0]),))
    cache.clear()
    assert cache.get(key) is None
    # Rebuild the derived index and acquire originals again after cache loss.
    acquired = acquire(owner, query("pinned", (discussions[0].source,)))
    prepared = prepare(owner, acquisitions=(acquired,))
    assert prepared.context.request.payload["instructions"] == "Use Python 3.14"
    assert consequence.read_text(encoding="utf-8") == "published\n"

    class NeverCalled:
        def create(self, payload):
            raise AssertionError("Unknown effects must not cause another request")

    with TurnStore(path) as store:
        before = store.events("chat-2")
        recovery = store.recover("chat-2")
        assert recovery[0]["effects"][0]["status"] == "unknown"
        with pytest.raises(TurnError) as caught:
            TurnRunner(NeverCalled(), store=store).run("chat-2", "Continue?", model="fixture-model",
                                                    instructions="Use Python 3.14")
        assert caught.value.code == "needs_reconciliation"
        assert store.events("chat-2") == before
        assert store.messages("chat-2") == []
    assert consequence.read_text(encoding="utf-8") == "published\n"


def test_installed_example_uses_public_modules_outside_checkout(tmp_path):
    root = Path(__file__).resolve().parents[1]

    def run(executable, *args):
        result = subprocess.run([str(executable), *map(str, args)], cwd=tmp_path,
                                capture_output=True, text=True, encoding="utf-8", timeout=120)
        assert result.returncode == 0, result.stdout + result.stderr
        return result.stdout

    wheels = tmp_path / "wheels"
    run(sys.executable, "-m", "pip", "wheel", "--no-index", "--no-deps",
        "--no-build-isolation", "--wheel-dir", wheels, root)
    wheel, = wheels.glob("*.whl")
    environment = tmp_path / "environment"
    venv.EnvBuilder(with_pip=False).create(environment)
    executable = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    run(sys.executable, "-m", "pip", "--python", executable, "install",
        "--no-index", "--no-deps", wheel)
    probe = '''
from pathlib import Path
import runpy, sys
import plaino.memory_context
assert Path(plaino.memory_context.__file__).is_relative_to(sys.prefix)
runpy.run_path(sys.argv[1], run_name="__main__")
'''
    observed = json.loads(run(executable, "-I", "-B", "-c", probe,
                              root / "examples/cross_session_memory.py"))
    assert observed["status"] == "completed"
    assert observed["authority_revision"] == 2
    assert observed["request"]["instructions"] == "Use Python 3.14"
    assert len(observed["request"]["input"]) == 2
    evidence = json.loads(observed["request"]["input"][0]["content"][0]["text"])
    assert evidence == {
        "kind": "evidence", "source": {"scope": "chat-1", "key": "discussion", "revision": "0", "role": "user"},
        "start": 0, "end": 41, "text": "We discussed Python 3.13 for the project.",
    }
    assert observed["historical_source"] == evidence["source"]
