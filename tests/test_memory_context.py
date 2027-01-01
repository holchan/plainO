"""Public memory composition, real SQLite/restart and fixture wire evidence."""

from contextlib import closing, contextmanager
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import threading
import venv

import pytest

from plaino.authority import propose
from plaino.cancellation import CancellationRequested, CancellationToken
from plaino.context import ContextItem, Record, Source, select
from plaino.context_cache import ContextCache, ContextKey
from plaino.context_selection import MissingSourceError, StaleSourceError
from plaino.conversation_context import ConversationBinding
from plaino.evidence_store import EvidenceStore, ScopeDeniedError, SourceConflictError
from plaino.governing_state import GoverningStore, RevisionConflict
from plaino.memory_context import EvidenceAcquisition, MemoryContext, select_published_messages
from plaino.responses import ResponsesClient
from plaino.retrieval import Candidate, LexicalIndex, RetrievalLimits, RetrievalQuery
from plaino.session import TurnError, TurnRunner
from plaino.store import TurnStore
from plaino.streaming_turn import compose_streamed_turn
from test_cli import KEY, installed_cli, provider, sse_reply, sse_wire, stream_events


LIMITS = RetrievalLimits(20, 5000, 10, 4, 1000)
BINDING = ConversationBinding("project", "chat-2", 2)


def record(scope, key, revision, text, role="user"):
    return Record(Source(scope, key, revision, role), text)


def whole(value):
    return select(value, start=0, end=len(value.text))


def archived_receipt(text):
    return record("old", "message:12", hashlib.sha256(text.encode()).hexdigest(), text, "assistant")


@pytest.fixture
def publication():
    return archived_receipt(json.dumps({
        "schema": "plaino.session.turn/1",
        "messages": [{"role": "user", "content": " e\u0301\r\n"},
                     {"role": "assistant", "content": "\U0001f680\n"},
                     {"role": "assistant", "content": "\U0001f680\n"}],
        "responses": [{"output_text": "not a message"}], "stream": {"preview": "ignore"},
    }, ensure_ascii=False))


def project(receipt, **options):
    limits = dict(indexes=(0,), max_messages=3, max_receipt_bytes=4096, max_selected_bytes=100)
    return select_published_messages(receipt, **{**limits, **options})


def test_published_pins_preserve_decoded_speakers_positions_and_parent(publication):
    size = len(publication.text.encode())
    answer, prompt, repeated = project(publication, indexes=(2, 0, 1), max_receipt_bytes=size,
                                       max_selected_bytes=16)
    prefix = f"published/1:message:12:{publication.source.revision}:"
    assert prompt == record("old", prefix + "0", hashlib.sha256(b" e\xcc\x81\r\n").hexdigest(),
                            " e\u0301\r\n")
    assert answer == record("old", prefix + "2", hashlib.sha256(b"\xf0\x9f\x9a\x80\n").hexdigest(),
                            "\U0001f680\n", "assistant")
    assert repeated == replace(answer, source=replace(answer.source, key=prefix + "1"))
    assert project(publication, indexes=(), max_messages=0, max_selected_bytes=0) == ()
    revised, = project(archived_receipt(publication.text + " "))
    assert revised.source.revision == prompt.source.revision and revised.source.key != prompt.source.key
    with pytest.raises(ValueError, match="max_receipt_bytes"):
        project(publication, max_receipt_bytes=size - 1)
    with pytest.raises(ValueError, match="max_selected_bytes"):
        project(publication, indexes=(2, 0, 1), max_selected_bytes=15)


def test_selection_rejects_bad_pins_indexes_and_allowances(publication):
    source = publication.source
    for change in ({"role": "user"}, {"revision": source.revision.upper()},
                   {"key": "message:0"}, {"key": "message:01"}, {"key": "message:1\u0661"}):
        with pytest.raises(ValueError):
            project(replace(publication, source=replace(source, **change)))
    with pytest.raises(TypeError):
        project(publication, indexes=[0])
    for indexes in ((0, 0), (-1,), (True,), (0.0,), (0, 3), (0, 1, 2, 3)):
        with pytest.raises(ValueError):
            project(publication, indexes=indexes)
    with pytest.raises(ValueError, match="max_messages"):
        project(publication, indexes=(1, 0), max_messages=1)
    for option in ("max_messages", "max_receipt_bytes", "max_selected_bytes"):
        for invalid in (True, -1, 4096.0, float("inf")):
            with pytest.raises(ValueError, match=option):
                project(publication, **{option: invalid})


@pytest.mark.parametrize("text", [
    "ordinary text", '{"schema":"plaino.session.turn/1",',
    '{"schema":"other","messages":[{"role":"user","content":"no"}]}',
    '{"schema":"plaino.session.turn/1","messages":[{"role":"user","content":"ok"}],'
    '"schema":"plaino.session.turn/1"}',
    '{"schema":"plaino.session.turn/1","messages":[{"role":"user","content":"ok"},'
    '{"role":"tool","content":"no"}]}',
    '{"schema":"plaino.session.turn/1","messages":[{"role":"user","content":"ok"}],'
    '"stream":{"items":[{"a":1,"\\u0061":2}]}}',
    '{"schema":"plaino.session.turn/1","messages":[{"role":"user","content":"ok"}],'
    '"extra":[1e999]}',
])
def test_no_text_fallback_or_partial_selection_from_invalid_publication(text):
    for indexes in ((0,), ()):
        with pytest.raises(ValueError):
            project(archived_receipt(text), indexes=indexes)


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


class ObservedArchive(EvidenceStore):
    """Observe public calls while retaining real SQLite reads and validation."""

    def __init__(self, path, *, allowed_scopes):
        super().__init__(path, allowed_scopes=allowed_scopes)
        self.calls = []

    def get(self, source):
        self.calls.append(("get", source))
        return super().get(source)

    def records(self, scope, **limits):
        self.calls.append(("records", scope))
        return super().records(scope, **limits)


class ClaimProvider:
    def __init__(self, *claims):
        self.claims = claims
        self.queries = []

    def search(self, request):
        self.queries.append(request)
        return self.claims

    def rebuild(self, records, *, limits):
        raise AssertionError("No implicit index rebuild")


def claim(original, start=0, end=None):
    return Candidate(original.source, start, len(original.text) if end is None else end,
                     hashlib.sha256(original.text.encode("utf-8")).hexdigest(), 1)


class ObservedGoverning(GoverningStore):
    def __init__(self, path):
        super().__init__(path)
        self.loads = []

    def load(self, scope):
        self.loads.append(scope)
        return super().load(scope)


@pytest.fixture
def cancellation_saved(tmp_path):
    path = tmp_path / "cancellation.sqlite"
    governing = GoverningStore(path)
    accept(governing, "3.13", 0)
    accept(governing, "3.14", 1)
    originals = (
        record("chat-1", "discussion", "r1", "Use Python 3.13", "assistant"),
        record("chat-1", "discussion", "r2", "Use Python 3.14"),
        record("chat-older", "discussion", "r1", "Earlier Python discussion."),
    )
    scopes = ("chat-1", "chat-older")
    EvidenceStore(path, allowed_scopes=scopes).archive(originals)
    owner = MemoryContext(ObservedGoverning(path), ObservedArchive(path, allowed_scopes=scopes))
    assert owner.archive.calls == []
    assert owner.governing.loads == []
    return path, originals, owner


def assert_memory_stop(error):
    assert error.value.reason == "Stop history acquisition"
    assert error.value.turn_id == "memory-stop"


def assert_originals_and_rules(path, originals):
    reopened = EvidenceStore(path, allowed_scopes=("chat-1", "chat-older"))
    assert tuple(reopened.get(original.source) for original in originals) == originals
    authority = GoverningStore(path).load("project")
    assert authority.revision == 2
    assert prepare(memory(path)).context.request.payload["instructions"] == "Use Python 3.14"


@pytest.mark.parametrize("method", ["records", "acquire", "acquire_pinned"])
def test_pre_cancelled_acquisition_preserves_token_and_all_store_facts(cancellation_saved, method):
    path, originals, owner = cancellation_saved
    request = query("pinned", (originals[0].source,))
    provider = ClaimProvider(claim(originals[0]))
    args = (request,) if method == "records" else (request, provider)
    initial = prepare(owner)
    initial_payload = json.dumps(initial.context.request.payload)
    owner.governing.loads.clear()
    results = []
    for observed_stop in (False, True):
        token = CancellationToken(turn_id="memory-stop")
        token.request("Stop history acquisition")
        if observed_stop:
            token.mark_stopped()
            token.mark_unknown()
            token.close()
        before = token.snapshot()
        with pytest.raises(CancellationRequested) as error:
            results.append(getattr(owner, method)(*args, cancellation=token))
        assert_memory_stop(error)
        assert token.snapshot() == before
    assert results == []
    assert owner.archive.calls == []
    assert owner.governing.loads == []
    assert provider.queries == []
    fresh = CancellationToken()
    result = getattr(owner, method)(*args, cancellation=fresh)
    assert result == getattr(owner, method)(*args)  # Default results/accounting/order.
    assert not fresh.snapshot().requested
    acquired = owner.acquire_pinned(request, provider, cancellation=CancellationToken())
    prepared = prepare(owner, acquisitions=(acquired,))
    assert prepared.context.request.payload["instructions"] == "Use Python 3.14"
    assert acquired.result.passages == (whole(originals[0]),)
    provenance = prepared.context.request.provenance[1]
    assert provenance.source == Source("chat-1", "discussion", "r1", "assistant")
    assert (provenance.start, provenance.end) == (0, 15)
    assert json.dumps(initial.context.request.payload) == initial_payload
    assert initial.acquisitions == ()
    assert token.snapshot() == before
    assert_originals_and_rules(path, originals)


def test_cancellation_is_keyword_only_and_validated_before_iterators(cancellation_saved):
    _, originals, owner = cancellation_saved

    armed = False

    class GuardedQuery(RetrievalQuery):
        def __getattribute__(self, name):
            if armed and name in ("allowed_scopes", "pins"):
                raise AssertionError("No query iteration before cancellation validation")
            return super().__getattribute__(name)

    request = GuardedQuery("Python", ("chat-1",), "pinned", LIMITS, (originals[0].source,))
    armed = True
    provider = ClaimProvider(claim(originals[0]))

    class DuckToken:
        def checkpoint(self):
            raise AssertionError("Only real tokens may be observed")

    for method in (owner.records, owner.acquire, owner.acquire_pinned):
        args = (request,) if method == owner.records else (request, provider)
        for invalid in (False, object(), DuckToken()):
            with pytest.raises(TypeError, match="CancellationToken or None"):
                method(*args, cancellation=invalid)
        with pytest.raises(TypeError):
            method(*args, CancellationToken())
    assert owner.archive.calls == []
    assert owner.governing.loads == []
    assert provider.queries == []


@pytest.mark.parametrize("method", ["records", "acquire"])
def test_stop_after_scope_read_prevents_next_scope_and_completed_prefix(cancellation_saved, method):
    path, originals, owner = cancellation_saved
    token = CancellationToken(turn_id="memory-stop")

    class StoppingArchive(ObservedArchive):
        def records(self, scope, **limits):
            batch = super().records(scope, **limits)
            token.request("Stop history acquisition")
            return batch

    owner = MemoryContext(owner.governing, StoppingArchive(
        path, allowed_scopes=("chat-1", "chat-older")))
    provider = ClaimProvider(claim(originals[0]))
    request = query(scopes=("chat-1", "chat-older"))
    args = (request,) if method == "records" else (request, provider)
    results = []
    with pytest.raises(CancellationRequested) as error:
        results.append(getattr(owner, method)(*args, cancellation=token))
    assert_memory_stop(error)
    assert owner.archive.calls == [("records", "chat-1")]
    assert provider.queries == []
    assert results == []
    assert not token.snapshot().stopped
    snapshot = token.snapshot()
    result = getattr(owner, method)(*args, cancellation=CancellationToken())
    if method == "records":
        assert result == originals
    else:
        assert result.result.passages == (whole(originals[0]),)
    assert owner.archive.calls == [("records", "chat-1"),
                                   ("records", "chat-1"), ("records", "chat-older")]
    assert token.snapshot() == snapshot
    assert_originals_and_rules(path, originals)


def test_stop_after_exact_get_prevents_second_pin_and_retrieval(cancellation_saved):
    path, originals, owner = cancellation_saved
    token = CancellationToken(turn_id="memory-stop")

    class StoppingArchive(ObservedArchive):
        def get(self, source):
            original = super().get(source)
            token.request("Stop history acquisition")
            return original

    owner = MemoryContext(owner.governing, StoppingArchive(
        path, allowed_scopes=("chat-1", "chat-older")))
    request = query("pinned", (originals[0].source, originals[2].source),
                    scopes=("chat-1", "chat-older"))
    provider = ClaimProvider(*(claim(original) for original in originals))
    receipts = []
    with pytest.raises(CancellationRequested) as error:
        receipts.append(owner.acquire_pinned(request, provider, cancellation=token))
    assert_memory_stop(error)
    assert receipts == []
    assert owner.archive.calls == [("get", originals[0].source)]
    assert provider.queries == []
    snapshot = token.snapshot()
    acquired = owner.acquire_pinned(request, provider, cancellation=CancellationToken())
    assert set(acquired.result.passages) == {whole(originals[0]), whole(originals[2])}
    assert owner.archive.calls == [("get", originals[0].source),
                                   ("get", originals[0].source), ("get", originals[2].source)]
    assert provider.queries == [request]
    assert token.snapshot() == snapshot
    assert_originals_and_rules(path, originals)


@pytest.mark.parametrize("last_record", [False, True])
def test_stop_during_local_accounting_prevents_more_accounting_or_return(cancellation_saved, last_record):
    path, originals, owner = cancellation_saved
    token = CancellationToken(turn_id="memory-stop")
    encodings = []

    class ObservedText(str):
        def encode(self, *args, **kwargs):
            encodings.append(str(self))
            token.request("Stop history acquisition")
            return super().encode(*args, **kwargs)

    class AccountingArchive(ObservedArchive):
        def records(self, scope, **limits):
            batch = super().records(scope, **limits)
            # Instrument only local accounting after the real SQLite read.
            return tuple(replace(original, text=ObservedText(original.text)) for original in batch)

    scope = "chat-older" if last_record else "chat-1"
    owner = MemoryContext(owner.governing, AccountingArchive(path, allowed_scopes=(scope,)))
    provider = ClaimProvider()
    with pytest.raises(CancellationRequested) as error:
        owner.acquire(query(scopes=(scope,)), provider, cancellation=token)
    assert_memory_stop(error)
    assert encodings == [originals[2 if last_record else 0].text]
    assert provider.queries == []


def save_unknown_effect(path):
    with TurnStore(path) as store:
        store.create_session("chat-2")
        store.begin_turn("chat-2", "unsettled", {"model": "fixture-model", "input": []})
        store.record_attempt("unsettled", "effect-1", {
            "name": "publish", "call_id": "publish-1", "arguments": "{}"})
        assert store.recover("chat-2")[0]["effects"][0]["status"] == "unknown"
        return store.events("chat-2")


@pytest.mark.parametrize("method", ["acquire", "acquire_pinned"])
def test_stop_in_synchronous_provider_rejects_receipt_without_replaying_effect(cancellation_saved, method):
    path, originals, owner = cancellation_saved
    token = CancellationToken(turn_id="memory-stop")
    before = save_unknown_effect(path)
    consequence = path.parent / "provider-observation.txt"

    class StoppingProvider(ClaimProvider):
        def search(self, request):
            with consequence.open("a", encoding="utf-8") as target:
                target.write("searched\n")
            token.request("Stop history acquisition")
            token.mark_unknown()
            return super().search(request)

    provider = StoppingProvider(claim(originals[0]))
    request = query("pinned", (originals[0].source,))
    initial = prepare(owner)
    receipts = []
    with pytest.raises(CancellationRequested) as error:
        receipts.append(getattr(owner, method)(request, provider, cancellation=token))
    assert_memory_stop(error)
    assert receipts == []
    assert provider.queries == [request]
    assert consequence.read_text(encoding="utf-8") == "searched\n"
    snapshot = token.snapshot()
    assert snapshot.external_outcome_unknown
    assert not snapshot.stopped and not snapshot.closed
    acquired = getattr(owner, method)(request, ClaimProvider(claim(originals[0])),
                                      cancellation=CancellationToken())
    assert acquired.result.passages == (whole(originals[0]),)
    assert prepare(owner) == initial
    assert token.snapshot() == snapshot
    with TurnStore(path) as store:
        assert store.events("chat-2") == before
        assert store.recover("chat-2")[0]["effects"][0]["status"] == "unknown"
    assert consequence.read_text(encoding="utf-8") == "searched\n"
    assert_originals_and_rules(path, originals)


@pytest.mark.parametrize("method", ["acquire", "acquire_pinned"])
@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_stop_on_first_candidate_closes_reader_and_preserves_history(
    cancellation_saved, method, cleanup_fails,
):
    path, originals, owner = cancellation_saved
    before = save_unknown_effect(path)
    initial = prepare(owner)
    payload = json.dumps(initial.context.request.payload)
    source = Source("chat-1", "discussion", "r1", "assistant")
    request = query("pinned", (source,))
    token = CancellationToken(turn_id="memory-stop")
    cleanup = OSError("candidate close failed")
    rows = path.parent / "candidates.txt"
    rows.write_text("Use Python 3.13\n" * 3, encoding="utf-8")

    class Reader:
        pulls = closes = 0

        def __iter__(self):
            return self

        def __next__(self):
            self.pulls += 1
            candidate = claim(Record(source, next(handle).rstrip("\n")))
            token.request("Stop history acquisition")
            return candidate

        def close(self):
            self.closes += 1
            handle.close()
            if cleanup_fails:
                raise cleanup

    class Provider:
        def search(self, query):
            searches.append(query)
            return reader

    reader = Reader()
    searches = []
    receipts = []
    with rows.open(encoding="utf-8") as handle:
        with pytest.raises(CancellationRequested) as error:
            receipts.append(getattr(owner, method)(request, Provider(), cancellation=token))
        assert handle.closed
        assert (reader.pulls, reader.closes) == (1, 1)
    assert_memory_stop(error)
    assert error.value.__cause__ is (cleanup if cleanup_fails else None)
    assert receipts == [] and searches == [request]
    expected_read = ("get", source) if method == "acquire_pinned" else ("records", "chat-1")
    assert owner.archive.calls == [expected_read]
    assert_originals_and_rules(path, originals)
    reopened = memory(path)
    assert prepare(reopened) == initial
    assert json.dumps(initial.context.request.payload) == payload
    fresh = ClaimProvider(claim(originals[0]))
    acquired = getattr(reopened, method)(request, fresh, cancellation=CancellationToken())
    assert fresh.queries == [request]
    passage, = acquired.result.passages
    assert (passage.source, passage.start, passage.end, passage.text) == (
        source, 0, 15, "Use Python 3.13")
    prepared = prepare(reopened, acquisitions=(acquired,))
    assert prepared.context.request.payload["instructions"] == "Use Python 3.14"
    with TurnStore(path) as store:
        assert store.events("chat-2") == before
        assert store.recover("chat-2")[0]["effects"][0]["status"] == "unknown"


@pytest.mark.parametrize("method", ["acquire", "acquire_pinned"])
def test_stop_during_original_validation_prevents_search(cancellation_saved, method):
    path, originals, owner = cancellation_saved
    token = CancellationToken(turn_id="memory-stop")
    chunks = []

    class ObservedText(str):
        def __getitem__(self, key):
            chunk = super().__getitem__(key)
            chunks.append(chunk)
            token.request("Stop history acquisition")
            return chunk

    class Archive(ObservedArchive):
        def get(self, source):
            original = super().get(source)
            return replace(original, text=ObservedText(original.text))

        def records(self, scope, **limits):
            return tuple(replace(original, text=ObservedText(original.text))
                         for original in super().records(scope, **limits))

    owner = MemoryContext(owner.governing, Archive(path, allowed_scopes=("chat-1",)))
    request = query("pinned", (originals[0].source,))
    provider = ClaimProvider()
    receipts = []
    with pytest.raises(CancellationRequested) as error:
        receipts.append(getattr(owner, method)(request, provider, cancellation=token))
    assert_memory_stop(error)
    assert chunks == ["Use Python 3.13"]
    assert provider.queries == [] and receipts == []


@pytest.fixture
def selected_saved(tmp_path):
    path = tmp_path / "selected.sqlite"
    governing = GoverningStore(path)
    accept(governing, "3.13", 0)
    accept(governing, "3.14", 1)
    old = record("chat-1", "discussion", "r1",
                 "Préface 🙂\n\nUse Python 3.13\n\nRetired decision.", "assistant")
    corrected = record("chat-1", "discussion", "r2", "Use Python 3.14")
    unrelated = record("chat-1", "unrelated", "r1", "Other history. " * 1000)
    EvidenceStore(path, allowed_scopes=("chat-1",)).archive((old, corrected, unrelated))
    # Reopen both owners; acquisition must not enumerate the oversized scope.
    archive = ObservedArchive(path, allowed_scopes=("chat-1",))
    owner = MemoryContext(GoverningStore(path), archive)
    return owner, old, corrected, unrelated


def test_selective_reopen_prepares_literal_old_evidence_under_current_rules(selected_saved):
    owner, old, corrected, unrelated = selected_saved
    limits = replace(LIMITS, max_records=1, max_archive_bytes=76)
    request = query("pinned", (old.source,), limits=limits)
    provider = ClaimProvider(claim(old, 11, 26), claim(corrected), claim(unrelated))
    acquired = owner.acquire_pinned(request, provider)
    prepared = prepare(owner, acquisitions=(acquired,))
    assert owner.archive.calls == [("get", Source("chat-1", "discussion", "r1", "assistant"))]
    assert provider.queries == [request]
    assert acquired.query == request
    assert acquired.result.metrics.filtered_candidates == 2
    assert acquired.result.metrics.context_bytes == 15
    assert acquired.result.passages[0].text == "Use Python 3.13"
    assert prepared.context.request.payload == {
        "model": "fixture-model", "instructions": "Use Python 3.14",
        "input": [
            {"role": "user", "content": [{"type": "input_text", "text":
                '{"kind":"evidence","source":{"scope":"chat-1","key":"discussion",'
                '"revision":"r1","role":"assistant"},"start":11,"end":26,'
                '"text":"Use Python 3.13"}'}]},
            {"role": "user", "content": [{"type": "input_text", "text": "What applies?"}]},
        ],
    }
    provenance = prepared.context.request.provenance[1]
    assert provenance.source == Source("chat-1", "discussion", "r1", "assistant")
    assert (provenance.start, provenance.end) == (11, 26)
    assert prepared.context.binding == BINDING
    assert prepared.context.origins == ("governing", "selected", "current_input")
    assert owner.governing.load("project").revision == 2
    # Legacy acquire still accounts for the entire allowed scope.
    with pytest.raises(ValueError, match="max_records"):
        owner.acquire(request, provider)
    assert provider.queries == [request]


@pytest.fixture
def verification_receipt(tmp_path):
    path = tmp_path / "receiving.sqlite"
    governing = GoverningStore(path)
    accept(governing, "3.13", 0)
    accept(governing, "3.14", 1)
    old = record("chat-1", "discussion", "r1", "Use Python 3.13 then Python 3.13.")
    archive = ObservedArchive(path, allowed_scopes=("chat-1",))
    archive.archive((old,))
    owner = MemoryContext(governing, archive)
    size = sum(len(value.encode()) for value in ("chat-1", "discussion", "r1", "user", old.text))
    request = query("pinned", (old.source,), limits=RetrievalLimits(1, size, 2, 2, 11))
    acquired = owner.acquire_pinned(request, ClaimProvider(claim(old, 4, 15)))
    archive.calls.clear()
    return owner, old, acquired


def test_detached_acquisition_recheck_uses_selected_archive_and_query_budgets(verification_receipt, tmp_path):
    owner, old, acquired = verification_receipt
    initial = prepare(owner, acquisitions=(acquired,))
    assert owner.archive.calls == []
    assert prepare(owner, acquisitions=(acquired,), verify_acquisitions=True) == initial
    assert owner.archive.calls == [("get", old.source)]
    for suffix, changed, error in (("text", replace(old, text=old.text.replace("3.13", "3.12")), StaleSourceError),
                                   ("suffix", replace(old, text=old.text[:-1] + "!"), StaleSourceError),
                                   ("missing", None, MissingSourceError),
                                   ("role", replace(old, source=replace(old.source, role="assistant")), SourceConflictError)):
        receiving = ObservedArchive(tmp_path / (suffix + ".sqlite"), allowed_scopes=("chat-1",))
        if changed is not None:
            receiving.archive((changed,))
        other = MemoryContext(owner.governing, receiving)
        assert prepare(other, acquisitions=(acquired,)) == initial
        assert receiving.calls == []
        with pytest.raises(error):
            prepare(other, acquisitions=(acquired,), verify_acquisitions=True, max_items=2)
        assert receiving.calls == [("get", old.source)]
        assert prepare(owner, acquisitions=(acquired,)) == initial
    for name, value, reads in (("max_archive_bytes", acquired.query.limits.max_archive_bytes - 1, 1),
                                ("max_context_bytes", 10, 1), ("max_records", 0, 0),
                                ("max_candidates", 0, 0), ("max_results", 0, 0)):
        owner.archive.calls.clear()
        request = replace(acquired.query, limits=replace(acquired.query.limits, **{name: value}))
        with pytest.raises(ValueError):
            prepare(owner, acquisitions=(replace(acquired, query=request),), verify_acquisitions=True)
        assert len(owner.archive.calls) == reads
    for invalid in (1, "yes", None):
        with pytest.raises(TypeError, match="verify_acquisitions"):
            prepare(owner, verify_acquisitions=invalid)
    owner.archive.calls.clear()
    accept(owner.governing, "3.15", 2)
    with pytest.raises(RevisionConflict):
        prepare(owner, acquisitions=(acquired,), verify_acquisitions=True)
    assert owner.archive.calls == []


class Folded(str):
    def __eq__(self, other):
        return isinstance(other, str) and str.casefold(self) == str.casefold(other)

    def __hash__(self):
        return hash(str.casefold(self))


@pytest.mark.parametrize("conflict", ["scope", "allowlist", "policy", "pin-scope", "pin-key",
                                    "pin-revision", "pin-role", "role", "missing-pin"])
def test_verification_policy_uses_literal_identities_before_reads(verification_receipt, conflict, tmp_path):
    owner, old, acquired = verification_receipt
    request = acquired.query
    if conflict == "scope":
        request = replace(request, allowed_scopes=(Folded("CHAT-1"),))
    elif conflict == "allowlist":
        class DeniedArchive(ObservedArchive):
            @property
            def allowed_scopes(self):
                return frozenset((Folded("CHAT-1"),))
        owner = MemoryContext(owner.governing, DeniedArchive(tmp_path / "denied.sqlite", allowed_scopes=()))
    elif conflict == "policy":
        request = replace(request, revision_policy=Folded("PINNED"))
    elif conflict.startswith("pin-"):
        field = conflict.removeprefix("pin-")
        request = replace(request, revision_policy="current",
                          pins=(replace(old.source, **{field: Folded(getattr(old.source, field).upper())}),))
    elif conflict == "role":
        request = replace(request, allowed_roles=(Folded("USER"),))
    else:
        request = replace(request, pins=())
    with pytest.raises((ValueError, ScopeDeniedError)):
        prepare(owner, acquisitions=(replace(acquired, query=request),), verify_acquisitions=True)
    assert owner.archive.calls == []


@pytest.mark.parametrize("field", ["scope", "key", "revision", "role", "text"])
def test_verification_compares_literal_passage_fields(verification_receipt, field):
    owner, old, acquired = verification_receipt
    hit, = acquired.result.hits
    if field == "text":
        letter = record("chat-1", "letter", "r1", "K")
        owner.archive.archive((letter,))
        request = query("pinned", (letter.source,), limits=replace(LIMITS, max_context_bytes=1))
        acquired = owner.acquire_pinned(request, ClaimProvider(claim(letter)))
        hit, = acquired.result.hits
        passage = replace(hit.passage, text=Folded("\u212a"))
    else:
        passage = replace(hit.passage, source=replace(hit.passage.source,
                          **{field: Folded(getattr(hit.passage.source, field).upper())}))
    forged = replace(acquired, result=replace(acquired.result, hits=(replace(hit, passage=passage),)))
    owner.archive.calls.clear()
    with pytest.raises(ScopeDeniedError if field == "scope" else ValueError):
        prepare(owner, acquisitions=(forged,), verify_acquisitions=True)
    assert len(owner.archive.calls) == (1 if field == "text" else 0)


def test_verification_reads_distinct_sources_and_plans_from_one_snapshot(verification_receipt):
    owner, old, acquired = verification_receipt
    hit, = acquired.result.hits
    repeated = replace(acquired, query=replace(acquired.query,
                       limits=replace(acquired.query.limits, max_context_bytes=22)),
                       result=replace(acquired.result, hits=(hit, hit)))
    prepare(owner, acquisitions=(repeated,), verify_acquisitions=True)
    assert owner.archive.calls == [("get", old.source)]
    with pytest.raises(ValueError, match="max_selected_bytes"):
        prepare(owner, acquisitions=(replace(repeated, query=acquired.query),), verify_acquisitions=True)

    class ChangingHit:
        sha256 = hit.sha256
        reads = 0

        @property
        def passage(self):
            self.reads += 1
            return hit.passage if self.reads == 1 else replace(hit.passage, text="Python 9.99")

    changing = ChangingHit()
    receipt = replace(acquired, result=replace(acquired.result, hits=(changing,)))
    prepared = prepare(owner, acquisitions=(receipt,), verify_acquisitions=True)
    assert changing.reads == 1
    envelope = json.loads(prepared.context.request.payload["input"][0]["content"][0]["text"])
    assert envelope["text"] == "Python 3.13" and envelope["source"]["role"] == "user"


def test_verification_aggregates_distinct_originals_before_optional_omission(verification_receipt):
    owner, old, acquired = verification_receipt
    second = replace(old, source=replace(old.source, key="discussion-2"))
    owner.archive.archive((second,))
    size = acquired.query.limits.max_archive_bytes * 2 + 2
    request = replace(acquired.query, pins=(old.source, second.source),
                      limits=RetrievalLimits(2, size, 2, 2, 22))
    receipt = owner.acquire_pinned(request, ClaimProvider(claim(old, 4, 15), claim(second, 4, 15)))
    owner.archive.calls.clear()
    prepared = prepare(owner, acquisitions=(receipt,), verify_acquisitions=True, max_items=2)
    assert owner.archive.calls == [("get", old.source), ("get", second.source)]
    assert len(prepared.context.plan.omitted) == 2
    for change, expected_reads in (({"max_archive_bytes": size - 1}, 2), ({"max_records": 1}, 0)):
        owner.archive.calls.clear()
        short = replace(receipt, query=replace(request, limits=replace(request.limits, **change)))
        with pytest.raises(ValueError):
            prepare(owner, acquisitions=(short,), verify_acquisitions=True, max_items=2)
        assert len(owner.archive.calls) == expected_reads
    owner.archive.calls.clear()
    with pytest.raises(ValueError, match="max_candidates"):
        prepare(owner, acquisitions=(receipt,), verify_acquisitions=True, max_candidates=1)
    assert owner.archive.calls == []


def test_selective_empty_pins_read_nothing_and_filter_provider_claims(selected_saved):
    owner, old, _, _ = selected_saved
    provider = ClaimProvider(claim(old))
    for policy in ("pinned", "current"):
        request = query(policy, limits=replace(LIMITS, max_records=0, max_archive_bytes=0))
        acquired = owner.acquire_pinned(request, provider)
        assert acquired.result.passages == ()
        assert acquired.result.metrics.filtered_candidates == 1
    assert owner.archive.calls == []


def test_selective_admission_rejects_policy_scopes_and_count_before_reads(selected_saved):
    owner, old, corrected, _ = selected_saved
    provider = ClaimProvider(claim(old))
    receipts = []
    requests = (
        (query(), ValueError, "pinned or current"),
        (query("pinned", (old.source,), scopes=("chat-1", "private")),
         ScopeDeniedError, "scope"),
        (query("pinned", (old.source, corrected.source),
               limits=replace(LIMITS, max_records=1)), ValueError, "max_records"),
    )
    initial = prepare(owner)
    for request, error, message in requests:
        with pytest.raises(error, match=message):
            receipts.append(owner.acquire_pinned(request, provider))
    with pytest.raises(TypeError, match="RetrievalQuery"):
        owner.acquire_pinned(None, provider)
    assert receipts == []
    assert owner.archive.calls == []
    assert provider.queries == []
    assert prepare(owner) == initial
    receipts.append(owner.acquire_pinned(query("pinned", (old.source,)), provider))
    assert len(receipts) == 1
    assert owner.archive.calls == [("get", old.source)]


@pytest.mark.parametrize(("change", "error"), [
    ({"revision": "missing"}, StaleSourceError),
    ({"key": "missing"}, MissingSourceError),
    ({"role": "user"}, SourceConflictError),
])
def test_selective_lookup_failure_never_substitutes_or_searches(selected_saved, change, error):
    owner, old, _, _ = selected_saved
    provider = ClaimProvider(claim(old))
    pin = replace(old.source, **change)
    receipts = []
    initial = prepare(owner)
    with pytest.raises(error):
        receipts.append(owner.acquire_pinned(query("pinned", (pin,)), provider))
    assert receipts == []
    assert provider.queries == []
    assert owner.archive.calls == [("get", pin)]
    assert prepare(owner) == initial
    acquired = owner.acquire_pinned(query("pinned", (old.source,)), provider)
    assert acquired.result.passages == (whole(old),)
    assert owner.archive.calls == [("get", pin), ("get", old.source)]
    assert owner.governing.load("project").revision == 2


def test_selective_bytes_include_all_five_utf8_fields_and_stop_after_overflow(selected_saved):
    owner, old, corrected, unrelated = selected_saved
    # Independent literal sizes: old = 6 + 10 + 2 + 9 + 49 = 76 UTF-8 bytes;
    # corrected = 6 + 10 + 2 + 4 + 15 = 37. Both revisions count separately.
    provider = ClaimProvider(claim(old), claim(corrected))
    pins = (corrected.source, old.source, unrelated.source)
    limits = replace(LIMITS, max_records=3, max_archive_bytes=112)
    initial = prepare(owner)
    receipts = []
    with pytest.raises(ValueError, match="max_archive_bytes"):
        receipts.append(owner.acquire_pinned(query("pinned", pins, limits=limits), provider))
    assert receipts == []
    assert owner.archive.calls == [("get", corrected.source), ("get", old.source)]
    assert provider.queries == []
    assert prepare(owner) == initial
    exact = replace(limits, max_records=2, max_archive_bytes=113)
    request = query("pinned", pins[:2], limits=exact)
    acquired = owner.acquire_pinned(request, provider)
    assert set(acquired.result.passages) == {whole(old), whole(corrected)}
    assert owner.archive.calls[2:] == [("get", corrected.source), ("get", old.source)]
    assert provider.queries == [request]
    assert owner.governing.load("project").revision == 2


def test_selective_current_pins_are_explicit_and_index_claims_remain_validated(selected_saved):
    owner, old, corrected, _ = selected_saved
    provider = ClaimProvider(claim(old), replace(claim(corrected), sha256="0" * 64),
                             replace(claim(corrected), end=100), claim(corrected))
    request = query("current", (corrected.source,),
                    limits=replace(LIMITS, max_records=1, max_archive_bytes=37))
    acquired = owner.acquire_pinned(request, provider)
    assert acquired.result.passages == (whole(corrected),)
    assert acquired.result.metrics.filtered_candidates == 1
    assert acquired.result.metrics.stale_candidates == 2
    assert owner.archive.calls == [("get", corrected.source)]
    # An empty derived index stays empty; selecting originals does not rebuild it.
    miss = owner.acquire_pinned(request, LexicalIndex())
    assert miss.result.passages == ()
    # A caller may deliberately declare an old pin current; labels infer nothing.
    historical = owner.acquire_pinned(query("current", (old.source,)), ClaimProvider(claim(old)))
    assert historical.result.passages == (whole(old),)
    assert prepare(owner, acquisitions=(historical,)).context.request.payload["instructions"] == "Use Python 3.14"


def test_selective_gets_can_observe_an_append_between_pins(selected_saved, tmp_path):
    owner, old, _, _ = selected_saved
    path = tmp_path / "selected.sqlite"
    appended = record("chat-1", "later", "r1", "Use Python 3.15")
    writer = EvidenceStore(path, allowed_scopes=("chat-1",))

    class AppendingArchive(ObservedArchive):
        def get(self, source):
            original = super().get(source)
            if source == old.source:
                writer.archive((appended,))
            return original

    reader = AppendingArchive(path, allowed_scopes=("chat-1",))
    owner = MemoryContext(owner.governing, reader)
    provider = ClaimProvider(claim(old), claim(appended))
    acquired = owner.acquire_pinned(query("pinned", (old.source, appended.source)), provider)
    assert set(acquired.result.passages) == {whole(old), whole(appended)}
    assert reader.calls == [("get", old.source), ("get", appended.source)]
    assert writer.get(old.source) == old
    assert owner.governing.load("project").revision == 2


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


def test_installed_cli_quotes_archived_inner_user_message(tmp_path, installed_cli, provider):
    _, target = installed_cli
    base_url, posts, replies = provider
    bootstrap = f"import runpy, sys; sys.path.insert(0, {str(target)!r})\n"

    def installed(script, *args):
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-c", bootstrap + script, *args], cwd=tmp_path,
            env={**os.environ, "CHAT_KEY": KEY}, capture_output=True, encoding="utf-8", timeout=30,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert result.stderr == ""
        return result.stdout

    cli = "runpy.run_module('plaino.cli', run_name='__main__')"
    state = tmp_path / "chat.sqlite"
    chat = ["--durable-stream", "--state", state, "--model", "fixture", "--base-url", base_url,
            "--api-key-env", "CHAT_KEY"]
    prompt = "Use Python 3.13"
    replies.append(sse_reply(sse_wire(stream_events("Old answer only."))))
    assert installed(cli, *chat, "--session-id", "old", prompt) == "Old answer only.\n"
    assert posts[0]["body"]["input"] == [{"role": "user", "content": prompt}]
    exported = installed(cli, "--state", "chat.sqlite", "--session-id", "old",
                         "--export-transcript", "old-session.jsonl")
    assert json.loads(exported)["session_id"] == "old"
    with closing(sqlite3.connect(state)) as database:
        (message_id, role, original), = database.execute(
            "SELECT message_id, role, content FROM messages WHERE session_id='old'")
    assert (message_id, role) == (1, "assistant")
    assert json.loads(original)["messages"] == [
        {"role": "user", "content": prompt}, {"role": "assistant", "content": "Old answer only."},
    ]
    digest = hashlib.sha256(original.encode()).hexdigest()
    parent = {"scope": "old", "key": "message:1", "revision": digest, "role": "assistant"}
    source = {"scope": "old", "key": f"published/1:message:1:{digest}:0",
              "revision": hashlib.sha256(b"Use Python 3.13").hexdigest(), "role": "user"}
    selection = '''
from dataclasses import asdict, replace
from pathlib import Path
import json
from plaino import memory_context
from plaino.context import select
from plaino.evidence_store import EvidenceStore
from plaino.transcript import Limits
from plaino.transcript_memory import import_messages

assert "select_published_messages" in memory_context.__all__

def archive(path):
    return EvidenceStore(path, allowed_scopes=("old",))

def project(receipt):
    return memory_context.select_published_messages(
        receipt, indexes=(0,), max_messages=1, max_receipt_bytes=1000000, max_selected_bytes=15,
    )

raw = archive("raw.sqlite")
'''
    result = json.loads(installed(selection + '''
imported = import_messages(raw, "old-session.jsonl", expected_session_id="old", selected_identities=("message:1",),
                           limits=Limits(100, 2000000, 1000000), max_selected_count=1,
                           max_selected_body_bytes=1000000)
assert imported.inserted_count == 1
parent, = imported.sources
receipt = archive("raw.sqlite").get(parent)
quote, = project(receipt)
assert raw.records("old", max_records=1, max_archive_bytes=2000000) == (receipt,)
assert not Path("quotes.sqlite").exists()
assert archive("quotes.sqlite").archive((quote,)) == 1
assert archive("quotes.sqlite").archive((quote,)) == 0
assert archive("quotes.sqlite").records("old", max_records=1, max_archive_bytes=1024) == (quote,)
print(json.dumps([asdict(receipt), asdict(select(quote, start=0, end=len(quote.text)))]))
'''))
    receipt, passage = result
    assert receipt["source"] == parent and receipt["text"].encode() == original.encode()
    assert passage == {"source": source, "start": 0, "end": 15, "text": prompt}
    pin = {**passage["source"], "start": passage["start"], "end": passage["end"]}
    installed('''
from plaino.authority import propose
from plaino.context import Record, Source, select
from plaino.governing_state import GoverningStore

store = GoverningStore("rules.sqlite")
for revision, text in enumerate(("Use Python 3.13", "Use Python 3.14")):
    rule = Record(Source("project", "python", str(revision), "user"), text)
    decision = Record(Source("project", "approval", str(revision), "user"), "Adopt")
    proposal = propose(store.load("project"), "python", select(rule, start=0, end=len(text)))
    store.record_proposal(str(revision), proposal, original_record=rule)
    store.adopt("project", str(revision), expected_revision=revision, current_record=rule,
                decision=select(decision, start=0, end=5))
''')
    assert len(posts) == 1
    question = "What is the current target?"
    envelope = json.dumps({"kind": "evidence", "source": source, "start": 0, "end": 15,
                           "text": prompt}, separators=(",", ":"))
    expected = {
        "model": "fixture", "instructions": "Use Python 3.14", "stream": True,
        "input": [{"role": "user", "content": [{"type": "input_text", "text": text}]}
                  for text in (envelope, question)],
    }
    answer = "Current target: Python 3.14."

    def checked_reply(handler):
        if handler.path != "/v1/responses" or posts[-1]["body"] != expected:
            handler.send_error(400, "Unexpected governed input")
            return
        sse_reply(sse_wire(stream_events(answer)))(handler)

    replies.append(checked_reply)
    reply = installed(cli, *chat, "--session-id", "new", "--governing-state", "rules.sqlite",
                      "--project-scope", "project", "--evidence-archive", "quotes.sqlite",
                      "--evidence-scope", "old", "--archive-evidence", json.dumps(pin), question)
    assert posts[1]["body"] == expected and reply == answer + "\n"
    print(reply, end="")
    installed(selection + '''
receipt, = raw.records("old", max_records=1, max_archive_bytes=2000000)
changed = replace(receipt, text=receipt.text.replace("Old answer only.", "Different answer."))
assert changed.text != receipt.text
try:
    project(changed)
except ValueError as error:
    assert str(error) == "receipt revision mismatch"
else:
    raise AssertionError("Stale parent passed admission")
''')
    assert len(posts) == 2
    evidence = Path(__file__).resolve().parents[1] / ".state" / "atdd-speaker.sqlite"
    evidence.parent.mkdir(exist_ok=True)
    with closing(sqlite3.connect(state)) as database, closing(sqlite3.connect(evidence)) as snapshot:
        database.backup(snapshot)
    with closing(sqlite3.connect(evidence)) as database:
        (request, publication), = database.execute(
            "SELECT request_json, response_json FROM turns WHERE session_id='new'")
        assert database.execute("SELECT role, content FROM messages WHERE session_id='new'").fetchall() == [
            ("assistant", publication)]
        assert database.execute("SELECT count(*) FROM events WHERE session_id='new' AND kind='published'"
                                ).fetchone() == (1,)
    assert json.loads(publication)["messages"] == [
        {"role": "user", "content": question}, {"role": "assistant", "content": answer},
    ]
    proposal = json.loads(request)
    assert proposal["request"] == expected
    context = proposal["context"]
    assert context["binding"] == {"project_scope": "project", "session_scope": "new", "authority_revision": 2}
    assert context["origins"] == ["governing", "selected", "current_input"]
    assert context["provenance"][1] == {
        "item_index": 1, "kind": "evidence", "source": source, "start": 0, "end": 15,
        "request_path": ["input", 0, "content", 0, "text"], "request_start": 0, "request_end": len(envelope),
    }


def test_installed_recheck_acquisition_before_governed_chat(tmp_path, installed_cli, provider):
    _, target = installed_cli
    base_url, posts, replies = provider
    endpoint = base_url.removesuffix("/v1")
    bootstrap = f"import runpy, sys; sys.path.insert(0, {str(target)!r})\n"

    def installed(script, *args):
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-W", "error", "-c", bootstrap + script, *args],
            cwd=tmp_path, env={**os.environ, "CHAT_KEY": KEY}, capture_output=True,
            encoding="utf-8", timeout=30,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert result.stderr == ""
        return result.stdout

    observed = json.loads(installed('''
from dataclasses import asdict, replace
from pathlib import Path
import json, sys
import plaino.memory_context
from plaino.authority import propose
from plaino.context import Record, Source, select
from plaino.conversation_context import ConversationBinding
from plaino.context_selection import MissingSourceError, StaleSourceError
from plaino.evidence_store import EvidenceStore, ScopeDeniedError
from plaino.governing_state import GoverningStore, RevisionConflict
from plaino.memory_context import MemoryContext
from plaino.responses import ResponsesClient
from plaino.retrieval import Candidate, RetrievalLimits, RetrievalQuery
from plaino.streaming_turn import compose_streamed_turn
import hashlib

assert Path(plaino.memory_context.__file__).is_relative_to(Path(sys.path[0]))
store = GoverningStore("rules.sqlite")
for revision, text in enumerate(("Use Python 3.13", "Use Python 3.14")):
    rule = Record(Source("project", "python", str(revision), "user"), text)
    proposal = propose(store.load("project"), "python", select(rule, start=0, end=len(text)))
    store.record_proposal(str(revision), proposal, original_record=rule)
    store.adopt("project", str(revision), expected_revision=revision, current_record=rule,
                decision=select(rule, start=0, end=len(text)))
old = Record(Source("old", "discussion", "r1", "user"), "Use Python 3.13 then Python 3.13.")
size = sum(len(value.encode()) for value in (*asdict(old.source).values(), old.text))
limits = RetrievalLimits(1, size, 1, 1, 11)
request = RetrievalQuery("Python 3.13", ("old",), "pinned", limits, (old.source,))
origin = EvidenceStore("origin.sqlite", allowed_scopes=("old",))
origin.archive((old,))
class Provider:
    def search(self, query):
        return (Candidate(old.source, 4, 15, hashlib.sha256(old.text.encode()).hexdigest(), 1),)
acquired = MemoryContext(store, origin).acquire_pinned(request, Provider())
del origin
class Receiving(EvidenceStore):
    reads = 0
    def get(self, source):
        self.reads += 1
        return super().get(source)
    def records(self, *args, **kwargs):
        raise AssertionError("Verification must not scan history")
def options(receipt=acquired):
    question = Record(Source("verified", "draft", "1", "user"), "What applies now?")
    return dict(current_input=select(question, start=0, end=len(question.text)), model="fixture",
                acquisitions=(receipt,), max_items=8, max_bytes=1000,
                max_request_bytes=8000, max_candidates=1)
binding = ConversationBinding("project", "verified", 2)
matching = Receiving("matching.sqlite", allowed_scopes=("old",))
matching.archive((old,))
matching.archive((Record(Source("old", "unrelated", "r1", "user"), "unrelated" * 1000),))
owner = MemoryContext(GoverningStore("rules.sqlite"), Receiving("matching.sqlite", allowed_scopes=("old",)))
initial = owner.prepare(binding, **options())
assert owner.archive.reads == 0
verified = owner.prepare(binding, verify_acquisitions=True, **options())
assert owner.archive.reads == 1 and verified == initial
for name, text, error in (("different", old.text.replace("3.13", "3.12"), StaleSourceError),
                           ("suffix", old.text[:-1] + "!", StaleSourceError),
                           ("missing", None, MissingSourceError)):
    receiver = Receiving(name + ".sqlite", allowed_scopes=("old",))
    if text is not None:
        receiver.archive((replace(old, text=text),))
    other = MemoryContext(GoverningStore("rules.sqlite"), receiver)
    assert other.prepare(binding, **options()) == initial and receiver.reads == 0
    try:
        bad = other.prepare(binding, verify_acquisitions=True, **options())
    except error:
        pass
    else:
        compose_streamed_turn(ResponsesClient(sys.argv[1]), bad.context.request.payload)
        raise AssertionError("Mismatched archive was admitted")
    assert receiver.reads == 1
for field, value in (("max_archive_bytes", size - 1), ("max_context_bytes", 10)):
    short = replace(acquired, query=replace(request, limits=replace(limits, **{field: value})))
    try:
        owner.prepare(binding, verify_acquisitions=True, **options(short))
    except ValueError:
        pass
    else:
        raise AssertionError("One-byte-short allowance was admitted")
before = owner.archive.reads
for receipt, expected in ((replace(acquired, query=replace(request, pins=())), ValueError),
                           (replace(acquired, query=replace(request, allowed_scopes=("denied",), pins=())), ScopeDeniedError)):
    try:
        owner.prepare(binding, verify_acquisitions=True, **options(receipt))
    except expected:
        pass
    else:
        raise AssertionError("Conflicting policy was admitted")
try:
    owner.prepare(replace(binding, authority_revision=1), verify_acquisitions=True, **options())
except RevisionConflict:
    pass
else:
    raise AssertionError("Changed governing revision was admitted")
assert owner.archive.reads == before
assert owner.prepare(binding, **options()) == initial
provenance = verified.context.request.provenance[1]
pin = {**asdict(provenance.source), "start": provenance.start, "end": provenance.end}
assert pin == {"scope":"old", "key":"discussion", "revision":"r1", "role":"user", "start":4, "end":15}
assert verified.context.request.payload["instructions"] == "Use Python 3.14"
assert EvidenceStore("matching.sqlite", allowed_scopes=("old",)).get(provenance.source) == old
print(json.dumps({"pin":pin, "whole_digest":acquired.result.hits[0].sha256}))
''', endpoint + "/mismatch/v1"))
    assert posts == []
    pin = observed["pin"]
    assert observed["whole_digest"] == hashlib.sha256(b"Use Python 3.13 then Python 3.13.").hexdigest()
    question = "What applies now?"
    answer = "Verified history under 3.14"
    source = {"scope": "old", "key": "discussion", "revision": "r1", "role": "user"}
    envelope = json.dumps({"kind": "evidence", "source": source, "start": 4, "end": 15,
                           "text": "Python 3.13"}, separators=(",", ":"))
    expected = {"model": "fixture", "instructions": "Use Python 3.14", "stream": True,
                "input": [{"role": "user", "content": [{"type": "input_text", "text": text}]}
                          for text in (envelope, question)]}

    def checked_reply(handler):
        if handler.path != "/verified/v1/responses" or posts[-1]["body"] != expected:
            handler.send_error(400, "Unexpected verified input")
            return
        sse_reply(sse_wire(stream_events(answer)))(handler)

    replies.append(checked_reply)
    reply = installed("runpy.run_module('plaino.cli', run_name='__main__')",
                      "--durable-stream", "--state", "chat.sqlite", "--session-id", "verified",
                      "--model", "fixture", "--base-url", endpoint + "/verified/v1", "--api-key-env", "CHAT_KEY",
                      "--governing-state", "rules.sqlite", "--project-scope", "project",
                      "--evidence-archive", "matching.sqlite", "--evidence-scope", "old",
                      "--archive-evidence", json.dumps(pin), question)
    assert reply == answer + "\n"
    print(reply, end="")
    assert [post["path"] for post in posts] == ["/verified/v1/responses"]
    assert posts[0]["body"] == expected
    state = tmp_path / "chat.sqlite"
    evidence = Path(__file__).resolve().parents[1] / ".state" / "atdd-verified-memory.sqlite"
    evidence.parent.mkdir(exist_ok=True)
    with closing(sqlite3.connect(state)) as database, closing(sqlite3.connect(evidence)) as snapshot:
        database.backup(snapshot)
    with closing(sqlite3.connect(evidence)) as database:
        (request_json, publication), = database.execute(
            "SELECT request_json, response_json FROM turns WHERE session_id='verified'")
        assert database.execute("SELECT * FROM plaino_cli_bindings").fetchall() == [
            ("verified", str((tmp_path / "rules.sqlite").resolve()), "project")]
        assert database.execute("SELECT role, content FROM messages WHERE session_id='verified'").fetchall() == [
            ("assistant", publication)]
        assert database.execute("SELECT count(*) FROM events WHERE session_id='verified' AND kind='published'"
                                ).fetchone() == (1,)
    retained = json.loads(request_json)
    assert retained["request"] == expected
    assert retained["context"]["binding"] == {
        "project_scope": "project", "session_scope": "verified", "authority_revision": 2}
    assert retained["context"]["origins"] == ["governing", "selected", "current_input"]
    assert retained["context"]["provenance"][1] == {
        "item_index": 1, "kind": "evidence", "source": source, "start": 4, "end": 15,
        "request_path": ["input", 0, "content", 0, "text"], "request_start": 0, "request_end": len(envelope)}
    assert json.loads(publication)["messages"] == [
        {"role": "user", "content": question}, {"role": "assistant", "content": answer}]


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
    selective_probe = '''
from pathlib import Path
from tempfile import TemporaryDirectory
from plaino.authority import propose
from plaino.cancellation import CancellationRequested, CancellationToken
from plaino.context import Record, Source, select
from plaino.conversation_context import ConversationBinding
from plaino.evidence_store import EvidenceStore
from plaino.governing_state import GoverningStore
from plaino.memory_context import MemoryContext
from plaino.retrieval import LexicalIndex, RetrievalLimits, RetrievalQuery
import json, sys
import plaino.memory_context
assert Path(plaino.memory_context.__file__).is_relative_to(sys.prefix)
def whole(record):
    return select(record, start=0, end=len(record.text))
with TemporaryDirectory() as directory:
    path = Path(directory) / "memory.sqlite"
    governing = GoverningStore(path)
    for revision, version in enumerate(("3.13", "3.14")):
        rule = Record(Source("project", "python", str(revision), "user"), "Use Python " + version)
        proposal = propose(governing.load("project"), "python", whole(rule))
        governing.record_proposal(str(revision), proposal, original_record=rule)
        decision = whole(Record(Source("project", "accept", str(revision), "user"), "Accept."))
        governing.adopt("project", str(revision), expected_revision=revision,
                        decision=decision, current_record=rule)
    old = Record(Source("chat-1", "discussion", "r1", "assistant"), "Use Python 3.13")
    corrected = Record(Source("chat-1", "discussion", "r2", "user"), "Use Python 3.14")
    archive = EvidenceStore(path, allowed_scopes=("chat-1",))
    archive.archive((old, corrected, Record(Source("chat-1", "noise", "r1", "user"), "x" * 10000)))
    class Reader(EvidenceStore):
        def get(self, source):
            calls.append(source)
            return super().get(source)
        def records(self, *args, **kwargs):
            raise AssertionError("Selective acquisition must not enumerate history")
    calls = []
    memory = MemoryContext(GoverningStore(path), Reader(path, allowed_scopes=("chat-1",)))
    limits = RetrievalLimits(1, 42, 4, 1, 15)
    index = LexicalIndex()
    index.rebuild((old,), limits=limits)  # Explicit selected-only derived index.
    query = RetrievalQuery("Python", ("chat-1",), "pinned", limits, (old.source,))
    token = CancellationToken(turn_id="memory-stop")
    token.request("Stop history acquisition")
    try:
        memory.acquire_pinned(query, index, cancellation=token)
    except CancellationRequested as error:
        assert (error.reason, error.turn_id) == ("Stop history acquisition", "memory-stop")
    else:
        raise AssertionError("Pre-cancelled installed acquisition returned a receipt")
    assert calls == []
    token = CancellationToken(turn_id="reader-stop")
    trace = []
    def candidates():
        try:
            candidate, = index.search(query)
            trace.append("first")
            token.request("Stop reading")
            yield candidate
            raise AssertionError("Cancelled installed reader was advanced")
        finally:
            trace.append("closed")
    reader = candidates()
    class Provider:
        def search(self, request):
            assert request == query
            return reader
    try:
        memory.acquire_pinned(query, Provider(), cancellation=token)
    except CancellationRequested as error:
        assert (error.reason, error.turn_id) == ("Stop reading", "reader-stop")
    else:
        raise AssertionError("Cancelled installed reader returned a receipt")
    assert trace == ["first", "closed"] and calls == [old.source]
    calls.clear()
    acquired = memory.acquire_pinned(query, index, cancellation=CancellationToken())
    assert calls == [Source("chat-1", "discussion", "r1", "assistant")]
    question = whole(Record(Source("chat-2", "question", "r1", "user"), "What applies?"))
    prepared = memory.prepare(ConversationBinding("project", "chat-2", 2),
        current_input=question, model="fixture-model", acquisitions=(acquired,),
        max_items=3, max_bytes=1000, max_request_bytes=4000, max_candidates=1)
    assert prepared.context.request.payload["instructions"] == "Use Python 3.14"
    assert json.loads(prepared.context.request.payload["input"][0]["content"][0]["text"]) == {
        "kind": "evidence", "source": {"scope": "chat-1", "key": "discussion",
        "revision": "r1", "role": "assistant"}, "start": 0, "end": 15, "text": "Use Python 3.13"}
    provenance = prepared.context.request.provenance[1]
    assert provenance.source == Source("chat-1", "discussion", "r1", "assistant")
    assert (provenance.start, provenance.end) == (0, 15)
    assert GoverningStore(path).load("project").revision == 2
print("Selective installed acquisition passed")
'''
    assert run(executable, "-I", "-B", "-c", selective_probe).strip() == "Selective installed acquisition passed"
