"""Exercise historical search through real world admission and streamed continuation."""

from contextlib import closing
from dataclasses import replace
from functools import lru_cache, partial, update_wrapper, wraps
import hashlib
import inspect
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from plaino.context import Record, Source
from plaino.evidence_store import EvidenceStore
from plaino.governing_state import GoverningStore
from plaino.grant_store import GrantStore
from plaino.memory_context import MemoryContext
from plaino.memory_tool import pinned_history_tool
from plaino.responses import ResponsesClient
from plaino.retrieval import Candidate, LiteralIndex, RetrievalLimits, RetrievalQuery
from plaino.session import ToolObservations
from plaino.store import TurnStore
from plaino.streaming_store import DurableStreamingTurnError, DurableStreamingTurnRunner
from plaino.tool_permissions import grant_permission
from plaino.world_tools import GrantSelection, WorldPreconditionError, WorldTools
from test_streaming_store import events, provider, round_provider, tool_call, tool_stream, wire

USER = Source("old", "note", "r1", "user")
ASSISTANT = Source("old", "reply", "r1", "assistant")
LIMITS = RetrievalLimits(2, 1024, 4, 2, 11, max_query_bytes=128)
QUERY = {"query": "Python 3.13"}
CALL = tool_call("hist-1", "search_history", json.dumps(QUERY))
RULE = "Use Python 3.14"
ANSWER = "History 3.13; current 3.14"

@pytest.fixture
def history(tmp_path):
    archive = EvidenceStore(tmp_path / "notes.sqlite", allowed_scopes=("old",))
    memory = MemoryContext(GoverningStore(tmp_path / "rules.sqlite"), archive)
    records = (Record(USER, "Old: Python 3.13"), Record(ASSISTANT, "Private: Python 3.13"))
    archive.archive(records)
    index = LiteralIndex(unit="occurrence")
    index.rebuild(records, limits=LIMITS)
    archive.get = Mock(wraps=archive.get)
    archive.records = Mock(wraps=archive.records)
    memory.acquire_pinned = Mock(wraps=memory.acquire_pinned)
    index.search = Mock(wraps=index.search)
    index.rebuild = Mock(wraps=index.rebuild)
    return memory, index

def definition(history, **changes):
    config = dict(binding="notes:literal-occurrences:v1", pins=(USER, ASSISTANT),
                  allowed_roles=("user",), limits=LIMITS)
    return pinned_history_tool(*history, **(config | changes))

def world(store, grants, tool):
    return WorldTools(session_id="chat", store=store, grants=grants, tools=[tool],
                      observations=ToolObservations(), clock=lambda: 110,
                      select_grant=lambda call: GrantSelection("read", grants.get("read").revision))

@pytest.fixture
def register(tmp_path):
    path = tmp_path / "history.sqlite"
    with TurnStore(path) as store:
        store.create_session("chat")
        yield partial(world, store, GrantStore(path))

def approve(tools, arguments=QUERY):
    permission = tools.proposal("search_history", arguments)
    tools.grants.create(grant_permission(permission, source="user", user_event_id="approval",
                                          grant_id="read", now=100, expires_at=200, one_use=True))
    return permission

def dispatch(tools, arguments):
    call = tool_call("hist-1", "search_history", json.dumps(arguments))
    tools.store.begin_turn("chat", "turn", {"model": "fixture"})
    tools.store.record_attempt("turn", "effect", call)
    result = tools.dispatch(call)
    tools.store.record_observation("turn", "effect", result)
    assert result["call_id"] == "hist-1"
    return json.loads(result["output"])

def assert_reads(history, count):
    memory, index = history
    assert memory.acquire_pinned.call_count == index.search.call_count == count
    assert memory.archive.get.call_args_list == [call(USER)] * count
    memory.archive.records.assert_not_called()
    index.rebuild.assert_not_called()

def test_definition_validates_disclosure_before_reading(history):
    for changes in (
        {"binding": " "}, {"pins": ()}, {"pins": [USER]}, {"pins": (USER, USER)},
        {"pins": (replace(USER, scope="elsewhere"),)}, {"pins": (replace(USER, role="file"),)},
        {"allowed_roles": ()}, {"allowed_roles": ("user", "user")}, {"allowed_roles": None},
        {"limits": replace(LIMITS, max_records=1)}, {"limits": replace(LIMITS, max_query_bytes=5)},
    ):
        with pytest.raises(ValueError):
            definition(history, **changes)
    with pytest.raises(TypeError):
        definition((history[0], object()))
    assert_reads(history, 0)

def test_incompatible_or_marked_search_is_rejected_at_definition(register, history):
    class KeywordPartial(partial):
        def __call__(self, *, query):
            raise AssertionError("must not search")
    class AsyncSearch:
        async def __call__(self, query):
            raise AssertionError("must not search")
    class AsyncCandidates:
        async def __call__(self, query):
            yield query
    class CachedAsync:
        __call__ = lru_cache(AsyncSearch.__call__)
    searches = [KeywordPartial(list).__call__, AsyncSearch(), AsyncCandidates(), lambda query, extra: (),
                partial(AsyncSearch()), lru_cache(AsyncSearch()), CachedAsync(), KeywordPartial(list)]
    if hasattr(inspect, "markcoroutinefunction"):
        def lookup(query):
            raise AssertionError("must not create a coroutine")
        class Remote:
            def __call__(self, query):
                return lookup(query)
        lookup.__signature__ = inspect.signature(lookup)
        Remote.__call__.__signature__ = inspect.signature(Remote.__call__)
        mark = inspect.markcoroutinefunction
        searches += [mark(Remote()), mark(lookup), mark(Remote().__call__),
                     mark(partial(list)), mark(lru_cache(8)(list)), lru_cache(8)(lookup)]
    tools = register(definition(history))
    approve(tools)
    for search in searches:
        with pytest.raises(TypeError, match="search"):
            definition((history[0], SimpleNamespace(search=search)))
    assert tools.grants.get("read").grant.consumed_at is None
    assert_reads(history, 0)

@pytest.mark.parametrize("copied_signature", [False, True])
@pytest.mark.parametrize("wrapper", ["function", "partial", "instance", "descriptor", "text"])
def test_wrapper_metadata_cannot_supply_a_missing_query_slot(register, history, wrapper, copied_signature):
    memory, index = history
    def lookup(query):
        return index.search(query)
    if copied_signature:
        lookup.__signature__ = inspect.signature(lookup)
    if wrapper == "text":
        lookup.__text_signature__ = "(query, /)"
    @wraps(lookup)
    def keyword_only(*, query):
        raise AssertionError("must not search")
    class KeywordOnly:
        def __call__(self, *, query):
            return self.__wrapped__(query)
    class Descriptor(KeywordOnly):
        def __get__(self, instance, owner=None):
            return self
    pinned = RetrievalQuery("other", ("old",), "pinned", LIMITS, (USER,))
    search = {"partial": update_wrapper(partial(lookup, pinned), lookup), "function": keyword_only,
              "instance": update_wrapper(KeywordOnly(), lookup),
              "descriptor": update_wrapper(Descriptor(), lookup), "text": keyword_only}[wrapper]
    tools = register(definition(history))
    approve(tools)
    with pytest.raises(TypeError, match="search"):
        definition((memory, SimpleNamespace(search=search)))
    assert tools.grants.get("read").grant.consumed_at is None
    if copied_signature:
        assert search.__signature__ is lookup.__signature__
    assert_reads(history, 0)

@pytest.mark.parametrize("wrapper", ["partial", "method", "instance", "descriptor", "cache_partial", "override"])
def test_wrapped_index_binding_leaves_one_query_slot(register, history, wrapper):
    memory, index = history
    class Cached:
        @lru_cache(maxsize=8)
        def __call__(self, query):
            return tuple(index.search(query))
    class Descriptor(Cached):
        def __get__(self, instance, owner=None):
            return self
    class SynchronousPartial(partial):
        def __call__(self, query):
            return tuple(index.search(query))
    async def deferred(query):
        raise AssertionError("must not enter wrapped async target")
    def lookup(index, query):
        return tuple(index.search(query))
    cached = Descriptor() if wrapper == "descriptor" else Cached()
    cache_partial = lru_cache(8)(update_wrapper(partial(lookup, index), lookup))
    search = {"method": cached.__call__, "instance": cached, "descriptor": cached,
              "cache_partial": cache_partial, "override": SynchronousPartial(deferred),
              "partial": update_wrapper(partial(lookup, index), lookup)}[wrapper]
    tool = definition((memory, SimpleNamespace(search=search)))
    with pytest.raises(TypeError, match="search"):
        definition((memory, SimpleNamespace(search=partial(search, None))))
    tools = register(tool)
    arguments = {"query": "3"}
    approve(tools, arguments)
    tools.specifications()
    tool.preflight(**arguments)
    assert_reads(history, 0)
    assert cached.__call__.cache_info().misses == cache_partial.cache_info().misses == 0
    hits = dispatch(tools, arguments)["hits"]
    assert [(hit["start"], hit["end"], hit["text"]) for hit in hits] == [(12, 13, "3"), (15, 16, "3")]
    assert_reads(history, 1)
    if wrapper in ("method", "instance", "descriptor"):
        assert cached.__call__.cache_info().misses == 1
    if wrapper == "cache_partial":
        assert cache_partial.cache_info().misses == 1

@pytest.mark.parametrize("changes,arguments,reason", [
    ({"binding": "notes:another-index:v2"}, QUERY, "scope_mismatch"),
    ({"pins": (replace(USER, revision="r2"), ASSISTANT)}, QUERY, "scope_mismatch"),
    ({"allowed_roles": ("user", "assistant")}, QUERY, "scope_mismatch"),
    ({"limits": replace(LIMITS, max_results=1)}, QUERY, "scope_mismatch"),
    ({}, {"query": "Python"}, "scope_mismatch"),
    ({}, {"query": "  \n"}, "invalid_query"),
    ({}, {"query": "é" * 60}, "invalid_query"),
    ({}, {**QUERY, "pins": []}, "invalid_arguments"),
    ({}, QUERY, "already_used"),
])
def test_refused_call_never_enters_history(register, history, changes, arguments, reason):
    tools = register(definition(history))
    permission = approve(tools)
    if reason == "already_used":
        assert tools.grants.claim("read", permission, expected_revision=1, attempt_id="prior",
                                  call_id="prior-call", now=105).allowed
    tools = register(definition(history, **changes))
    assert dispatch(tools, arguments)["error"]["code"] == reason
    assert tools.grants.get_receipt("effect", "hist-1") is None
    assert_reads(history, 0)

def test_only_verified_ranges_survive_candidate_substitution(register, history):
    memory, index = history
    digest = hashlib.sha256(b"Old: Python 3.13").hexdigest()
    other = Record(replace(USER, revision="r2"), "hidden text")
    memory.archive.archive([other])
    foreign = hashlib.sha256(other.text.encode()).hexdigest()
    index.search.return_value = [Candidate(other.source, 0, 11, foreign, 5),
                                 Candidate(USER, 0, 11, foreign, 4),
                                 Candidate(USER, 0, 16, digest, 3),
                                 Candidate(USER, 5, 16, digest, 2)]
    tool = definition(history)
    tools = register(tool)
    assert approve(tools).effect == "read"
    assert tools.specifications()[0]["name"] == "search_history"
    tool.preflight(**QUERY)
    assert_reads(history, 0)
    result = dispatch(tools, QUERY)
    assert_reads(history, 1)
    query, selected_provider = memory.acquire_pinned.call_args.args
    assert selected_provider is index
    index.search.assert_called_once_with(query)
    assert (query.pins, query.allowed_roles, query.revision_policy) == ((USER,), ("user",), "pinned")
    assert result == {
        "kind": "historical_evidence",
        "hits": [{"source": {"scope": "old", "key": "note", "revision": "r1", "role": "user"},
                  "start": 5, "end": 16, "text": "Python 3.13", "sha256": digest}],
        "metrics": {"candidates_examined": 4, "provider_exhausted": False, "filtered_candidates": 1,
                    "stale_candidates": 1, "duplicate_candidates": 0, "context_omissions": 1,
                    "result_omissions": 0, "context_bytes": 11},
    }

@pytest.mark.parametrize("partial_read", [False, True])
def test_failed_search_is_not_an_empty_answer_or_retry(tmp_path, history, partial_read):
    memory, index = history
    offered = []
    def search(query):
        for candidate in index.search(query):
            offered.append(candidate)
            yield candidate
        raise WorldPreconditionError("next_shard_unavailable")
    if not partial_read:
        index.search.side_effect = RuntimeError("private provider details")
    tool = definition((memory, SimpleNamespace(search=search)) if partial_read else history)
    path = tmp_path / "history.sqlite"
    peer = round_provider(tool_stream(CALL), events("unexpected", ANSWER))
    with peer as (base, requests), TurnStore(path) as store:
        store.create_session("chat")
        tools = world(store, GrantStore(path), tool)
        approve(tools)
        runner = DurableStreamingTurnRunner(ResponsesClient(base, timeout=5), store,
                                            tools=tools, tool_observations=tools.observations)
        with tools.bind_stream(runner), pytest.raises(DurableStreamingTurnError, match="needs_reconciliation"):
            runner.run("chat", "Compare", instructions=RULE)
        turn, = runner.recover("chat")
        call, = [effect for effect in turn["effects"] if effect["tool_call"] == CALL]
        assert call["status"] == "unknown" and turn["status"] == "needs_reconciliation"
        assert tools.grants.get("read").grant.consumed_at == 110
        assert tools.grants.get_receipt(call["effect_id"], "hist-1").grant.consumed_at == 110
        assert len(requests) == 1 and store.messages("chat") == []
        assert "private provider details" not in json.dumps(turn)
        assert "next_shard_unavailable" not in json.dumps(turn)
    with TurnStore(path) as reopened:
        recovered, = DurableStreamingTurnRunner(ResponsesClient(base, timeout=5), reopened).recover("chat")
        assert recovered["status"] == "needs_reconciliation"
        assert reopened.messages("chat") == []
    if partial_read:
        assert [candidate.source for candidate in offered] == [USER]
    assert_reads(history, 1)

def test_lost_continuation_leaves_search_spent_and_fenced_across_reopen(tmp_path, history):
    path = tmp_path / "history.sqlite"
    with round_provider(tool_stream(CALL), events("lost")[:2]) as (base, requests):
        with TurnStore(path) as store:
            store.create_session("chat")
            tools = world(store, GrantStore(path), definition(history))
            approve(tools)
            runner = DurableStreamingTurnRunner(ResponsesClient(base, timeout=5), store,
                                                tools=tools, tool_observations=tools.observations)
            with tools.bind_stream(runner), pytest.raises(DurableStreamingTurnError) as caught:
                runner.run("chat", "Search the prior discussion", instructions=RULE)
            assert caught.value.code == "stream_unknown"
            assert len(requests) == 2
            assert requests[1]["input"][0]["call_id"] == "hist-1"
        with TurnStore(path) as store:
            grants = GrantStore(path)
            tools = world(store, grants, definition(history))
            runner = DurableStreamingTurnRunner(ResponsesClient(base, timeout=5), store,
                                                tools=tools, tool_observations=tools.observations)
            turn, = runner.recover("chat")
            assert turn["status"] == "needs_reconciliation"
            call, = [effect for effect in turn["effects"] if effect["tool_call"] == CALL]
            assert call["status"] == "observed"
            assert call["result"]["result"] == requests[1]["input"][0]
            assert grants.get_receipt(call["effect_id"], "hist-1").grant.consumed_at == 110
            assert grants.get("read").grant.consumed_at == 110
            models = [effect for effect in turn["effects"] if effect["tool_call"]["type"] == "model_request"]
            assert [effect["status"] for effect in models] == ["observed", "unknown"]
            before = store.events("chat")
            with tools.bind_stream(runner), pytest.raises(DurableStreamingTurnError, match="needs_reconciliation"):
                runner.run("chat", "Try again", instructions=RULE)
            assert store.events("chat") == before
            assert store.messages("chat") == []
        assert len(requests) == 2
    assert_reads(history, 1)

HOST = r'''
import sys
from pathlib import Path
target = Path("installed").resolve()
sys.path.insert(0, str(target))
from plaino import memory_tool
from plaino.authority import propose
from plaino.context import Record, Source, select
from plaino.conversation_context import ConversationBinding
from plaino.evidence_store import EvidenceStore
from plaino.governing_state import GoverningStore
from plaino.grant_store import GrantStore
from plaino.memory_context import MemoryContext
from plaino.responses import ResponsesClient
from plaino.retrieval import LiteralIndex, RetrievalLimits
from plaino.session import ToolObservations
from plaino.store import TurnStore
from plaino.streaming_store import DurableStreamingTurnRunner
from plaino.tool_permissions import grant_permission
from plaino.world_tools import GrantSelection, WorldTools
assert Path(memory_tool.__file__).resolve().is_relative_to(target)
notes = (Record(Source("old", "note", "r1", "user"), "Old: Python 3.13"),
         Record(Source("old", "reply", "r1", "assistant"), "Private: Python 3.13"))
limits = RetrievalLimits(2, 1024, 4, 2, 11)
archive = EvidenceStore("notes.sqlite", allowed_scopes=("old",))
archive.archive(notes)
rules = GoverningStore("rules.sqlite")
memory = MemoryContext(rules, archive)
rule = Record(Source("project", "python", "r1", "user"), "Use Python 3.14")
decision = Record(Source("project", "decision", "r1", "user"), "Adopt this rule")
proposal = propose(rules.load("project"), "python", select(rule, start=0, end=len(rule.text)))
rules.record_proposal("python", proposal, original_record=rule)
authority = rules.adopt("project", "python", expected_revision=0, current_record=rule,
                        decision=select(decision, start=0, end=len(decision.text)))
prompt = Record(Source("chat", "prompt", "1", "user"), "Compare with prior discussion")
prepared = memory.prepare(ConversationBinding("project", "chat", authority.revision),
                          current_input=select(prompt, start=0, end=len(prompt.text)), model="fixture",
                          max_items=4, max_bytes=1024, max_candidates=4, max_request_bytes=4096)
index = LiteralIndex(unit="occurrence")
index.rebuild(notes, limits=limits)
tool = memory_tool.pinned_history_tool(memory, index, binding="notes:occurrence:v1",
    pins=tuple(note.source for note in notes), allowed_roles=("user",), limits=limits)
with TurnStore("history.sqlite") as store:
    store.create_session("chat")
    grants = GrantStore("history.sqlite")
    tools = WorldTools(session_id="chat", store=store, grants=grants, tools=[tool],
                       observations=ToolObservations(), clock=lambda: 110,
                       select_grant=lambda call: GrantSelection("read", 1))
    permission = tools.proposal("search_history", {"query": "Python 3.13"})
    grants.create(grant_permission(permission, source="user", user_event_id="approval",
                                   grant_id="read", now=100, expires_at=200, one_use=True))
    runner = DurableStreamingTurnRunner(ResponsesClient(sys.argv[1], timeout=5), store,
                                        tools=tools, tool_observations=tools.observations)
    with tools.bind_stream(runner):
        turn = runner.run("chat", prompt.text, model="fixture", prepared_context=prepared.context,
                          authority=authority, max_tool_rounds=1)
    assert rules.load("project") == authority
    print(turn.publication["messages"][-1]["content"])
'''

def test_installed_granted_history_search(tmp_path):
    root = Path(__file__).resolve().parents[1]
    assert not tmp_path.resolve().is_relative_to(root)
    pip = [sys.executable, "-B", "-m", "pip", "--no-cache-dir"]
    subprocess.run([*pip, "wheel", "--no-index", "--no-deps", "--no-build-isolation",
                    "--wheel-dir", "wheels", str(root)], cwd=tmp_path, check=True, timeout=120)
    wheel, = (tmp_path / "wheels").glob("*.whl")
    subprocess.run([*pip, "install", "--no-index", "--no-deps", "--target", "installed", str(wheel)],
                   cwd=tmp_path, check=True, timeout=120)
    path = tmp_path / "history.sqlite"
    initial = []
    def respond(handler, request):
        assert handler.path == "/v1/responses"
        assert request["stream"] is True and request["instructions"] == RULE
        spec, = request["tools"]
        assert spec["name"] == "search_history"
        assert spec["parameters"] == {"type": "object", "properties": {"query": {"type": "string"}},
                                      "required": ["query"], "additionalProperties": False}
        if not initial:
            initial.append(request)
            assert request["input"] == [{"role": "user", "content": [
                {"type": "input_text", "text": "Compare with prior discussion"}]}]
            assert "3.13" not in json.dumps(request) and "Private:" not in json.dumps(request)
            with closing(sqlite3.connect(path)) as database:
                assert database.execute("SELECT count(*) FROM plaino_grant_receipts").fetchone() == (0,)
            body = wire(tool_stream(CALL))
        else:
            assert request["previous_response_id"] == "tool-response"
            assert request["tools"] == initial[0]["tools"]
            assert "Private:" not in json.dumps(request)
            output, = request["input"]
            assert (output["type"], output["call_id"]) == ("function_call_output", "hist-1")
            assert json.loads(output["output"]) == {
                "kind": "historical_evidence",
                "hits": [{"source": {"scope": "old", "key": "note", "revision": "r1", "role": "user"},
                          "start": 5, "end": 16, "text": "Python 3.13",
                          "sha256": hashlib.sha256(b"Old: Python 3.13").hexdigest()}],
                "metrics": {"candidates_examined": 1, "provider_exhausted": True,
                            "filtered_candidates": 0, "stale_candidates": 0, "duplicate_candidates": 0,
                            "context_omissions": 0, "result_omissions": 0, "context_bytes": 11},
            }
            body = wire(events("final", ANSWER))
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)
    with provider(respond=respond) as (base, requests):
        run = subprocess.run([sys.executable, "-I", "-B", "-W", "error", "-c", HOST, base + "/v1"],
                             cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stdout + run.stderr
    assert run.stderr == "" and run.stdout == ANSWER + "\n"
    print(run.stdout, end="")
    assert len(requests) == 2
    with closing(sqlite3.connect(path)) as database:
        receipt, = database.execute("SELECT attempt_id, call_id, revision, payload FROM plaino_grant_receipts")
        assert receipt[1:3] == ("hist-1", 2)
        grant = json.loads(receipt[3])
        assert grant["one_use"] is True and grant["consumed_at"] == 110
        assert database.execute("SELECT payload FROM plaino_grants").fetchall() == [(receipt[3],)]
        effect, = database.execute("SELECT effect_id, result_json FROM effects WHERE call_id='hist-1'")
        assert effect[0] == receipt[0]
        assert json.loads(effect[1])["result"] == requests[1]["input"][0]
        assert database.execute("SELECT count(*) FROM events WHERE kind='published'").fetchone() == (1,)
        publication, = database.execute("SELECT content FROM messages WHERE role='assistant'")
        assert json.loads(publication[0])["messages"] == [
            {"role": "user", "content": "Compare with prior discussion"},
            {"role": "assistant", "content": ANSWER},
        ]
