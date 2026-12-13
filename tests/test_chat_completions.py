"""Deterministic native protocol, installed package and SQLite boundary evidence."""

from copy import deepcopy
from dataclasses import asdict, replace
import cProfile
import inspect
import json
from pathlib import Path
import pstats
import subprocess
import sys

import pytest

from plaino.authority import propose
from plaino.chat_completions import ChatCompletionsProvider
from plaino.context import Record, Source, select
from plaino.context_budget import OptionalEvidence
from plaino.conversation_context import ConversationBinding, prepare_conversation_context
from plaino.governing_state import GoverningStore
from plaino.providers import ProviderCapabilities, ResponsesProvider, SnapshotLimits, UnsupportedCapability
from plaino.responses import ResponsesProtocolError, ResponsesTransportError
from plaino.session import TurnError, TurnRunner, prepare_conversation_history
from plaino.store import TurnStore


CAPABILITIES = ProviderCapabilities(message_roles={"user", "assistant", "system", "developer"},
                                    instructions=True, usage=True)
RULE = "Use Python 3.14"
ANSWER = "Use Python 3.14."
MODEL = "fixture-model"
EVIDENCE = ('{"kind":"evidence","source":{"scope":"archive","key":"python",'
            '"revision":"r1","role":"system"},"start":0,"end":15,"text":"Use Python 3.13"}')


def native_reply():
    return {"id": "chatcmpl-1", "model": MODEL, "created": 123,
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": ANSWER}}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 4,
                      "prompt_tokens_details": {"cached_tokens": 3}}}


class NativeClient:
    """Count native acceptance independently of conversion and local publication."""

    def __init__(self, reply=None, error=None):
        self.reply = native_reply() if reply is None else reply
        self.error = error
        self.requests = []

    def create(self, request):
        self.requests.append(deepcopy(request))
        if self.error is not None:
            raise self.error
        return deepcopy(self.reply)


def adapter(client, **options):
    return ChatCompletionsProvider(client, capabilities=CAPABILITIES,
                                   instruction_role="developer", **options)


@pytest.mark.parametrize("role", ["system", "developer"])
def test_exact_native_roles_order_and_literal_evidence(role):
    client = NativeClient()
    provider = ChatCompletionsProvider(client, capabilities=CAPABILITIES, instruction_role=role)
    request = {"model": MODEL, "instructions": RULE, "input": [
        {"role": "user", "content": [{"type": "input_text", "text": EVIDENCE},
                                     {"type": "input_text", "text": "Which Python applies?"}]},
        {"type": "message", "role": "assistant", "content": "Earlier answer"},
        {"role": "system", "content": "Explicit system message"},
        {"role": "developer", "content": "Explicit developer message"},
    ]}
    original = deepcopy(request)
    admitted = provider.validate_request(request)
    admitted["input"][0]["content"][0]["text"] = "changed copy"
    provider.require(ProviderCapabilities(message_roles={"user", "assistant"}, instructions=True))
    assert client.requests == []
    result = provider.create(request)
    assert request == original
    assert client.requests == [{"model": MODEL, "stream": False, "messages": [
        {"role": role, "content": RULE},
        {"role": "user", "content": [{"type": "text", "text": EVIDENCE},
                                     {"type": "text", "text": "Which Python applies?"}]},
        {"role": "assistant", "content": "Earlier answer"},
        {"role": "system", "content": "Explicit system message"},
        {"role": "developer", "content": "Explicit developer message"},
    ]}]
    assert result == {"id": "chatcmpl-1", "status": "completed", "output": [
        {"type": "message", "role": "assistant", "status": "completed",
         "content": [{"type": "output_text", "text": ANSWER}]}],
        "usage": {"input_tokens": 11, "output_tokens": 4,
                  "input_tokens_details": {"cached_tokens": 3}},
        "provider_evidence": native_reply()}
    client.reply["choices"][0]["message"]["content"] = "mutated service"
    assert result["provider_evidence"] == native_reply()


def test_missing_empty_and_null_instructions_are_distinct():
    client = NativeClient()
    provider = adapter(client)
    base = {"model": MODEL, "input": "Q"}
    provider.create(base)
    provider.create({**base, "instructions": ""})
    assert client.requests == [
        {"model": MODEL, "stream": False, "messages": [{"role": "user", "content": "Q"}]},
        {"model": MODEL, "stream": False, "messages": [
            {"role": "developer", "content": ""}, {"role": "user", "content": "Q"}]},
    ]
    with pytest.raises(ValueError, match="^Invalid Chat Completions request$"):
        provider.create({**base, "instructions": None})
    assert len(client.requests) == 2


def test_explicit_capabilities_and_construction_do_no_io():
    client = NativeClient()
    for flag in ("streaming", "function_calls", "cancellation", "outcome_inspection"):
        with pytest.raises(UnsupportedCapability) as caught:
            ChatCompletionsProvider(client, capabilities=replace(CAPABILITIES, **{flag: True}),
                                    instruction_role="system")
        assert caught.value.capability == flag
    with pytest.raises(ValueError, match="instruction_role"):
        ChatCompletionsProvider(client, capabilities=CAPABILITIES, instruction_role="tool")
    with pytest.raises(ValueError, match="declared"):
        ChatCompletionsProvider(client, capabilities=replace(CAPABILITIES, message_roles={"user"}),
                                instruction_role="system")
    provider = ChatCompletionsProvider(client, capabilities=ProviderCapabilities(message_roles={"user"}),
                                       instruction_role="system")
    assert provider.capabilities == ProviderCapabilities(message_roles={"user"})
    with pytest.raises(UnsupportedCapability, match="instructions"):
        provider.validate_request({"model": MODEL, "input": "Q", "instructions": RULE})
    with pytest.raises(UnsupportedCapability, match="streaming"):
        provider.require(ProviderCapabilities(streaming=True))
    assert client.requests == []


@pytest.mark.parametrize("extra", [
    {"previous_response_id": "chatcmpl-0"}, {"tools": [{"type": "function", "name": "run"}]},
    {"input": [{"type": "function_call", "name": "run", "arguments": "{}"}]},
    {"input": [{"type": "function_call_output", "call_id": "c", "output": "ok"}]},
    {"input": [{"role": "tool", "content": "ok"}]},
    {"input": [{"role": "user", "content": "Q", "name": "renamed"}]},
    {"input": [{"role": "user", "content": [{"type": "input_image", "image_url": "x"}]}]},
    {"temperature": 0.5}, {"stream": True},
])
def test_unsupported_semantics_reject_before_native_entry(extra):
    client = NativeClient()
    provider = adapter(client)
    payload = {"model": MODEL, "input": "Q", **extra}
    original = deepcopy(payload)
    with pytest.raises(UnsupportedCapability):
        provider.create(payload)
    with pytest.raises(UnsupportedCapability, match="streaming"):
        provider.validate_request({"model": MODEL, "input": "Q"}, streaming=True)
    assert payload == original and client.requests == []


def test_usage_absence_zero_and_refusal_preserve_only_reported_facts():
    raw = native_reply()
    del raw["usage"]
    result = adapter(NativeClient(raw)).create({"model": MODEL, "input": "Q"})
    assert "usage" not in result and "created_at" not in result
    assert "id" not in result["output"][0]
    raw["usage"] = {"prompt_tokens": 0, "prompt_tokens_details": {"cached_tokens": 0}}
    raw["choices"][0]["message"] = {"role": "assistant", "content": None, "refusal": "Cannot comply."}
    provider = adapter(NativeClient(raw))
    result = provider.create({"model": MODEL, "input": "Q"})
    assert result["usage"] == {"input_tokens": 0, "input_tokens_details": {"cached_tokens": 0}}
    assert result["output"][0]["content"] == [{"type": "refusal", "refusal": "Cannot comply."}]
    turn = TurnRunner(provider).run("s", "Q", model=MODEL)
    assert turn.messages == ({"role": "user", "content": "Q"},
                             {"role": "assistant", "content": "Cannot comply."})
    assert turn.telemetry["usage"] == {"input_tokens": 0, "output_tokens": None, "cached_tokens": 0}


def two_prompt_scenario(path, make_provider):
    with TurnStore(path) as store:
        store.create_session("s")
        first = TurnRunner(make_provider(), store=store).run(
            "s", "Which Python applies?", model=MODEL, instructions=RULE)
        assert first.messages == ({"role": "user", "content": "Which Python applies?"},
                                  {"role": "assistant", "content": ANSWER})
    with TurnStore(path) as store:
        second = TurnRunner(make_provider(), store=store).run(
            "s", "And now?", model=MODEL, instructions=RULE)
        history = prepare_conversation_history(store.messages("s"))
        assert history == [
            {"role": "user", "content": "Which Python applies?"},
            {"role": "assistant", "content": ANSWER},
            {"role": "user", "content": "And now?"},
            {"role": "assistant", "content": ANSWER},
        ]
        assert [t["status"] for t in store.recover("s")] == ["published", "published"]
        assert [e["data"]["response"]["id"] for e in store.events("s")
                if e["type"] == "observation"] == ["chatcmpl-1", "chatcmpl-1"]
        assert second.telemetry["tool_calls"] == 0
    return history


def test_reopened_chat_and_responses_provider_have_same_canonical_conversation(tmp_path):
    client = NativeClient()
    history = two_prompt_scenario(tmp_path / "chat.sqlite", lambda: adapter(client))
    assert client.requests == [
        {"model": MODEL, "stream": False, "messages": [
            {"role": "developer", "content": RULE},
            {"role": "user", "content": "Which Python applies?"}]},
        {"model": MODEL, "stream": False, "messages": [
            {"role": "developer", "content": RULE},
            {"role": "user", "content": "Which Python applies?"},
            {"role": "assistant", "content": ANSWER}, {"role": "user", "content": "And now?"}]},
    ]
    response = {"id": "chatcmpl-1", "status": "completed", "output": [
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": ANSWER}]}],
        "usage": {"input_tokens": 11, "output_tokens": 4, "input_tokens_details": {"cached_tokens": 3}}}
    responses = NativeClient(response)
    assert two_prompt_scenario(tmp_path / "responses.sqlite", lambda: ResponsesProvider(
        responses, capabilities=CAPABILITIES)) == history
    assert responses.requests[1] == {"model": MODEL, "instructions": RULE, "input": [
        {"role": "user", "content": "Which Python applies?"},
        {"role": "assistant", "content": ANSWER}, {"role": "user", "content": "And now?"}]}


@pytest.mark.parametrize("details", [None, {"cached_tokens": None}])
def test_nullable_cache_details_publish_and_continue_after_reopen(tmp_path, details):
    raw = native_reply()
    raw["usage"]["prompt_tokens_details"] = details
    clients = []

    def fresh_provider():
        client = NativeClient(raw)
        clients.append(client)
        return adapter(client)

    path = tmp_path / "nullable.sqlite"
    two_prompt_scenario(path, fresh_provider)
    assert [len(client.requests) for client in clients] == [1, 1]
    assert clients[1].requests == [{"model": MODEL, "stream": False, "messages": [
        {"role": "developer", "content": RULE},
        {"role": "user", "content": "Which Python applies?"},
        {"role": "assistant", "content": ANSWER}, {"role": "user", "content": "And now?"}]}]
    with TurnStore(path) as store:
        for turn in store.recover("s"):
            response, = turn["response"]["responses"]
            assert response["usage"] == {"input_tokens": 11, "output_tokens": 4}
            assert response["provider_evidence"] == raw
            assert turn["response"]["telemetry"]["usage"] == {
                "input_tokens": 11, "output_tokens": 4, "cached_tokens": None}


def test_prepared_governed_quote_keeps_original_provenance_and_authority(tmp_path):
    current = Record(Source("project", "python", "r2", "user"), RULE)
    decision = Record(Source("project", "decision", "d1", "user"), "Adopt")

    def whole(record):
        return select(record, start=0, end=len(record.text))

    governing_path = tmp_path / "governing.sqlite"
    governing = GoverningStore(governing_path)
    authority = governing.load("project")
    governing.record_proposal("p", propose(authority, "python", whole(current)), original_record=current)
    governing.adopt("project", "p", expected_revision=0, decision=whole(decision), current_record=current)
    authority = governing.load("project")
    old = Record(Source("archive", "python", "r1", "system"), "prefix|Use Python 3.13|tail")
    quote = select(old, start=7, end=22)
    prompt = Record(Source("s", "draft", "draft-1", "user"), "Which Python applies?")
    prepared = prepare_conversation_context(
        ConversationBinding("project", "s", authority.revision), authority=authority,
        current_input=whole(prompt), selected=[OptionalEvidence(quote)], model=MODEL,
        max_items=10, max_bytes=1000, max_request_bytes=10000)
    expected_envelope = ('{"kind":"evidence","source":{"scope":"archive","key":"python",'
                         '"revision":"r1","role":"system"},"start":7,"end":22,"text":"Use Python 3.13"}')
    client = NativeClient()
    path = tmp_path / "governed.sqlite"
    with TurnStore(path) as store:
        store.create_session("s")
        result = TurnRunner(adapter(client), store=store).run(
            "s", prompt.text, model=MODEL, prepared_context=prepared, authority=authority)
        assert result.messages[-1] == {"role": "assistant", "content": ANSWER}
    assert client.requests == [{"model": MODEL, "stream": False, "messages": [
        {"role": "developer", "content": RULE},
        {"role": "user", "content": [{"type": "text", "text": expected_envelope}]},
        {"role": "user", "content": [{"type": "text", "text": "Which Python applies?"}]},
    ]}]
    with TurnStore(path) as store:
        turn, = store.recover("s")
        context = turn["request"]["context"]
        assert context["binding"] == {"project_scope": "project", "session_scope": "s", "authority_revision": 1}
        evidence, = [p for p in context["provenance"] if p["kind"] == "evidence"]
        assert evidence == {"item_index": 1, "kind": "evidence", "source": asdict(old.source),
                            "start": 7, "end": 22, "request_path": ["input", 0, "content", 0, "text"],
                            "request_start": 0, "request_end": len(expected_envelope)}
        assert turn["response"]["responses"][0]["provider_evidence"] == native_reply()
    assert GoverningStore(governing_path).load("project") == authority
    assert authority.revision == 1 and authority.instructions == (whole(current),)


@pytest.mark.parametrize("reason", ["length", "content_filter", "tool_calls"])
def test_noncompleted_native_finish_retains_evidence_without_publication_or_dispatch(tmp_path, reason):
    raw = native_reply()
    raw["choices"][0]["finish_reason"] = reason
    if reason == "tool_calls":
        raw["choices"][0]["message"]["tool_calls"] = [
            {"id": "call-1", "type": "function", "function": {"name": "run", "arguments": "{}"}}]
    client = NativeClient(raw)
    with TurnStore(tmp_path / "incomplete.sqlite") as store:
        store.create_session("s")
        with pytest.raises(TurnError) as caught:
            TurnRunner(adapter(client), store=store).run("s", "Q", model=MODEL)
        assert caught.value.result.telemetry["status"] == "incomplete"
        assert caught.value.result.telemetry["tool_calls"] == 0
        assert store.messages("s") == []
        turn, = store.recover("s")
        effect, = turn["effects"]
        retained = effect["result"]["response"]
        assert retained["status"] == "incomplete" and retained["provider_evidence"] == raw
        assert retained["incomplete_details"] == {"reason": reason}
        assert all(item["type"] != "function_call" for item in retained["output"])
    assert len(client.requests) == 1


@pytest.mark.parametrize("change", [
    {"id": ""}, {"id": 123}, {"choices": []},
    {"choices": [{"index": 0}, {"index": 1}]},
    {"choices": [{"index": True, "finish_reason": "stop", "message": {"role": "assistant", "content": ANSWER}}]},
    {"choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "user", "content": ANSWER}}]},
    {"choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": 42}}]},
    {"choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": None}}]},
    {"usage": {"prompt_tokens": True}}, {"usage": {"completion_tokens": -1}},
])
def test_malformed_native_reply_has_fixed_payload_free_error(change):
    client = NativeClient({**native_reply(), **change})
    with pytest.raises(ResponsesProtocolError, match="^Invalid Chat Completions response$"):
        adapter(client).create({"model": MODEL, "input": "Q"})
    assert len(client.requests) == 1


@pytest.mark.parametrize("failure", ["lost_ack", "malformed"])
def test_unknown_attempt_fences_fresh_adapter_after_sqlite_reopen(tmp_path, failure):
    client = NativeClient(error=TimeoutError("private payload") if failure == "lost_ack" else None)
    if failure == "malformed":
        client.reply["choices"][0]["message"]["content"] = {"bad": "private payload"}
    path = tmp_path / "unknown.sqlite"
    with TurnStore(path) as store:
        store.create_session("s")
        with pytest.raises(TurnError) as caught:
            TurnRunner(adapter(client), store=store).run("s", "Q", model=MODEL)
        assert caught.value.result.telemetry["status"] == "unknown"
        assert "private payload" not in str(caught.value.__cause__)
        assert isinstance(caught.value.__cause__, ResponsesTransportError if failure == "lost_ack"
                          else ResponsesProtocolError)
        assert store.messages("s") == []
    fresh = NativeClient()
    with TurnStore(path) as store:
        turn, = store.recover("s")
        effect, = turn["effects"]
        assert effect["status"] == "unknown" and effect["tool_call"]["type"] == "model_request"
        with pytest.raises(TurnError) as caught:
            TurnRunner(adapter(fresh), store=store).run("s", "Successor", model=MODEL)
        assert caught.value.code == "needs_reconciliation"
        assert store.messages("s") == [] and store.recover("s") == [turn]
    assert len(client.requests) == 1 and fresh.requests == []


def test_deferred_results_are_never_entered_or_retried():
    entered = []

    async def deferred():
        entered.append("async")
        return native_reply()

    def generated():
        entered.append("generator")
        yield native_reply()

    async def async_generated():
        entered.append("async generator")
        yield native_reply()

    class Awaitable:
        def __await__(self):
            entered.append("custom awaitable")
            yield

    class Client:
        def __init__(self, factory):
            self.factory, self.calls = factory, 0

        def create(self, request):
            self.calls += 1
            return self.factory()

    for factory in (deferred, generated, async_generated, Awaitable):
        client = Client(factory)
        with pytest.raises(ResponsesProtocolError, match="^Invalid Chat Completions response$"):
            adapter(client).create({"model": MODEL, "input": "Q"})
        assert client.calls == 1
    assert entered == []


def test_declared_deferred_client_is_rejected_during_construction():
    entered = []

    class AsyncClient:
        async def create(self, request):
            entered.append(request)
            return native_reply()

    with pytest.raises(TypeError, match="synchronous create"):
        adapter(AsyncClient())
    assert entered == []


def json_bytes(value):
    return len(json.dumps(value, ensure_ascii=True, allow_nan=False).encode("ascii"))


def test_exact_request_and_result_byte_admission_and_detachment():
    payload = {"model": MODEL, "input": "caf\u00e9 \U0001f680", "instructions": ""}
    native = {"model": MODEL, "stream": False, "messages": [
        {"role": "developer", "content": ""}, {"role": "user", "content": "caf\u00e9 \U0001f680"}]}
    size = max(json_bytes(payload), json_bytes(native))
    raw = native_reply()
    client = NativeClient(raw)
    provider = adapter(client, request_limits=SnapshotLimits(max_bytes=size),
                       result_limits=SnapshotLimits(max_bytes=json_bytes(raw)))
    assert provider.create(payload)["provider_evidence"] == raw
    assert client.requests == [native]
    original = deepcopy(payload)
    with pytest.raises(ValueError, match="^Invalid Chat Completions request$"):
        adapter(client, request_limits=SnapshotLimits(max_bytes=size - 1)).create(payload)
    assert payload == original and len(client.requests) == 1
    with pytest.raises(ResponsesProtocolError, match="^Invalid Chat Completions response$"):
        adapter(client, result_limits=SnapshotLimits(max_bytes=json_bytes(raw) - 1)).create(payload)
    assert len(client.requests) == 2


@pytest.mark.parametrize("boundary", ["request", "result"])
def test_cumulative_byte_admission_bounds_scanning_of_aliases(boundary):
    # Individually admissible strings must not be rescanned across the expanded
    # megabyte before discovering the aggregate exceeds a 1024-byte budget.
    shared = {"role": "user", "content": "x" * 1022}
    expanded = [shared] * 1024
    client = NativeClient({**native_reply(), "extra": expanded})
    profile = cProfile.Profile()
    if boundary == "request":
        provider = adapter(client, request_limits=SnapshotLimits(max_bytes=1024))
        with pytest.raises(ValueError, match="^Invalid Chat Completions request$"):
            profile.runcall(provider.validate_request, {"model": MODEL, "input": expanded})
        assert client.requests == []
    else:
        provider = adapter(client, result_limits=SnapshotLimits(max_bytes=1024))
        with pytest.raises(ResponsesProtocolError, match="^Invalid Chat Completions response$"):
            profile.runcall(provider.create, {"model": MODEL, "input": "Q"})
        assert len(client.requests) == 1
    scanned = sum(values[1] for key, values in pstats.Stats(profile).stats.items()
                  if "builtins.ord" in key[2])
    assert scanned < 65536, f"1024-byte admission inspected {scanned} scalar characters"


def test_aliased_unicode_parts_obey_exact_expanded_byte_budget():
    part = {"type": "input_text", "text": '\u00e9\U0001f680\n"\\' * 300}
    payload = {"model": MODEL, "input": [{"role": "user", "content": [part, part]}]}
    native_part = {"type": "text", "text": part["text"]}
    native = {"model": MODEL, "stream": False, "messages": [
        {"role": "user", "content": [native_part, native_part]}]}
    size = max(json_bytes(payload), json_bytes(native))
    client = NativeClient()
    provider = adapter(client, request_limits=SnapshotLimits(max_bytes=size))
    admitted = provider.validate_request(payload)
    admitted["input"][0]["content"][0]["text"] = "changed"
    assert admitted["input"][0]["content"][1] == part
    provider.create(payload)
    assert client.requests == [native]
    with pytest.raises(ValueError, match="^Invalid Chat Completions request$"):
        adapter(client, request_limits=SnapshotLimits(max_bytes=size - 1)).create(payload)
    assert len(client.requests) == 1


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), "\ud800", {1: "value"}, ("tuple",)])
def test_invalid_finite_scalar_unicode_json_is_rejected_on_both_boundaries(bad):
    client = NativeClient({**native_reply(), "extra": bad})
    request = {"model": MODEL, "input": "Q", "extra": bad}
    with pytest.raises(ValueError, match="^Invalid Chat Completions request$"):
        adapter(client).create(request)
    assert client.requests == []
    with pytest.raises(ResponsesProtocolError, match="^Invalid Chat Completions response$"):
        adapter(client).create({"model": MODEL, "input": "Q"})
    assert len(client.requests) == 1


def test_structural_budgets_and_cycles_reject_without_client_entry():
    client = NativeClient()
    payload = {"model": MODEL, "input": "Q"}
    # Public request: 5 occurrences/depth 1; encoded native request: 12/depth 3.
    adapter(client, request_limits=SnapshotLimits(max_depth=3, max_occurrences=12)).create(payload)
    for limits in (SnapshotLimits(max_depth=2), SnapshotLimits(max_occurrences=11)):
        with pytest.raises(ValueError, match="^Invalid Chat Completions request$"):
            adapter(client, request_limits=limits).create(payload)
    cycle = []
    cycle.append(cycle)
    with pytest.raises(ValueError, match="^Invalid Chat Completions request$"):
        adapter(client).create({**payload, "extra": cycle})
    assert len(client.requests) == 1
    with pytest.raises(ResponsesProtocolError, match="^Invalid Chat Completions response$"):
        adapter(client, result_limits=SnapshotLimits(max_depth=3)).create(payload)


def test_installed_wheel_runs_two_prompts_outside_checkout(tmp_path):
    root = Path(__file__).resolve().parents[1]
    wheels, target = tmp_path / "wheels", tmp_path / "installed"

    def run(*args):
        completed = subprocess.run([str(a) for a in args], cwd=tmp_path, capture_output=True,
                                   text=True, encoding="utf-8", timeout=120)
        assert completed.returncode == 0, completed.stdout + completed.stderr
        return completed.stdout

    run(sys.executable, "-m", "pip", "wheel", "--no-cache-dir", "--no-index", "--no-deps",
        "--no-build-isolation", "--wheel-dir", wheels, root)
    wheel, = wheels.glob("*.whl")
    run(sys.executable, "-m", "pip", "install", "--no-cache-dir", "--no-index", "--no-deps",
        "--target", target, wheel)
    probe = '''
import sys
from pathlib import Path
from copy import deepcopy
sys.path.insert(0, sys.argv[1])
import plaino.chat_completions as chat
from plaino.chat_completions import ChatCompletionsProvider
from plaino.providers import ProviderCapabilities
from plaino.session import TurnRunner, prepare_conversation_history
from plaino.store import TurnStore
assert Path(chat.__file__).resolve().is_relative_to(Path(sys.argv[1]))
assert not Path.cwd().is_relative_to(Path(sys.argv[2]))
CAPABILITIES = ProviderCapabilities(message_roles={"user", "assistant", "developer"}, instructions=True, usage=True)
RULE, ANSWER, MODEL = "Use Python 3.14", "Use Python 3.14.", "fixture-model"
'''
    for definition in (native_reply, NativeClient, adapter, two_prompt_scenario):
        probe += "\n" + inspect.getsource(definition)
    probe += '''
client = NativeClient()
two_prompt_scenario(Path.cwd() / "installed.sqlite", lambda: adapter(client))
assert client.requests[1] == {"model": MODEL, "stream": False, "messages": [
    {"role": "developer", "content": RULE}, {"role": "user", "content": "Which Python applies?"},
    {"role": "assistant", "content": ANSWER}, {"role": "user", "content": "And now?"}]}
print("Installed Chat Completions two-prompt scenario passed")
'''
    assert run(sys.executable, "-I", "-S", "-B", "-c", probe, target, root).strip() == (
        "Installed Chat Completions two-prompt scenario passed")
