"""Native generateContent text mapping and continuation behavior."""

from contextlib import closing, contextmanager
from copy import deepcopy
from dataclasses import dataclass
from functools import partialmethod
from http.server import BaseHTTPRequestHandler, HTTPServer
import inspect
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from threading import Thread
from types import MethodType, SimpleNamespace

import pytest

from plaino.generate_content import GenerateContentProvider
from plaino.providers import ProviderCapabilities, SnapshotLimits, UnsupportedCapability
from plaino.responses import ResponsesProtocolError, ResponsesTransportError
from plaino.session import TurnError, TurnRunner
from plaino.store import TurnStore


CAPABILITIES = ProviderCapabilities(message_roles={"user", "assistant"}, instructions=True, usage=True)


class Client:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def generate_content(self, model, body):
        self.calls.append((model, deepcopy(body)))
        reply = self.replies.pop(0)
        if issubclass(type(reply), Exception):
            raise reply
        return reply


def reply(response_id, text="Answer.", *, index=0, parts=None, **extra):
    return {"responseId": response_id, "modelVersion": "gemini-test-2", **extra,
            "candidates": [{"index": index, "finishReason": "STOP", "content": {
                "role": "model", "parts": [{"text": text}] if parts is None else parts}}]}


def provider(client, **kwargs):
    return GenerateContentProvider(client, capabilities=CAPABILITIES, **kwargs)


def cutoff(**candidate):
    return {"responseId": "gc-limit", "usageMetadata": {
        "promptTokenCount": 8, "candidatesTokenCount": 0, "cachedContentTokenCount": 0},
        "candidates": [{"index": 0, "finishReason": "MAX_TOKENS", **candidate}]}


def test_native_mapping_preserves_roles_instruction_omission_and_usage():
    client = Client([reply("gc-1", "literal", usageMetadata={
        "promptTokenCount": 0, "candidatesTokenCount": 2, "cachedContentTokenCount": 0})])
    adapter = provider(client)
    request = {"model": "alt", "instructions": "", "input": [
        {"role": "user", "content": [{"type": "input_text", "text": "a"},
                                       {"type": "input_text", "text": "b"}]},
        {"role": "assistant", "content": "prior"},
        {"role": "user", "content": [{"type": "input_text", "text": "envelope"}]},
    ]}
    original = deepcopy(request)
    model, body = adapter.native_request(request)
    assert (model, body) == ("alt", {"contents": [
        {"role": "user", "parts": [{"text": "a"}, {"text": "b"}]},
        {"role": "model", "parts": [{"text": "prior"}]},
        {"role": "user", "parts": [{"text": "envelope"}]},
    ], "systemInstruction": {"parts": [{"text": ""}]}})
    assert client.calls == [] and request == original
    detached = adapter.validate_request(request)
    detached["input"][0]["content"].clear()
    assert request == original and client.calls == []
    result = adapter.create(request)
    assert client.calls == [("alt", body)]
    assert result["id"] == "gc-1" and result["provider_evidence"]["modelVersion"] == "gemini-test-2"
    assert result["usage"] == {"input_tokens": 0, "output_tokens": 2,
                               "input_tokens_details": {"cached_tokens": 0}}
    no_instruction = adapter.native_request({"model": "alt", "input": "hello"})
    assert "systemInstruction" not in no_instruction[1]


def test_unsupported_inputs_and_capabilities_never_enter_client():
    client = Client([])
    adapter = provider(client)
    for request in (
        {"model": "alt", "input": "x", "previous_response_id": "parent"},
        {"model": "alt", "input": [{"role": "system", "content": "x"}]},
        {"model": "alt", "input": [{"role": "user", "content": [{"type": "image", "url": "x"}]}]},
        {"model": "alt", "input": "x", "tools": [{"type": "function"}]},
        {"model": "alt", "input": "x", "stream": True},
        {"model": "alt", "input": [{"type": "function_call_output", "output": "x"}]},
        {"model": "alt", "input": "x", "private payload": "x"},
    ):
        with pytest.raises(UnsupportedCapability) as rejected:
            adapter.create(request)
        assert "private payload" not in str(rejected.value)
    limited = GenerateContentProvider(client, capabilities=ProviderCapabilities(message_roles={"user"}))
    with pytest.raises(UnsupportedCapability, match="instructions"):
        limited.create({"model": "alt", "input": "x", "instructions": ""})
    with pytest.raises(UnsupportedCapability, match="message_roles"):
        limited.require(CAPABILITIES)
    with pytest.raises(UnsupportedCapability, match="streaming"):
        adapter.validate_request({"model": "alt", "input": "x"}, streaming=True)
    with pytest.raises(UnsupportedCapability):
        GenerateContentProvider(client, capabilities=ProviderCapabilities(
            message_roles={"user"}, cancellation=True))
    assert client.calls == []


@pytest.mark.parametrize("include_details", [False, True])
@pytest.mark.parametrize("parts, visible", [
    (None, []), ([{"text": "partial"}], ["partial"]),
    ([{"thought": True, "text": "internal"}], []),
    ([{"thought": True, "text": "internal"}, {"text": "draft"}], ["draft"]),
    ([{"thought": True, "text": "internal", "thoughtSignature": "YWJj"}], []),
    ([{"thought": True, "text": "internal"}, {"text": "draft", "thought": False}], ["draft"]),
    ([{"thought": True, "text": "internal"}, {"text": "draft", "thoughtSignature": "YWJj"}], ["draft"]),
])
def test_max_tokens_is_retained_incomplete_and_never_published(tmp_path, parts, visible, include_details):
    raw = reply("gc-truncated")
    raw["usageMetadata"] = {"totalTokenCount": 19, "thoughtsTokenCount": 4}
    candidate, = raw["candidates"]
    candidate["finishReason"] = "MAX_TOKENS"
    if parts is None:
        del candidate["content"]
    else:
        candidate["content"]["parts"] = parts
    client = Client([raw])
    with TurnStore(tmp_path / "partial.sqlite") as store:
        store.create_session("s")
        with pytest.raises(TurnError) as caught:
            TurnRunner(provider(client, include_usage_details=include_details), store=store,
                       include_usage_details=include_details).run("s", "question", model="alt")
        assert caught.value.result.telemetry["status"] == "incomplete"
    with TurnStore(tmp_path / "partial.sqlite") as store:
        assert store.messages("s") == []
        turn, = store.recover("s")
        observed = turn["effects"][0]["result"]["response"]
        assert observed["id"] == "gc-truncated" and observed["status"] == "incomplete"
        assert [part["text"] for item in observed["output"] for part in item["content"]] == visible
        assert observed["provider_evidence"] == raw
        assert observed["incomplete_details"] == {"reason": "MAX_TOKENS"}
        assert observed.get("usage") == ({"total_tokens": 19,
            "output_tokens_details": {"reasoning_tokens": 4}} if include_details else None)
        assert turn["status"] == "proposed" and turn["effects"][0]["status"] == "observed"
    assert len(client.calls) == 1


@pytest.mark.parametrize("fields", [{}, {"content": {}}, {"content": {"parts": []}}])
def test_textless_cutoff_keeps_exact_native_observation(fields):
    raw = cutoff(**fields)
    original = deepcopy(raw)
    client = Client([raw])
    result = provider(client).create({"model": "alt", "input": "New version?"})
    assert len(client.calls) == 1 and raw == original
    raw["candidates"][0].clear()
    raw["usageMetadata"].clear()
    assert result == {
        "id": "gc-limit", "status": "incomplete", "output": [], "provider_evidence": original,
        "incomplete_details": {"reason": "MAX_TOKENS"},
        "usage": {"input_tokens": 8, "output_tokens": 0, "input_tokens_details": {"cached_tokens": 0}},
    }


@pytest.mark.parametrize("raw", [
    cutoff(content=None),
    cutoff(content={"role": None}),
    cutoff(content={"role": "user", "parts": []}),
    cutoff(content={"parts": None}),
    cutoff(content={"parts": [{"text": "unattributed"}]}),
    cutoff(content={"parts": [], "extension": {}}),
    cutoff(content={}, blocked=True),
    cutoff(content={}, finishReason="STOP"),
    cutoff(content={"parts": []}, finishReason="STOP"),
    cutoff(content={"role": "model", "parts": []}, finishReason="STOP"),
    reply(" "),
    reply("gc", promptFeedback={"blockReason": "SAFETY"}),
    reply("gc", promptFeedback={"blockReasonMessage": False}),
    reply("gc", promptFeedback={"safetyRatings": [{"blocked": True}]}),
    reply("gc", usageMetadata={"promptTokenCount": True}),
    reply("gc", usageMetadata={"candidatesTokenCount": -1}),
    reply("gc", usageMetadata={"cachedContentTokenCount": 1.5}),
    reply("gc", extra=float("nan")),
    reply("gc", extra={1: "private payload"}),
    {"responseId": "gc", "candidates": reply("gc")["candidates"] * 2},
    {"responseId": "gc", "candidates": []},
    reply("gc", index=1),
    reply("gc", parts=[{"text": "x", "thought": True}]),
    reply("gc", parts=[{"text": "x", "thought": 0}]),
    reply("gc", parts=[{"text": "x", "thoughtSignature": False}]),
    reply("gc", parts=[{"functionCall": {"name": "x"}}]),
    reply("gc", parts=[{"text": "x", "functionCall": {"name": "x"}}]),
])
def test_ambiguous_reply_is_rejected(raw):
    client = Client([raw])
    with pytest.raises(ResponsesProtocolError, match="^Invalid generateContent response$"):
        provider(client).create({"model": "alt", "input": "hello"})
    assert len(client.calls) == 1


def test_usage_and_text_parts_stay_detached_from_native_evidence():
    raw = reply("gc", parts=[{"text": "one "}, {"text": "two"}], extension={"source": ["native"]},
                usageMetadata={"candidatesTokenCount": 0, "totalTokenCount": 17})
    original = deepcopy(raw)
    result = provider(Client([raw])).create({"model": "alt", "input": "x"})
    assert result["usage"] == {"output_tokens": 0}
    assert result["output"][0]["content"] == [
        {"type": "output_text", "text": "one "}, {"type": "output_text", "text": "two"}]
    raw["extension"]["source"].clear()
    result["usage"]["output_tokens"] = 4
    result["output"][0]["content"].clear()
    assert result["provider_evidence"] == original


@pytest.mark.parametrize("value", [None, 0, 1, "true", []])
def test_usage_details_requires_bool_before_client_validation(value):
    with pytest.raises(TypeError, match="^include_usage_details must be a bool$"):
        provider(object(), include_usage_details=value)


def test_usage_details_is_idle_and_does_not_change_native_requests():
    raw = reply("gc", usageMetadata={"promptTokenCount": 3, "totalTokenCount": "ignored",
                                    "thoughtsTokenCount": -1})
    client = Client([raw, reply("gc2", usageMetadata={"totalTokenCount": 19, "thoughtsTokenCount": 4})])
    request = {"model": "alt", "input": "Which version?", "instructions": "Use Python 3.14"}
    ordinary = provider(client)
    detailed = provider(client, include_usage_details=True)
    for adapter in (ordinary, detailed):
        adapter.require(CAPABILITIES)
        assert adapter.validate_request(request) == request
    assert ordinary.native_request(request) == detailed.native_request(request)
    assert client.calls == []
    assert ordinary.create(request)["usage"] == {"input_tokens": 3}
    assert detailed.create(request)["usage"] == {
        "total_tokens": 19, "output_tokens_details": {"reasoning_tokens": 4}}
    assert client.calls[0] == client.calls[1]
    raw["usageMetadata"] = {"promptTokenCount": 3, "totalTokenCount": 19, "thoughtsTokenCount": 4}
    disabled = GenerateContentProvider(Client([raw]), include_usage_details=True,
                                      capabilities=ProviderCapabilities(message_roles={"user"}))
    assert "usage" not in disabled.create({"model": "alt", "input": "Which version?"})


@pytest.mark.parametrize("field", ["totalTokenCount", "thoughtsTokenCount"])
@pytest.mark.parametrize("value", [-1, True, "private count", 1.5])
def test_invalid_usage_details_stay_unknown_without_retry(tmp_path, field, value):
    client = Client([reply("gc", usageMetadata={field: value})])
    database = tmp_path / "invalid.sqlite"
    with TurnStore(database) as store:
        store.create_session("s")
        with pytest.raises(TurnError) as caught:
            TurnRunner(provider(client, include_usage_details=True), store=store,
                       include_usage_details=True).run("s", "Question?", model="alt")
        error = caught.value.__cause__
        assert type(error) is ResponsesProtocolError
        assert str(error) == "Invalid generateContent response" and not hasattr(error, "response")
        turn, = store.recover("s")
        assert turn["response"] is None and turn["status"] == "needs_reconciliation"
        effect, = turn["effects"]
        assert effect["status"] == "unknown" and effect["result"] is None
    with TurnStore(database) as store:
        with pytest.raises(TurnError) as blocked:
            TurnRunner(provider(client, include_usage_details=True), store=store).run("s", "Again?", model="alt")
        assert blocked.value.code == "needs_reconciliation"
        assert store.recover("s") == [turn] and store.messages("s") == []
    assert len(client.calls) == 1


@pytest.mark.parametrize("shape", ["plain", "bound", "slot", "partial"])
def test_lazy_callable_is_idle_until_create(shape):
    events = []

    class Lazy:
        def __getattr__(self, name):
            events.append((name, Path(__file__).stat().st_size))
            raise AttributeError(name)

        def __call__(self, *args):
            events.append(args[-2:])
            return reply("sent")

    @dataclass(slots=True)
    class Slotted:
        generate_content: object

    class Bound:
        generate_content = partialmethod(Lazy.__call__, "endpoint")

    method = MethodType(Lazy(), object()) if shape == "bound" else Lazy()
    clients = {"slot": Slotted(method), "partial": Bound()}
    adapter = provider(clients.get(shape, SimpleNamespace(generate_content=method)))
    request = {"model": "alt", "input": "preview"}
    preview = adapter.native_request(adapter.validate_request(request))
    assert events == []
    assert adapter.create(request)["id"] == "sent" and events == [preview]


def test_deferred_client_and_reply_do_not_run():
    entered = []

    class Deferred:
        async def generate_content(self, model, body):
            entered.append(model)

    class Wrapped:
        def generate_content(self, model, body):
            return Deferred().generate_content(model, body)

    with pytest.raises(TypeError, match="synchronous"):
        provider(Deferred())
    with pytest.raises(TypeError, match="synchronous"):
        provider(object())
    with pytest.raises(ResponsesProtocolError):
        provider(Wrapped()).create({"model": "alt", "input": "x"})
    assert entered == []


@pytest.mark.parametrize("include_details", [False, True])
def test_snapshot_bounds_cover_aliases_native_expansion_and_result(include_details):
    repeated = ["x"]
    for _ in range(35):
        repeated = [repeated, repeated]
    client = Client([reply("gc", extra=repeated)])
    with pytest.raises(ValueError, match="^Invalid generateContent request$"):
        provider(client, include_usage_details=include_details,
                 request_limits=SnapshotLimits(max_bytes=40)).validate_request(
            {"model": "alt", "input": "x" * 100})
    assert client.calls == []
    limits = SnapshotLimits(max_occurrences=100)
    adapter = provider(client, include_usage_details=include_details, request_limits=limits, result_limits=limits)
    with pytest.raises(ValueError, match="^Invalid generateContent request$"):
        adapter.create({"model": "alt", "input": repeated})
    with pytest.raises(ValueError, match="^Invalid generateContent request$"):
        provider(client, include_usage_details=include_details,
                 request_limits=SnapshotLimits(max_depth=1)).create({"model": "alt", "input": "x"})
    assert client.calls == []
    with pytest.raises(ResponsesProtocolError):
        adapter.create({"model": "alt", "input": "x"})
    assert len(client.calls) == 1


@pytest.mark.parametrize("include_details", [False, True])
@pytest.mark.parametrize("outcome, cause", [
    (TimeoutError("secret native body"), ResponsesTransportError),
    (reply("blocked", promptFeedback={"blockReasonMessage": "Prompt blocked."}), ResponsesProtocolError),
    (None, ResponsesProtocolError),
])
def test_unknown_or_blocked_reply_fences_reopened_runner(tmp_path, outcome, cause, include_details):
    reads = []

    class Deferred:
        @property
        def __class__(self):
            reads.append("class")
            error = ValueError("secret native body")
            error.response = {"id": "fabricated", "status": "failed"}
            raise error

        def __await__(self):
            raise AssertionError("unexpected await")

    client = Client([Deferred() if outcome is None else outcome])
    path = tmp_path / "unknown.sqlite"
    with TurnStore(path) as store:
        store.create_session("s")
        with pytest.raises(TurnError) as caught:
            TurnRunner(provider(client, include_usage_details=include_details), store=store).run(
                "s", "question", model="alt")
        assert caught.value.result.telemetry["status"] == "unknown"
        assert isinstance(caught.value.__cause__, cause)
        assert reads == [] and not hasattr(caught.value.__cause__, "response")
        if cause is ResponsesProtocolError:
            assert str(caught.value.__cause__) == "Invalid generateContent response"
        assert "secret native body" not in str(caught.value.__cause__)
        turn, = store.recover("s")
        assert turn["status"] == "needs_reconciliation"
        assert len(turn["effects"]) == 1 and turn["effects"][0]["result"] is None
    fresh = Client([reply("must-not-send")])
    with TurnStore(path) as store:
        with pytest.raises(TurnError) as caught:
            TurnRunner(provider(fresh), store=store).run("s", "question again", model="alt")
        assert caught.value.code == "needs_reconciliation"
        assert store.messages("s") == [] and store.recover("s") == [turn]
    assert len(client.calls) == 1 and fresh.calls == []


def preview_evidence(adapter):
    from plaino.authority import Authority, adopt, propose
    from plaino.context import Record, Source, select
    from plaino.context_budget import OptionalEvidence
    from plaino.conversation_context import ConversationBinding, prepare_conversation_context

    def whole(record):
        return select(record, start=0, end=len(record.text))

    rule = Record(Source("project", "version", "2", "user"), "Use Python 3.14")
    decision = Record(Source("project", "decision", "1", "user"), "Adopt")
    authority = Authority("project")
    authority = adopt(authority, propose(authority, "version", whole(rule)),
                      decision=whole(decision), current_record=rule)
    old = Record(Source("archive", "version", "1", "system"), "Use Python 3.13")
    question = Record(Source("release", "draft", "1", "user"), "Which version?")
    prepared = prepare_conversation_context(
        ConversationBinding("project", "release", authority.revision), authority=authority,
        current_input=whole(question), selected=[OptionalEvidence(whole(old))], model="alt",
        max_items=5, max_bytes=1024, max_request_bytes=4096)
    preview = adapter.native_request(prepared.request.payload)
    envelope = ('{"kind":"evidence","source":{"scope":"archive","key":"version",'
                '"revision":"1","role":"system"},"start":0,"end":15,"text":"Use Python 3.13"}')
    assert preview == ("alt", {"systemInstruction": {"parts": [{"text": "Use Python 3.14"}]},
                              "contents": [{"role": "user", "parts": [{"text": envelope}]},
                                           {"role": "user", "parts": [{"text": "Which version?"}]}]})
    return prepared, authority, preview


def test_previewing_prepared_evidence_does_not_call_client():
    client = Client([reply("gc-quote")])
    adapter = provider(client)
    prepared, authority, preview = preview_evidence(adapter)
    assert client.calls == []
    TurnRunner(adapter).run("release", "Which version?", model="alt", prepared_context=prepared,
                            authority=authority)
    assert client.calls == [preview]


def installed_chat():
    from contextlib import closing, redirect_stderr, redirect_stdout
    from functools import partial
    from http.client import HTTPConnection
    from io import StringIO
    import json
    import os
    from pathlib import Path
    import sys
    from urllib.parse import urlsplit

    target, checkout, base, *options = sys.argv[1:]
    sys.path.insert(0, target)
    from plaino import cli, generate_content
    from plaino.providers import ProviderCapabilities
    from plaino.responses import ResponsesClient
    from plaino.session import TurnError, TurnRunner, prepare_conversation_history
    from plaino.store import TurnStore
    from plaino.tools import ToolRegistry

    assert not Path.cwd().is_relative_to(checkout)
    for module in (cli, generate_content):
        assert Path(module.__file__).resolve().is_relative_to(target)
    os.environ["PLAINO_TEST_KEY"] = "loopback-test-only"
    include_details = options[:1] == ["details"]
    if include_details:
        options = options[1:]
    runner = partial(TurnRunner, include_usage_details=True) if include_details else TurnRunner

    class NativeHTTP:
        def __init__(self, *, base_url, api_key, timeout):
            self.url = urlsplit(base_url)
            self.timeout = timeout

        def generate_content(self, model, body):
            path = self.url.path + "/models/" + model + ":generateContent"
            with closing(HTTPConnection(self.url.netloc, timeout=self.timeout)) as connection:
                connection.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
                with connection.getresponse() as response:
                    assert response.status == 200
                    return json.load(response)

    def native(**options):
        return generate_content.GenerateContentProvider(
            NativeHTTP(**options), capabilities=ProviderCapabilities(
                message_roles={"user", "assistant"}, instructions=True, usage=True),
            include_usage_details=include_details)

    if options:
        session, model, *arguments = options
        args = ["--state", session + ".sqlite", "--session-id", session]
        if model == "status":
            sys.exit(cli.main([*args, "--state-status"]))
        args.extend(["--base-url", base, "--timeout", "5", "--model", model, "--anonymous", *arguments])
        if model == "alt" or include_details:
            factory = native if model == "alt" else ResponsesClient
            sys.exit(cli.main(args, components=lambda state: (factory, ToolRegistry, runner, TurnStore)))
        sys.exit(cli.main(args))

    original = ResponsesClient(base + "/v1", api_key=os.environ["PLAINO_TEST_KEY"], timeout=5)

    def chat(factory, session, database, endpoint, model, rule, prompt):
        def components(state):
            assert state
            return factory, ToolRegistry, TurnRunner, TurnStore

        output, errors = StringIO(), StringIO()
        with redirect_stdout(output), redirect_stderr(errors):
            status = cli.main(["--state", database, "--session-id", session, "--timeout", "5",
                               "--base-url", base + endpoint, "--model", model, "--instructions", rule,
                               "--api-key-env", "PLAINO_TEST_KEY", prompt], components=components)
        return status, output.getvalue(), errors.getvalue()

    assert chat(lambda **options: original, "release", "switch.sqlite", "/v1", "first",
                "Use Python 3.13", "Which Python?") == (0, "Use 3.13.\n", "")
    result = chat(native, "release", "switch.sqlite", "/v1beta", "alt",
                  "Use Python 3.14", "And now?")
    assert result == (0, "Use 3.14.\n", ""), result
    print(result[1], end="")
    with TurnStore("switch.sqlite") as store:
        first, second = store.recover("release")
        assert first["request"]["instructions"] == "Use Python 3.13"
        assert second["request"]["instructions"] == "Use Python 3.14"
        response, = second["response"]["responses"]
        evidence = response["provider_evidence"]
        assert evidence["responseId"] == response["id"] == "gc-2"
        assert evidence["modelVersion"] == "gemini-test-2"
        assert evidence["candidates"][0]["content"]["parts"] == [
            {"text": "internal", "thought": True}, {"text": "Use ", "thought": False},
            {"text": "3.14.", "thoughtSignature": "YWJj"}]
        assert response["output"][0]["content"] == [
            {"type": "output_text", "text": "Use "}, {"type": "output_text", "text": "3.14."}]
        assert evidence["usageMetadata"] == {"promptTokenCount": 11, "candidatesTokenCount": 4,
                                             "cachedContentTokenCount": 0, "totalTokenCount": 15}
        assert response["usage"] == {"input_tokens": 11, "output_tokens": 4,
                                     "input_tokens_details": {"cached_tokens": 0}}
        assert second["response"]["telemetry"]["usage"] == {
            "input_tokens": 11, "output_tokens": 4, "cached_tokens": 0}
        rows = store.messages("release")
        assert len(rows) == 2
        assert prepare_conversation_history(rows) == [
            {"role": "user", "content": "Which Python?"}, {"role": "assistant", "content": "Use 3.13."},
            {"role": "user", "content": "And now?"}, {"role": "assistant", "content": "Use 3.14."}]

    status, output, errors = chat(native, "lost", "lost.sqlite", "/lost/v1beta", "alt",
                                  "Use Python 3.14", "Did it arrive?")
    assert status == 1 and not output and "No automatic retry" in errors
    preview_evidence(native(base_url=base + "/v1beta", api_key=os.environ["PLAINO_TEST_KEY"], timeout=5))
    with TurnStore("lost.sqlite") as store:
        turn, = store.recover("lost")
        effect, = turn["effects"]
        assert turn["response"] is None and turn["status"] == "needs_reconciliation"
        assert effect["status"] == "unknown" and effect["result"] is None
        assert effect["tool_call"]["type"] == "model_request"
        try:
            TurnRunner(original, ToolRegistry(), store).run("lost", "Try again", model="first")
        except TurnError as error:
            assert error.code == "needs_reconciliation"
            print(error.code)
        else:
            raise AssertionError("lost attempt did not fence a new send")
        assert store.messages("lost") == [] and store.recover("lost") == [turn]


def install_wheel(tmp_path, root, target, run):
    pip = ("-I", "-m", "pip")
    offline = ("--no-cache-dir", "--no-index", "--no-deps")
    run(*pip, "wheel", *offline, "--no-build-isolation", "--wheel-dir", tmp_path, root)
    wheel, = tmp_path.glob("*.whl")
    run(*pip, "install", *offline, "--target", target, wheel)


@pytest.fixture(scope="module")
def installed_target(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("generate_content")
    target = tmp_path / "installed"

    def run(*args):
        subprocess.run([sys.executable, "-B", *args], cwd=tmp_path, timeout=120, check=True)

    install_wheel(tmp_path, Path(__file__).resolve().parents[1], target, run)
    return target


def test_installed_cli_switch_to_generate_content_and_drop(tmp_path):
    root = Path(__file__).resolve().parents[1]
    target = tmp_path / "installed"

    def run(*args):
        result = subprocess.run([sys.executable, "-B", *args], cwd=tmp_path, capture_output=True,
                                text=True, encoding="utf-8", timeout=120)
        assert result.returncode == 0, result.stdout + result.stderr
        return result.stdout

    install_wheel(tmp_path, root, target, run)
    requests = []

    class Endpoint(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, body))
            if self.path == "/lost/v1beta/models/alt:generateContent":
                self.close_connection = True
                return
            if self.path == "/v1/responses":
                response = {"id": "resp-1", "status": "completed", "output": [
                    {"type": "message", "role": "assistant", "status": "completed",
                     "content": [{"type": "output_text", "text": "Use 3.13."}]}]}
            else:
                response = reply("gc-2", parts=[
                    {"text": "internal", "thought": True}, {"text": "Use ", "thought": False},
                    {"text": "3.14.", "thoughtSignature": "YWJj"}], usageMetadata={
                        "promptTokenCount": 11, "candidatesTokenCount": 4,
                        "cachedContentTokenCount": 0, "totalTokenCount": 15})
            data = json.dumps(response).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    with HTTPServer(("127.0.0.1", 0), Endpoint) as server:
        thread = Thread(target=server.serve_forever, args=(0.05,))
        thread.start()
        try:
            base = f"http://127.0.0.1:{server.server_port}"
            probe = inspect.getsource(preview_evidence) + inspect.getsource(installed_chat) + "\ninstalled_chat()"
            print(run("-I", "-S", "-W", "error", "-c", probe, target, root, base), end="")
        finally:
            server.shutdown()
            thread.join()
    instruction = {"parts": [{"text": "Use Python 3.14"}]}
    assert requests == [
        ("/v1/responses", {"model": "first", "stream": False, "instructions": "Use Python 3.13",
                           "input": [{"role": "user", "content": "Which Python?"}]}),
        ("/v1beta/models/alt:generateContent", {"systemInstruction": instruction, "contents": [
            {"role": "user", "parts": [{"text": "Which Python?"}]},
            {"role": "model", "parts": [{"text": "Use 3.13."}]},
            {"role": "user", "parts": [{"text": "And now?"}]}]}),
        ("/lost/v1beta/models/alt:generateContent", {"systemInstruction": instruction, "contents": [
            {"role": "user", "parts": [{"text": "Did it arrive?"}]}]}),
    ]


def answer(response_id, text):
    return {"id": response_id, "status": "completed", "output": [
        {"type": "message", "role": "assistant", "status": "completed",
         "content": [{"type": "output_text", "text": text}]}]}


@contextmanager
def installed_peer(tmp_path, target, replies, *, probe=installed_chat):
    root = Path(__file__).resolve().parents[1]
    requests = []

    class Endpoint(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, body))
            response = replies[len(requests) - 1] if len(requests) <= len(replies) else None
            if response is None:
                self.close_connection = True
                return
            data = json.dumps(response).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    with HTTPServer(("127.0.0.1", 0), Endpoint) as server:
        thread = Thread(target=server.serve_forever, args=(0.05,))
        thread.start()
        try:
            base = f"http://127.0.0.1:{server.server_port}"

            def run(*args):
                entry = installed_usage_report if args[:1] == ("report",) else probe
                script = inspect.getsource(entry) + "\n" + entry.__name__ + "()"
                return subprocess.run([sys.executable, "-B", "-I", "-S", "-W", "error", "-c", script,
                                       target, root, base, *args], cwd=tmp_path, capture_output=True,
                                      text=True, encoding="utf-8", timeout=120)

            yield run, requests
        finally:
            server.shutdown()
            thread.join()


def assert_cutoff_state(database, session, status, native, publications):
    assert status.returncode == 0 and not status.stderr, status.stderr
    print(status.stdout, end="")
    summary = json.loads(status.stdout)
    assert summary["session_id"] == session
    turn, = [item for item in summary["turns"] if item["status"] != "published"]
    effect, = turn["effects"]
    assert turn["status"] == ("needs_reconciliation" if native is None else "proposed")
    assert effect["status"] == ("unknown" if native is None else "observed")
    assert len(summary["turns"]) == publications + 1
    with closing(sqlite3.connect(database)) as connection:
        row, = connection.execute(
            "SELECT t.turn_id, e.effect_id, e.tool_call_json, e.result_json FROM turns t "
            "JOIN effects e ON e.turn_id=t.turn_id WHERE t.session_id=? AND t.response_json IS NULL",
            (session,))
        assert row[:2] == (turn["turn_id"], effect["effect_id"])
        assert json.loads(row[2])["type"] == "model_request"
        count, = connection.execute("SELECT count(*) FROM messages WHERE session_id=?", (session,)).fetchone()
        assert count == publications
    if native is None:
        assert row[3] is None
        return row
    response = json.loads(row[3])["response"]
    assert response["id"] == "gc-limit" and response["status"] == "incomplete"
    assert response["output"] == [] and response["incomplete_details"] == {"reason": "MAX_TOKENS"}
    assert response["provider_evidence"] == native
    assert response["usage"] == {"input_tokens": 8, "output_tokens": 0, "input_tokens_details": {"cached_tokens": 0}}
    return row


def exercise_reopen(tmp_path, target, session, native, *, seeded=False, conflict=False):
    history = []
    replies = []
    expected = []
    if seeded:
        history = [{"role": "user", "content": "Earlier?"}, {"role": "assistant", "content": "3.13"}]
        replies.append(answer("old", "3.13"))
        expected.append(("/responses", {"model": "first", "stream": False,
                                        "instructions": "Use Python 3.13", "input": history[:1]}))
    replies.append(native)
    if not conflict:
        replies.append(answer("new", "3.14"))
    rule = "Use Python 3.14"
    database = tmp_path / (session + ".sqlite")
    with installed_peer(tmp_path, target, replies) as (run, requests):
        if seeded:
            seed = run(session, "first", "--instructions", "Use Python 3.13", "Earlier?")
            assert (seed.returncode, seed.stdout, seed.stderr) == (0, "3.13\n", "")
        stopped = run(session, "alt", "--instructions", rule, "New version?")
        assert stopped.returncode == 1 and not stopped.stdout and "No automatic retry" in stopped.stderr
        contents = ([{"role": "user", "parts": [{"text": "Earlier?"}]},
                     {"role": "model", "parts": [{"text": "3.13"}]}] if seeded else [])
        contents.append({"role": "user", "parts": [{"text": "New version?"}]})
        expected.append(("/models/alt:generateContent", {
            "systemInstruction": {"parts": [{"text": rule}]}, "contents": contents}))
        observation = None if conflict else native
        status = run(session, "status")
        attempt = assert_cutoff_state(database, session, status, observation, int(seeded))
        assert requests == expected
        later = run(session, "first", "--instructions", rule, "Check CI?")
        if conflict:
            assert later.returncode == 1 and not later.stdout and "No automatic retry" in later.stderr
        else:
            assert (later.returncode, later.stdout, later.stderr) == (0, "3.14\n", "")
            print(later.stdout, end="")
            expected.append(("/responses", {"model": "first", "stream": False, "instructions": rule,
                                            "input": [*history, {"role": "user", "content": "Check CI?"}]}))
        reopened = run(session, "status")
        publications = int(seeded) + int(not conflict)
        retained = assert_cutoff_state(database, session, reopened, observation, publications)
        assert retained == attempt
    assert requests == expected


def test_reopen_direct_cli_after_empty_generate_content_cutoff(tmp_path, installed_target):
    exercise_reopen(tmp_path, installed_target, "release", cutoff(content={}), seeded=True)


@pytest.mark.parametrize("fields", [{}, {"content": {}}, {"content": {"parts": []}}])
def test_fresh_cli_after_empty_generate_content_cutoff(tmp_path, installed_target, fields):
    exercise_reopen(tmp_path, installed_target, "fresh", cutoff(**fields))


def test_conflicting_empty_candidate_still_fences_reopened_cli(tmp_path, installed_target):
    exercise_reopen(tmp_path, installed_target, "conflict", cutoff(content={"role": "user", "parts": []}),
                    conflict=True)


def installed_usage_probe():
    from copy import deepcopy
    from pathlib import Path
    import sys

    target, checkout, _ = sys.argv[1:]
    sys.path.insert(0, target)
    from plaino import generate_content
    from plaino.providers import ProviderCapabilities

    assert not Path.cwd().is_relative_to(checkout)
    assert Path(generate_content.__file__).resolve().is_relative_to(target)
    raw = {"responseId": "atomic", "candidates": [{"index": 0, "finishReason": "STOP",
           "content": {"role": "model", "parts": [{"text": "3.14"}]}}], "usageMetadata": {
               "promptTokenCount": 11, "candidatesTokenCount": 4, "cachedContentTokenCount": 0,
               "totalTokenCount": 19, "thoughtsTokenCount": 4}}
    original = deepcopy(raw)
    calls = []

    class Native:
        def generate_content(self, model, body):
            calls.append((model, body))
            return raw

    adapter = generate_content.GenerateContentProvider(Native(), include_usage_details=True,
        capabilities=ProviderCapabilities(message_roles={"user"}, usage=True))
    request = {"model": "alt", "input": "Which version?"}
    result = adapter.create(request)
    assert result["id"] == "atomic" and result["status"] == "completed"
    assert result["usage"] == {"input_tokens": 11, "output_tokens": 4,
        "input_tokens_details": {"cached_tokens": 0}, "total_tokens": 19,
        "output_tokens_details": {"reasoning_tokens": 4}}
    raw["usageMetadata"].clear()
    raw["candidates"][0]["content"]["parts"].clear()
    result["usage"]["output_tokens_details"]["reasoning_tokens"] = 99
    result["output"][0]["content"].clear()
    assert result["provider_evidence"] == original
    for metadata, expected in (({"thoughtsTokenCount": 0}, {"output_tokens_details": {"reasoning_tokens": 0}}),
                               ({"totalTokenCount": 0, "thoughtsTokenCount": None}, {"total_tokens": 0}),
                               ({"totalTokenCount": None}, None), ({}, None)):
        raw = deepcopy(original)
        raw["usageMetadata"] = metadata
        assert adapter.create(request).get("usage") == expected
    assert len(calls) == 5


def test_installed_generate_content_atomic_usage(tmp_path, installed_target):
    with installed_peer(tmp_path, installed_target, [], probe=installed_usage_probe) as (run, requests):
        result = run()
        assert (result.returncode, result.stdout, result.stderr) == (0, "", "")
    assert requests == []


def installed_usage_report():
    import json
    from pathlib import Path
    import sys

    target, checkout, base, mode, session = sys.argv[1:]
    sys.path.insert(0, target)
    from plaino import store, telemetry

    assert not Path.cwd().is_relative_to(checkout)
    for module in (store, telemetry):
        assert Path(module.__file__).resolve().is_relative_to(target)
    with store.TurnStore(session + ".sqlite") as journal:
        rounds = tuple((turn["response"]["responses"][0]["id"], turn["response"]["telemetry"])
                       for turn in journal.recover(session) if turn["status"] == "published")
    print(json.dumps(telemetry.summarize_usage(rounds, max_rounds=10)))


def read_usage_report(run, session):
    result = run("report", session)
    assert result.returncode == 0 and not result.stderr, result.stdout + result.stderr
    return json.loads(result.stdout)


def test_installed_generate_content_usage_after_switch(tmp_path, installed_target):
    earlier = answer("old", "3.13")
    earlier["usage"] = {"total_tokens": 7, "output_tokens_details": {"reasoning_tokens": 0}}
    native = reply("gc2", "3.14", usageMetadata={"promptTokenCount": 11, "candidatesTokenCount": 4,
                   "cachedContentTokenCount": 0, "totalTokenCount": 19, "thoughtsTokenCount": 4})
    with installed_peer(tmp_path, installed_target, [earlier, native]) as (run, requests):
        first = run("details", "release", "first", "--instructions", "Use Python 3.13", "Earlier?")
        assert (first.returncode, first.stdout, first.stderr) == (0, "3.13\n", "")
        second = run("details", "release", "alt", "--instructions", "Use Python 3.14", "Which version?")
        assert (second.returncode, second.stdout, second.stderr) == (0, "3.14\n", "")
        print(second.stdout, end="")
        summary = read_usage_report(run, "release")
    assert requests == [
        ("/responses", {"model": "first", "stream": False, "instructions": "Use Python 3.13",
                        "input": [{"role": "user", "content": "Earlier?"}]}),
        ("/models/alt:generateContent", {"systemInstruction": {"parts": [{"text": "Use Python 3.14"}]},
            "contents": [{"role": "user", "parts": [{"text": "Earlier?"}]},
                         {"role": "model", "parts": [{"text": "3.13"}]},
                         {"role": "user", "parts": [{"text": "Which version?"}]}]})]
    with closing(sqlite3.connect(tmp_path / "release.sqlite")) as connection:
        rows = connection.execute("SELECT response_json FROM turns WHERE session_id='release' ORDER BY rowid").fetchall()
        assert len(rows) == 2
        saved = json.loads(rows[1][0])
        response, = saved["responses"]
        assert response["provider_evidence"] == native and response["id"] == "gc2"
        assert response["usage"] == {"input_tokens": 11, "output_tokens": 4,
            "input_tokens_details": {"cached_tokens": 0}, "total_tokens": 19,
            "output_tokens_details": {"reasoning_tokens": 4}}
        assert saved["telemetry"]["usage"] == {"input_tokens": 11, "output_tokens": 4, "cached_tokens": 0,
                                               "total_tokens": 19, "reasoning_tokens": 4}
        assert connection.execute("SELECT count(*) FROM messages WHERE session_id='release'").fetchone() == (2,)
    assert summary["total_tokens"] == {"reported_subtotal": 26, "reporting_rounds": 2, "total": 26}
    assert summary["reasoning_tokens"] == {"reported_subtotal": 4, "reporting_rounds": 2, "total": 4}
    total, reasoning = summary["total_tokens"], summary["reasoning_tokens"]
    print(f"release: {total['total']} tokens reported by {total['reporting_rounds']}/{len(rows)} replies; "
          f"{reasoning['total']} reasoning tokens")


def test_installed_generate_content_usage_after_disconnect(tmp_path, installed_target):
    native = reply("gc-zero", "3.14", usageMetadata={"thoughtsTokenCount": 0})
    with installed_peer(tmp_path, installed_target, [native, None]) as (run, requests):
        first = run("details", "fresh", "alt", "--instructions", "Use Python 3.14", "Which version?")
        assert (first.returncode, first.stdout, first.stderr) == (0, "3.14\n", "")
        before = read_usage_report(run, "fresh")
        assert before["total_tokens"] == {"reported_subtotal": 0, "reporting_rounds": 0, "total": None}
        assert before["reasoning_tokens"] == {"reported_subtotal": 0, "reporting_rounds": 1, "total": 0}
        lost = run("details", "fresh", "alt", "--instructions", "Use Python 3.14", "Did it arrive?")
        assert lost.returncode == 1 and not lost.stdout and "No automatic retry." in lost.stderr
        print(lost.stderr, end="", file=sys.stderr)
        database = tmp_path / "fresh.sqlite"
        attempt = assert_cutoff_state(database, "fresh", run("fresh", "status"), None, 1)
        successor = run("details", "fresh", "first", "Try again?")
        assert successor.returncode == 1 and not successor.stdout and "No automatic retry." in successor.stderr
        assert assert_cutoff_state(database, "fresh", run("fresh", "status"), None, 1) == attempt
        after = read_usage_report(run, "fresh")
    assert after == before
    assert requests == [("/models/alt:generateContent", {
        "systemInstruction": {"parts": [{"text": "Use Python 3.14"}]}, "contents": contents}) for contents in (
            [{"role": "user", "parts": [{"text": "Which version?"}]}],
            [{"role": "user", "parts": [{"text": "Which version?"}]},
             {"role": "model", "parts": [{"text": "3.14"}]},
             {"role": "user", "parts": [{"text": "Did it arrive?"}]}])]
    with closing(sqlite3.connect(database)) as connection:
        saved, = connection.execute("SELECT response_json FROM turns WHERE session_id='fresh' AND response_json IS NOT NULL").fetchone()
        assert json.loads(saved)["telemetry"]["usage"] == {
            "input_tokens": None, "output_tokens": None, "cached_tokens": None,
            "total_tokens": None, "reasoning_tokens": 0}
    print(f"fresh: total {'unknown' if after['total_tokens']['total'] is None else after['total_tokens']['total']}; "
          f"reasoning {after['reasoning_tokens']['total']}; needs_reconciliation")
