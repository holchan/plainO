"""Behavioral checks use the real registry and explicit deterministic providers."""

import json
import math
import os
import subprocess
import sys
import threading
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from plaino.session import MemoryTurnStore, ToolObservations, TurnError, TurnRunner
from plaino.tools import ToolRegistry


class Client:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.requests = []

    def create(self, payload):
        self.requests.append(deepcopy(payload))
        response = next(self.responses)
        if isinstance(response, BaseException):
            raise response
        return response


def response(identifier, *output, status="completed"):
    return {"id": identifier, "status": status, "output": list(output),
            "usage": {"input_tokens": 17, "output_tokens": 5}, "model": "observed-model"}


def call(call_id="lookup-42", name="lookup", arguments='{"order":42}'):
    return {"type": "function_call", "id": "provider-item", "call_id": call_id,
            "name": name, "arguments": arguments}


def message(text):
    return {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]}


def registry(handler=lambda order: {"order": order, "status": "shipped"}):
    observations = ToolObservations()
    tools = ToolRegistry(observe=observations)
    tools.observations = observations
    tools.register("lookup", "Look up an order", {
        "type": "object", "properties": {"order": {"type": "integer"}},
        "required": ["order"], "additionalProperties": False,
    }, handler)
    return tools


def runner(client, tools=None, store=None, **kwargs):
    return TurnRunner(client, tools, store,
                      tool_observations=getattr(tools, "observations", None), **kwargs)


def events(store):
    return store.events("support")


def attempts(store, name):
    return [event for event in events(store) if event["type"] == "attempt" and event["data"]["name"] == name]


@pytest.fixture(params=["memory", "sqlite"])
def message_store(request, tmp_path):
    if request.param == "memory":
        yield MemoryTurnStore()
    else:
        from plaino.store import TurnStore

        with TurnStore(tmp_path / "messages.sqlite") as store:
            store.create_session("support")
            yield store


def test_direct_chat_is_one_payload_request_and_preserves_original_response():
    raw = response("r1", message("Hello"))
    client, store = Client(raw), MemoryTurnStore()
    result = runner(client, store=store, clock=iter([10, 10.25, 11, 12]).__next__).run(
        "support", "Hi", model="requested-model")
    assert client.requests == [{"model": "requested-model", "input": [{"role": "user", "content": "Hi"}]}]
    assert result.response_ids == ("r1",)
    assert result.responses == (raw,)
    assert result.output == (message("Hello"),)
    assert result.messages == ({"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"})
    assert result.telemetry == {"model": "requested-model", "tool_calls": 0,
                                "response_count": 1, "status": "completed", "response_ids": ["r1"],
                                "time_to_first_response_seconds": 0.25,
                                "total_latency_seconds": 2.0, "timing_error": None,
                                "usage": {"input_tokens": 17, "output_tokens": 5, "cached_tokens": None}}
    assert [event["type"] for event in events(store)] == ["proposal", "attempt", "observation", "published"]
    publication = json.loads(store.messages("support")[0]["content"])
    assert publication["responses"] == [raw]
    assert publication["telemetry"]["total_latency_seconds"] == 1.0
    assert publication["telemetry"]["model"] != publication["responses"][0]["model"]


def test_representative_order_lookup_advertises_definitions_and_correlates_multiple_calls():
    store, effects = MemoryTurnStore(), []

    def lookup(order):
        assert attempts(store, "lookup")[-1]["data"]["arguments"] == json.dumps({"order": order}, separators=(",", ":"))
        model_evidence = [event for event in events(store) if event["type"] == "observation"]
        assert model_evidence[0]["data"]["response"]["id"] == "r1"
        effects.append(order)
        return {"status": "shipped", "order": order}

    tools = registry(lookup)
    client = Client(response("r1", call(), call("lookup-43", arguments='{"order":43}')),
                    response("r2", message("Both orders shipped.")))
    result = runner(client, tools, store).run("support", "Where are orders 42 and 43?")
    assert effects == [42, 43]
    assert client.requests[0]["tools"] == tools.specifications()
    assert client.requests[1]["tools"] == tools.specifications()
    assert client.requests[1]["previous_response_id"] == "r1"
    assert client.requests[1]["input"] == [
        {"type": "function_call_output", "call_id": "lookup-42", "output": '{"status":"shipped","order":42}'},
        {"type": "function_call_output", "call_id": "lookup-43", "output": '{"status":"shipped","order":43}'},
    ]
    assert result.response_ids == ("r1", "r2")
    assert result.telemetry["tool_calls"] == 2
    assert [event["type"] for event in events(store)] == [
        "proposal", "attempt", "observation", "attempt", "observation", "attempt",
        "observation", "attempt", "observation", "published",
    ]


def test_history_uses_published_text_and_detaches_result_evidence():
    store = MemoryTurnStore()
    result = runner(Client(response("r1", message("Shipped"))), store=store).run("support", "Where is order 42?")
    result.messages[-1]["content"] = "forged message"
    result.output[-1]["content"][0]["text"] = "forged evidence"
    result.responses[0]["output"][0]["content"][0]["text"] = "forged response"
    result.telemetry["response_ids"].clear()
    result.telemetry["usage"]["input_tokens"] = 999
    exposed = store.messages("support")
    exposed[0]["content"] = "forged history"
    exposed_events = store.events("support")
    exposed_events[-1]["data"]["messages"].clear()
    client = Client(response("r2", message("Tomorrow")))
    runner(client, store=store).run("support", "When will it arrive?")
    assert client.requests[0]["input"] == [
        {"role": "user", "content": "Where is order 42?"},
        {"role": "assistant", "content": "Shipped"},
        {"role": "user", "content": "When will it arrive?"},
    ]
    original = events(store)[-5]["data"]
    assert original["responses"][0]["output"][0]["content"][0]["text"] == "Shipped"
    assert original["telemetry"]["usage"]["input_tokens"] == 17


@pytest.mark.parametrize("missing", [False, True])
def test_direct_telemetry_sums_only_reported_usage_across_tool_continuations(missing):
    first = response("r1", call())
    first["usage"] = {"input_tokens": 10, "output_tokens": 0,
                      "input_tokens_details": {"cached_tokens": 8},
                      "private_metadata": "private-usage"}
    second = response("r2", message("private-response-text"))
    second["usage"] = {"output_tokens": 3, "input_tokens_details": {"cached_tokens": 0}}
    if not missing:
        second["usage"]["input_tokens"] = 20
    result = runner(Client(first, second), registry(),
                    clock=iter([20, 20, 24, 25, 26]).__next__).run("support", "private-prompt")
    assert result.telemetry["usage"] == {
        "input_tokens": None if missing else 30, "output_tokens": 3, "cached_tokens": 8}
    assert result.telemetry["time_to_first_response_seconds"] == 0
    assert result.telemetry["total_latency_seconds"] == 6
    assert result.telemetry["response_count"] == 2
    assert result.telemetry["tool_calls"] == 1
    assert result.telemetry["model"] == "gpt-4.1"
    encoded = json.dumps(result.telemetry, allow_nan=False)
    assert "private-" not in encoded
    assert "observed-model" not in encoded
    second["usage"]["output_tokens"] = 999
    assert result.telemetry["usage"]["output_tokens"] == 3


@pytest.mark.parametrize("usage", [None, {}, {"input_tokens": None, "input_tokens_details": None}])
def test_missing_provider_usage_remains_unknown(usage):
    raw = response("r1", message("Hello"))
    raw["usage"] = usage
    result = runner(Client(raw)).run("support", "Hi")
    assert result.telemetry["usage"] == {
        "input_tokens": None, "output_tokens": None, "cached_tokens": None}


@pytest.mark.parametrize("usage", [
    [], "private-malformed-usage", {"input_tokens_details": []},
    {"input_tokens": True}, {"input_tokens": -1}, {"output_tokens": 1.5},
    {"output_tokens": "3"}, {"input_tokens_details": {"cached_tokens": False}},
    {"input_tokens_details": {"cached_tokens": -2}},
])
def test_malformed_usage_stops_before_tools_and_preserves_original_observation(usage):
    raw = response("r1", call())
    raw["usage"] = usage
    effects, store = [], MemoryTurnStore()
    client = Client(raw)
    with pytest.raises(TurnError) as caught:
        runner(client, registry(lambda order: effects.append(order)), store,
               clock=iter([10, 11, 12]).__next__).run("support", "lookup")
    failure = caught.value
    assert failure.code == failure.result.telemetry["status"] == "invalid_usage"
    assert failure.result.responses == (raw,)
    assert failure.result.telemetry["response_count"] == 1
    assert failure.result.telemetry["time_to_first_response_seconds"] == 1
    assert failure.result.telemetry["total_latency_seconds"] == 2
    assert failure.pending_observation is None
    assert events(store)[-1]["data"]["response"] == raw
    assert effects == store.messages("support") == []
    assert len(client.requests) == 1
    assert "private-malformed-usage" not in str(failure)
    assert "private-malformed-usage" not in json.dumps(failure.result.telemetry)


@pytest.mark.parametrize("times,observed,published", [
    ([float("nan")], False, False),
    ([10, True], True, False),
    ([10, 9], True, False),
    ([10, float("inf")], True, False),
    ([10, "private-clock-value"], True, False),
    ([10, 10, 10**400], True, False),
    ([-1e308, 1e308], True, False),
    ([10, 11, 12, float("nan")], True, True),
])
def test_invalid_clock_is_visible_without_erasing_observations_or_publication(times, observed, published):
    raw, store = response("r1", message("Hello")), MemoryTurnStore()
    client = Client(raw)
    turn = runner(client, store=store, clock=iter(times).__next__)
    if published:
        result = turn.run("support", "Hi")
        assert result.telemetry["status"] == "completed"
        assert events(store)[-1]["type"] == "published"
    else:
        with pytest.raises(TurnError) as caught:
            turn.run("support", "Hi")
        result = caught.value.result
        assert caught.value.code == result.telemetry["status"] == "invalid_clock"
        assert store.messages("support") == []
    assert result.telemetry["timing_error"] == "invalid_clock"
    assert result.telemetry["total_latency_seconds"] is None
    assert len(client.requests) == int(observed)
    assert result.responses == ((raw,) if observed else ())
    if observed:
        assert events(store)[2]["data"]["response"] == raw
    json.dumps(result.telemetry, allow_nan=False)


def test_clock_exception_does_not_mask_ambiguous_request_or_enable_retry():
    def broken_clock():
        yield 10
        raise RuntimeError("private-clock-error")

    store, client = MemoryTurnStore(), Client(TimeoutError("private-provider-error"))
    with pytest.raises(TurnError) as caught:
        runner(client, store=store, clock=broken_clock().__next__).run("support", "Hi")
    assert isinstance(caught.value.__cause__, TimeoutError)
    assert caught.value.result.telemetry["status"] == "unknown"
    assert caught.value.result.telemetry["timing_error"] == "invalid_clock"
    assert caught.value.result.telemetry["time_to_first_response_seconds"] is None
    assert "private-" not in json.dumps(caught.value.result.telemetry)
    retry = Client(response("r2", message("Hi")))
    with pytest.raises(TurnError) as retried:
        runner(retry, store=store).run("support", "Hi")
    assert retried.value.result.telemetry["status"] == "needs_reconciliation"
    assert retry.requests == store.messages("support") == []


@pytest.mark.parametrize("kind", ["unknown", "invalid_arguments"])
def test_registry_validates_and_returns_correlated_errors_without_hidden_retry(kind):
    effects = []

    def handler(order):
        effects.append(order)
        raise RuntimeError("private handler contents")

    proposed = call(name="missing") if kind == "unknown" else call(arguments='{"order":"bad"}') if kind == "invalid_arguments" else call()
    client, store = Client(response("r1", proposed), response("r2", message("Unable to look up order."))), MemoryTurnStore()
    runner(client, registry(handler), store).run("support", "Where is order 42?")
    observed = client.requests[1]["input"][0]
    assert observed["call_id"] == "lookup-42"
    assert json.loads(observed["output"])["error"]["code"] == ("unknown_tool" if kind == "unknown" else kind)
    assert "private handler contents" not in observed["output"]
    assert effects == ([42] if kind == "handler_error" else [])


@pytest.mark.parametrize("failure", ["handler_error", "invalid_result"])
@pytest.mark.parametrize("retry_in_batch", [False, True])
def test_ambiguous_charge_fences_changed_ids_and_retains_unresolved_effect(failure, retry_in_batch):
    effects, store = [], MemoryTurnStore()

    def charge(order):
        effects.append(order)
        if failure == "handler_error":
            raise TimeoutError("lost acknowledgement")
        return object()

    first, retry = call("charge-1"), call("charge-2")
    client = Client(response("r1", first, retry) if retry_in_batch else response("r1", first),
                    response("r2", retry), response("r3", message("Charged twice")))
    with pytest.raises(TurnError) as caught:
        runner(client, registry(charge), store).run("support", "Charge order 42 once")
    assert effects == [42]
    assert len(client.requests) == 1
    assert caught.value.code == "needs_reconciliation"
    assert store.messages("support") == []
    assert caught.value.pending_observation["dispatch"]["phase"] == "failed"
    assert caught.value.pending_observation["dispatch"]["handler_started"] is True
    evidence = events(store)[-1]["data"]
    assert evidence["phase"] == "failed"
    assert json.loads(evidence["result"]["output"])["error"]["code"] == failure
    retry_client = Client(response("new-turn", call("charge-3")))
    with pytest.raises(TurnError) as retried:
        runner(retry_client, registry(charge), store).run("support", "Retry with a new ID")
    assert retried.value.code == "needs_reconciliation"
    assert retry_client.requests == []
    assert effects == [42]


def test_successful_error_shaped_handler_data_continues_and_publishes():
    value = {"error": {"code": "handler_error", "message": "application data"}}
    client, store = Client(response("r1", call()), response("r2", message("Handled"))), MemoryTurnStore()
    result = runner(client, registry(lambda order: value), store).run("support", "lookup")
    assert json.loads(client.requests[1]["input"][0]["output"]) == value
    assert result.telemetry["status"] == "completed"
    assert events(store)[-1]["type"] == "published"


@pytest.mark.parametrize("connected", [False, True])
def test_missing_observer_wiring_never_implies_success(connected):
    effects, store = [], MemoryTurnStore()
    tools = registry(lambda order: effects.append(order) or "shipped")
    client = Client(response("r1", call()))
    with pytest.raises(TurnError) as caught:
        TurnRunner(client, tools, store,
                   tool_observations=ToolObservations() if connected else None).run("support", "lookup")
    assert caught.value.code == ("needs_reconciliation" if connected else "missing_tool_observations")
    assert effects == ([42] if connected else [])
    assert len(client.requests) == 1
    assert len(attempts(store, "lookup")) == int(connected)
    assert store.messages("support") == []


def test_caller_reconciliation_allows_explicit_new_admission():
    store, effects = MemoryTurnStore(), []

    def charge(order):
        effects.append(order)
        raise TimeoutError()

    with pytest.raises(TurnError) as caught:
        runner(Client(response("r1", call())), registry(charge), store).run("support", "charge once")
    pending = caught.value.pending_observation
    # Only caller-owned evidence may settle the original effect; the runner
    # neither infers settlement from failure nor retries the dispatch.
    store.record_observation(caught.value.result.turn_id, pending["effect_id"],
                             {"reconciled": True, "charged": True})
    client = Client(response("r2", message("Your charge was confirmed.")))
    runner(client, store=store).run("support", "Confirm the reconciled charge")
    assert len(client.requests) == 1
    assert effects == [42]


def test_terminal_observer_failure_preserves_unknown_attempt_and_original_fact():
    effects, store, observations = [], MemoryTurnStore(), ToolObservations()

    def observer(event):
        observations(event)
        if event["phase"] == "failed":
            raise OSError("terminal delivery lost")

    def charge(order):
        effects.append(order)
        raise TimeoutError()

    tools = ToolRegistry(observe=observer)
    tools.register("lookup", "Charge", {"type": "object"}, charge)
    with pytest.raises(TurnError) as caught:
        TurnRunner(Client(response("r1", call())), tools, store,
                   tool_observations=observations).run("support", "charge")
    assert caught.value.__cause__.observation["handler_started"] is True
    assert observations.events()[-1]["phase"] == "failed"
    assert effects == [42]
    assert events(store)[-1]["type"] == "attempt"
    assert store.messages("support") == []


@pytest.mark.parametrize("across_continuation", [False, True])
def test_duplicate_call_id_fences_dispatch_even_with_registry_without_deduplication(
        message_store, across_continuation):
    class DispatchBoundary:
        def __init__(self):
            self.effects = []
            self.observations = ToolObservations()

        def specifications(self):
            return registry().specifications()

        def dispatch(self, item):
            self.effects.append(item["call_id"])
            result = {"type": "function_call_output", "call_id": item["call_id"], "output": "true"}
            self.observations({"phase": "completed", "call": item,
                               "result": result, "handler_started": True})
            return result

    tools, store = DispatchBoundary(), message_store
    responses = [response("r1", call()), response("r2", call())] if across_continuation else [response("r1", call(), call())]
    original = deepcopy(responses)
    client = Client(*responses)
    with pytest.raises(TurnError) as caught:
        runner(client, tools, store).run("support", "lookup")
    assert caught.value.code == "duplicate_call"
    assert tools.effects == (["lookup-42"] if across_continuation else [])
    assert len(attempts(store, "lookup")) == int(across_continuation)
    assert len(client.requests) == len(attempts(store, "responses.create")) == len(responses)
    assert [event["data"]["response"] for event in events(store)
            if event["type"] == "observation" and event["data"].get("type") == "model_response"] == original
    assert [event["type"] for event in events(store)] == (
        ["proposal", "attempt", "observation", "attempt", "observation", "attempt", "observation"]
        if across_continuation else ["proposal", "attempt", "observation"])
    assert caught.value.result.responses == tuple(original)
    assert caught.value.result.messages == ()
    assert responses == original
    assert store.messages("support") == []


@pytest.mark.parametrize("cancel_at", ["before_request", "provider_returns", "first_tool_completes"])
def test_cancellation_fences_every_effect_that_has_not_started(cancel_at):
    cancelled, effects, store = threading.Event(), [], MemoryTurnStore()

    class CancellingClient(Client):
        def create(self, payload):
            result = super().create(payload)
            if cancel_at == "provider_returns":
                cancelled.set()
            return result

    def lookup(order):
        effects.append(order)
        cancelled.set()
        return order

    if cancel_at == "before_request":
        cancelled.set()
    client = CancellingClient(response("r1", call(), call("lookup-43", arguments='{"order":43}')))
    with pytest.raises(TurnError) as caught:
        runner(client, registry(lookup), store).run("support", "lookup", cancel=cancelled)
    assert caught.value.code == "cancelled"
    assert caught.value.result.telemetry["status"] == "cancelled"
    assert effects == ([42] if cancel_at == "first_tool_completes" else [])
    assert len(client.requests) == (0 if cancel_at == "before_request" else 1)
    assert store.messages("support") == []


@pytest.mark.parametrize("status", ["incomplete", "queued", "in_progress", "failed", "cancelled", None])
def test_unfinished_responses_neither_publish_nor_dispatch(status):
    effects, store = [], MemoryTurnStore()
    raw = response("unfinished", message("Partial"), call(), status=status)
    with pytest.raises(TurnError) as caught:
        runner(Client(raw), registry(lambda order: effects.append(order)), store).run("support", "lookup")
    assert caught.value.code == "unfinished_response"
    assert caught.value.result.telemetry["status"] == (
        "provider_error" if status == "failed" else "cancelled" if status == "cancelled" else
        "invalid_response" if status is None else "incomplete")
    assert caught.value.result.telemetry["usage"] == {
        "input_tokens": 17, "output_tokens": 5, "cached_tokens": None}
    assert math.isfinite(caught.value.result.telemetry["total_latency_seconds"])
    assert (0 <= caught.value.result.telemetry["time_to_first_response_seconds"]
            <= caught.value.result.telemetry["total_latency_seconds"])
    assert caught.value.result.responses == (raw,)
    assert events(store)[-1]["data"]["response"] == raw
    assert effects == store.messages("support") == []


@pytest.mark.parametrize("malformed", [
    {"status": "completed", "output": []},
    {"id": "r", "status": "completed", "output": "wrong"},
    {"id": "r", "status": "completed", "output": [None]},
])
def test_invalid_provider_envelope_is_retained_without_publication(malformed):
    store = MemoryTurnStore()
    with pytest.raises(TurnError) as caught:
        runner(Client(malformed), store=store).run("support", "Hi")
    assert caught.value.code == "invalid_response"
    assert caught.value.result.telemetry["status"] == "invalid_response"
    assert events(store)[-1]["data"]["response"] == malformed
    assert store.messages("support") == []


@pytest.mark.parametrize("invalid_fields,missing", [
    pytest.param({"role": "user"}, None, id="role-user"),
    pytest.param({"role": "system"}, None, id="role-system"),
    pytest.param({"role": "tool"}, None, id="role-tool"),
    pytest.param({}, "role", id="role-missing"),
    pytest.param({"status": "in_progress"}, None, id="status-in-progress"),
    pytest.param({"status": "incomplete"}, None, id="status-incomplete"),
    pytest.param({"status": "failed"}, None, id="status-failed"),
    pytest.param({"status": None}, None, id="status-null"),
    pytest.param({}, "content", id="content-missing"),
    pytest.param({"content": None}, None, id="content-null"),
    pytest.param({"content": "private-content"}, None, id="content-string"),
    pytest.param({"content": {}}, None, id="content-object"),
    pytest.param({"content": [None]}, None, id="part-null"),
    pytest.param({"content": ["private-part"]}, None, id="part-string"),
    pytest.param({"content": [[{"type": "output_text", "text": "private-nested"}]]},
                 None, id="part-list"),
    *[pytest.param({"content": [{"type": kind}]}, None, id=f"{kind}-missing")
      for kind in ("output_text", "refusal")],
    *[pytest.param({"content": [{"type": kind, field: value}]}, None,
                  id=f"{kind}-{label}")
      for kind, field in (("output_text", "text"), ("refusal", "refusal"))
      for label, value in (("null", None), ("number", 7), ("bool", False),
                           ("list", []), ("object", {}))],
])
@pytest.mark.parametrize("call_position", ["no-call", "before-call", "after-call"])
def test_invalid_message_rejects_entire_response_before_tools(
        message_store, invalid_fields, missing, call_position):
    bad = message("private-message-payload")
    bad.update(deepcopy(invalid_fields))
    if missing:
        bad.pop(missing)
    items = ([bad] if call_position == "no-call" else
             [bad, call()] if call_position == "before-call" else [call(), bad])
    # A valid message must not hide a later invalid message or become history.
    raw = response("rejected", message("private-valid-message"), *items)
    original = deepcopy(raw)
    effects, store = [], message_store
    tools = registry(lambda order: effects.append(order) or {"order": order})
    client = Client(raw)
    with pytest.raises(TurnError) as caught:
        runner(client, tools, store).run("support", "lookup")

    failure = caught.value
    assert failure.code == failure.result.telemetry["status"] == "invalid_response"
    assert "private-" not in str(failure)
    assert failure.__cause__ is None
    assert failure.pending_observation is None
    assert effects == []
    assert tools.observations.events() == []
    assert attempts(store, "lookup") == []
    assert len(client.requests) == len(attempts(store, "responses.create")) == 1
    assert "previous_response_id" not in client.requests[0]
    assert [event["type"] for event in events(store)] == ["proposal", "attempt", "observation"]
    assert events(store)[-1]["data"] == {"type": "model_response", "response": original}
    assert store.messages("support") == []
    assert failure.result.messages == ()
    assert failure.result.responses == (original,)
    assert failure.result.output == tuple(original["output"])
    assert failure.result.telemetry["tool_calls"] == 0
    assert raw == original
    raw["output"].clear()
    assert failure.result.responses == (original,)
    failure.result.responses[0]["output"].clear()
    failure.result.output[0]["content"][0]["text"] = "forged"
    assert events(store)[-1]["data"] == {"type": "model_response", "response": original}


@pytest.mark.parametrize("status", [None, "completed"], ids=["omitted-status", "completed"])
def test_valid_assistant_parts_preserve_exact_history_and_evidence(message_store, status):
    items = [
        message("Hello \u2603\n"),
        {"type": "message", "role": "assistant", "content": [
            {"type": "refusal", "refusal": "Cannot do that."}]},
        message(""),
        {"type": "message", "role": "assistant", "content": [
            {"type": "refusal", "refusal": ""}]},
        {"type": "message", "role": "assistant", "content": [
            {"type": "output_text", "text": "Before "},
            {"type": "future_content", "text": "private-unknown-text", "name": "lookup"},
            {"type": "refusal", "refusal": "after"}]},
        {"type": "message", "role": "assistant", "content": [
            {"type": "future_content", "text": "private-unknown-only", "name": "lookup"}]},
        {"type": "message", "role": "assistant", "content": []},
        {"type": "future_output", "role": "user", "status": "in_progress",
         "content": "private-unknown-output", "name": "lookup", "arguments": "{}"},
    ]
    if status is not None:
        for item in items:
            if item["type"] == "message":
                item["status"] = status
    raw = response("valid", *items)
    original = deepcopy(raw)
    effects, store = [], message_store
    client = Client(raw)
    result = runner(client, registry(lambda order: effects.append(order)), store).run("support", "Hi")
    expected = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello \u2603\n"},
        {"role": "assistant", "content": "Cannot do that."},
        {"role": "assistant", "content": ""},
        {"role": "assistant", "content": ""},
        {"role": "assistant", "content": "Before after"},
    ]
    assert list(result.messages) == expected
    assert result.responses == (original,)
    assert result.output == tuple(original["output"])
    assert raw == original
    assert effects == attempts(store, "lookup") == []
    assert len(client.requests) == 1
    publication = json.loads(store.messages("support")[0]["content"])
    assert publication["messages"] == expected
    assert publication["responses"] == [original]
    raw["output"].clear()
    assert result.responses == (original,)
    result.responses[0]["output"].clear()
    result.output[0]["content"][0]["text"] = "forged evidence"
    result.messages[-1]["content"] = "forged history"
    assert json.loads(store.messages("support")[0]["content"])["responses"] == [original]
    followup = Client(response("followup", message("Next")))
    runner(followup, store=store).run("support", "Continue")
    assert followup.requests[0]["input"] == [*expected, {"role": "user", "content": "Continue"}]


def test_message_rejection_keeps_observed_effects_from_earlier_rounds(message_store):
    first = response("first", message("Checking"), call())
    bad = {**message("private-invalid-message"), "role": "user"}
    rejected = response("rejected", call("never-dispatch"), bad)
    effects, store = [], message_store
    client = Client(first, rejected)
    with pytest.raises(TurnError) as caught:
        runner(client, registry(lambda order: effects.append(order) or "shipped"), store).run(
            "support", "lookup")
    assert caught.value.code == "invalid_response"
    assert effects == [42]
    assert len(client.requests) == 2
    assert client.requests[1]["previous_response_id"] == "first"
    assert [event["data"]["name"] for event in events(store) if event["type"] == "attempt"] == [
        "responses.create", "lookup", "responses.create"]
    assert [event["data"] for event in events(store) if event["type"] == "observation"] == [
        {"type": "model_response", "response": first},
        {"type": "function_call_output", "call_id": "lookup-42", "output": '"shipped"'},
        {"type": "model_response", "response": rejected},
    ]
    assert [event["type"] for event in events(store)] == [
        "proposal", "attempt", "observation", "attempt", "observation", "attempt", "observation"]
    assert caught.value.result.responses == (first, rejected)
    assert caught.value.result.telemetry["tool_calls"] == 1
    assert caught.value.result.messages == ()
    assert store.messages("support") == []


def test_sqlite_reopen_retains_rejected_message_observation_without_history(tmp_path):
    from plaino.store import TurnStore

    path = tmp_path / "rejected.sqlite"
    raw = response("rejected", call(), {**message("private-rejected-text"), "status": "incomplete"})
    original = deepcopy(raw)
    effects, client = [], Client(raw)
    with TurnStore(path) as store:
        store.create_session("support")
        with pytest.raises(TurnError) as caught:
            runner(client, registry(lambda order: effects.append(order)), store).run(
                "support", "private-rejected-user-input")
        assert caught.value.code == "invalid_response"
    assert effects == []
    assert len(client.requests) == 1
    raw["output"].clear()
    caught.value.result.responses[0]["output"].clear()

    with TurnStore(path) as reopened:
        assert reopened.messages("support") == []
        assert [event["type"] for event in events(reopened)] == ["proposal", "attempt", "observation"]
        assert events(reopened)[-1]["data"] == {"type": "model_response", "response": original}
        recovered, = reopened.recover("support")
        assert recovered["response"] is None
        effect, = recovered["effects"]
        assert effect["tool_call"]["type"] == "model_request"
        assert effect["status"] == "observed"
        assert effect["result"] == {"type": "model_response", "response": original}
        assert attempts(reopened, "lookup") == []

        followup = Client(response("accepted", message("Published answer")))
        runner(followup, store=reopened).run("support", "New question")
        assert followup.requests[0]["input"] == [{"role": "user", "content": "New question"}]

    with TurnStore(path) as reopened:
        followup = Client(response("next", message("Next answer")))
        runner(followup, store=reopened).run("support", "Continue")
        assert followup.requests[0]["input"] == [
            {"role": "user", "content": "New question"},
            {"role": "assistant", "content": "Published answer"},
            {"role": "user", "content": "Continue"},
        ]


@pytest.mark.parametrize("invalid_fields,missing", [
    *[pytest.param({}, field, id=f"missing-{field}")
      for field in ("call_id", "name", "arguments")],
    *[pytest.param({field: value}, None, id=f"{field}-{label}")
      for field in ("call_id", "name")
      for label, value in (("empty", ""), ("blank", " \t\n"), ("null", None),
                           ("number", 7), ("bool", True), ("list", []), ("object", {}))],
    *[pytest.param({"arguments": value}, None, id=f"arguments-{label}")
      for label, value in (("null", None), ("number", 7), ("bool", False),
                           ("list", []), ("object", {"private-argument-marker": 42}))],
    *[pytest.param({"status": value}, None, id=f"status-{value}")
      for value in (None, "", "in_progress", "incomplete", "queued", "failed", "cancelled", 7)],
])
def test_invalid_call_envelope_rejects_entire_batch_before_effects(
        message_store, invalid_fields, missing):
    proposed = call("private-call-id", "private-tool-name", '{"private-argument-marker":42}')
    proposed.update(deepcopy(invalid_fields))
    if missing:
        proposed.pop(missing)
    raw = response("rejected", call("private-before"), proposed,
                   call("private-after", arguments='{"order":43}'))
    original = deepcopy(raw)
    effects, store = [], message_store
    tools = registry(lambda order: effects.append(order) or order)
    client = Client(raw)
    with pytest.raises(TurnError) as caught:
        runner(client, tools, store).run("support", "lookup")
    failure = caught.value
    assert failure.code == "invalid_call"
    assert "private-" not in str(failure)
    assert "lookup" not in str(failure)
    assert failure.__cause__ is failure.pending_observation is None
    assert effects == tools.observations.events() == []
    assert [event["data"] for event in events(store)
            if event["type"] == "attempt" and event["data"]["type"] == "function_call"] == []
    assert len(client.requests) == len(attempts(store, "responses.create")) == 1
    assert "previous_response_id" not in client.requests[0]
    assert [event["type"] for event in events(store)] == ["proposal", "attempt", "observation"]
    assert events(store)[-1]["data"] == {"type": "model_response", "response": original}
    assert store.messages("support") == []
    assert failure.result.messages == ()
    assert failure.result.responses == (original,)
    assert failure.result.output == tuple(original["output"])
    assert failure.result.telemetry["tool_calls"] == 0
    assert raw == original
    # In particular the provider item ID is never substituted for call_id.
    assert proposed["id"] == "provider-item"
    raw["output"].clear()
    assert failure.result.responses == (original,)
    failure.result.responses[0]["output"].clear()
    failure.result.output[0]["arguments"] = "forged arguments"
    assert events(store)[-1]["data"] == {"type": "model_response", "response": original}

    # Preflight must not consume the valid calls' registry or store identities.
    followup = Client(response("accepted", original["output"][0], original["output"][2]),
                      response("done", message("Looked up both orders")))
    result = runner(followup, tools, store).run("support", "Try valid calls deliberately")
    assert effects == [42, 43]
    assert result.telemetry["tool_calls"] == 2
    assert followup.requests[0]["input"] == [
        {"role": "user", "content": "Try valid calls deliberately"}]


@pytest.mark.parametrize("rejection", ["invalid_call", "duplicate_call"])
def test_later_bad_call_batch_keeps_earlier_observed_effects(message_store, rejection):
    first = response("first", call("private-earlier"))
    tail = (call("private-earlier") if rejection == "duplicate_call" else
            {**call("private-invalid"), "status": "in_progress"})
    rejected = response("rejected", call("private-new", arguments='{"order":43}'), tail)
    originals = deepcopy([first, rejected])
    effects, store = [], message_store
    tools = registry(lambda order: effects.append(order) or "shipped")
    client = Client(first, rejected)
    with pytest.raises(TurnError) as caught:
        runner(client, tools, store).run("support", "lookup")
    assert caught.value.code == rejection
    assert "private-" not in str(caught.value)
    assert effects == [42]
    assert len(client.requests) == 2
    assert client.requests[1]["previous_response_id"] == "first"
    assert [event["data"]["name"] for event in events(store) if event["type"] == "attempt"] == [
        "responses.create", "lookup", "responses.create"]
    assert [event["data"] for event in events(store) if event["type"] == "observation"] == [
        {"type": "model_response", "response": originals[0]},
        {"type": "function_call_output", "call_id": "private-earlier", "output": '"shipped"'},
        {"type": "model_response", "response": originals[1]},
    ]
    assert len(tools.observations.events()) == 2  # one attempted/completed dispatch
    assert caught.value.result.responses == tuple(originals)
    assert caught.value.result.telemetry["tool_calls"] == 1
    assert caught.value.result.messages == ()
    assert store.messages("support") == []
    assert [first, rejected] == originals
    later = Client(response("accepted", message("New answer")))
    runner(later, store=store).run("support", "New question")
    assert later.requests[0]["input"] == [{"role": "user", "content": "New question"}]
    assert effects == [42]


@pytest.mark.parametrize("earlier_round", [False, True])
@pytest.mark.parametrize("rejection", ["invalid_call", "duplicate_call"])
def test_sqlite_reopen_retains_preflight_rejection_and_only_published_history(
        tmp_path, earlier_round, rejection):
    from plaino.store import TurnStore

    path = tmp_path / "preflight.sqlite"
    first_call = call("private-first")
    first = response("first", first_call)
    tail = (deepcopy(first_call) if rejection == "duplicate_call" else
            {**call("private-invalid"), "arguments": {"private-argument-marker": 42}})
    rejected = response("rejected", call("private-new", arguments='{"order":43}')
                        if earlier_round else first_call, tail)
    originals = deepcopy([first, rejected] if earlier_round else [rejected])
    effects, client = [], Client(*originals)
    with TurnStore(path) as store:
        store.create_session("support")
        runner(Client(response("history", message("Published answer"))), store=store).run(
            "support", "Published question")
        published = store.messages("support")
        with pytest.raises(TurnError) as caught:
            runner(client, registry(lambda order: effects.append(order) or "shipped"), store).run(
                "support", "private-rejected-question")
        assert caught.value.code == rejection
        turn_id = caught.value.result.turn_id
    assert effects == ([42] if earlier_round else [])
    assert len(client.requests) == len(originals)
    # Detaching caller-visible evidence cannot change durable observations.
    original_observations = deepcopy(originals)
    for raw in originals:
        raw["output"].clear()
    for raw in caught.value.result.responses:
        raw["output"].clear()

    with TurnStore(path) as reopened:
        assert reopened.messages("support") == published
        rejected_events = [event for event in events(reopened) if event["turn_id"] == turn_id]
        assert [event["type"] for event in rejected_events] == (
            ["proposal", "attempt", "observation", "attempt", "observation", "attempt", "observation"]
            if earlier_round else ["proposal", "attempt", "observation"])
        assert [event["data"]["response"] for event in rejected_events
                if event["type"] == "observation" and event["data"].get("type") == "model_response"
                ] == original_observations
        recovered = next(turn for turn in reopened.recover("support") if turn["turn_id"] == turn_id)
        assert recovered["response"] is None
        assert [effect["status"] for effect in recovered["effects"]] == ["observed"] * (3 if earlier_round else 1)
        assert [effect["tool_call"]["type"] for effect in recovered["effects"]] == (
            ["model_request", "function_call", "model_request"] if earlier_round else ["model_request"])
        if earlier_round:
            assert recovered["effects"][1]["tool_call"] == first_call
            assert recovered["effects"][1]["result"] == {
                "type": "function_call_output", "call_id": "private-first", "output": '"shipped"'}
        retained_effects = deepcopy(recovered["effects"])
        retained_events = deepcopy(rejected_events)
        later = Client(response("accepted", message("New answer")))
        runner(later, store=reopened).run("support", "New question")
        assert later.requests[0]["input"] == [
            {"role": "user", "content": "Published question"},
            {"role": "assistant", "content": "Published answer"},
            {"role": "user", "content": "New question"},
        ]

    with TurnStore(path) as reopened:
        assert [event for event in events(reopened) if event["turn_id"] == turn_id] == retained_events
        recovered = next(turn for turn in reopened.recover("support") if turn["turn_id"] == turn_id)
        assert recovered["effects"] == retained_effects
        assert [json.loads(row["content"])["messages"] for row in reopened.messages("support")] == [
            [{"role": "user", "content": "Published question"},
             {"role": "assistant", "content": "Published answer"}],
            [{"role": "user", "content": "New question"},
             {"role": "assistant", "content": "New answer"}],
        ]
    assert effects == ([42] if earlier_round else [])


@pytest.mark.parametrize("arguments", ["", "{private-invalid-json", '{"order":"bad"}'])
def test_batch_preflight_leaves_argument_validation_and_exact_dispatch_order_to_registry(
        message_store, arguments):
    captured, effects = [], []
    observations = ToolObservations()

    class CapturingRegistry(ToolRegistry):
        def dispatch(self, item):
            captured.append(deepcopy(item))
            return super().dispatch(item)

    tools = CapturingRegistry(observe=observations)
    tools.observations = observations
    tools.register("lookup", "Look up order", {
        "type": "object", "properties": {"order": {"type": "integer"}}, "required": ["order"],
    }, lambda order: effects.append(order) or order)
    calls = [call("first", arguments=' { "order" : 42 } '),
             call("invalid-arguments", arguments=arguments),
             {**call("last", arguments='{"order":43}'), "status": "completed",
              "provider_metadata": {"private-marker": [1, 2]}}]
    raw = response("batch", *calls)
    original = deepcopy(raw)
    client = Client(raw, response("done", message("Processed")))
    result = runner(client, tools, message_store).run("support", "lookup")
    assert effects == [42, 43]
    assert captured == calls == original["output"]
    assert [event["data"] for event in attempts(message_store, "lookup")] == calls
    outputs = client.requests[1]["input"]
    assert [item["call_id"] for item in outputs] == ["first", "invalid-arguments", "last"]
    assert [json.loads(item["output"]) for item in (outputs[0], outputs[2])] == [42, 43]
    assert json.loads(outputs[1]["output"])["error"]["code"] == "invalid_arguments"
    assert [event["handler_started"] for event in observations.events()
            if event["phase"] in ("completed", "failed")] == [True, False, True]
    assert result.responses[0] == original == raw
    assert result.telemetry["tool_calls"] == 3


@pytest.mark.parametrize("rejection", ["invalid_call", "duplicate_call"])
def test_tool_round_limit_precedes_call_batch_preflight(message_store, rejection):
    bad = {**call(), "name": ""} if rejection == "invalid_call" else call()
    client, effects = Client(response("limited", call(), bad)), []
    with pytest.raises(TurnError) as caught:
        runner(client, registry(lambda order: effects.append(order)), message_store).run(
            "support", "lookup", max_tool_rounds=0)
    assert caught.value.code == "tool_limit"
    assert effects == attempts(message_store, "lookup") == []
    assert len(client.requests) == 1
    assert message_store.messages("support") == []


def test_non_function_items_do_not_dispatch_and_no_registry_is_implicit():
    client = Client(response("r1", {"type": "reasoning", "summary": [], "name": "lookup"}, message("Hello")))
    result = runner(client).run("support", "Hi")
    assert result.telemetry["tool_calls"] == 0
    with pytest.raises(TurnError) as caught:
        runner(Client(response("r2", call()))).run("support", "lookup")
    assert caught.value.code == "missing_tools"


def test_model_timeout_retains_unknown_attempt_and_does_not_retry():
    client, store = Client(TimeoutError("lost acknowledgement")), MemoryTurnStore()
    with pytest.raises(TurnError) as caught:
        runner(client, store=store).run("support", "Hi")
    assert isinstance(caught.value.__cause__, TimeoutError)
    assert caught.value.result.telemetry["status"] == "unknown"
    assert caught.value.result.telemetry["time_to_first_response_seconds"] is None
    assert caught.value.result.telemetry["total_latency_seconds"] >= 0
    assert len(client.requests) == 1
    assert [event["type"] for event in events(store)] == ["proposal", "attempt"]
    assert store.messages("support") == []


def test_response_identity_and_output_survive_continuation_timeout():
    raw = response("response-before-loss", call())
    client, effects, store = Client(raw, TimeoutError("continuation lost")), [], MemoryTurnStore()
    with pytest.raises(TurnError) as caught:
        runner(client, registry(lambda order: effects.append(order)), store).run("support", "lookup")
    assert effects == [42]
    assert len(client.requests) == 2
    assert caught.value.result.response_ids == ("response-before-loss",)
    assert caught.value.result.output == (call(),)
    assert caught.value.result.responses == (raw,)
    assert caught.value.result.telemetry["status"] == "unknown"
    assert caught.value.result.telemetry["usage"] == {
        "input_tokens": 17, "output_tokens": 5, "cached_tokens": None}
    assert events(store)[2]["data"]["response"] == raw
    assert events(store)[-1]["data"]["arguments"]["previous_response_id"] == "response-before-loss"
    assert store.messages("support") == []


@pytest.mark.parametrize("status,terminal", [("failed", "provider_error"), ("cancelled", "cancelled")])
def test_client_provider_error_preserves_original_failed_response(status, terminal):
    class ProviderFailure(Exception):
        response = {"id": "failed-response", "status": "failed", "output": [],
                    "error": {"code": "provider_failure"}}

    failure, store = ProviderFailure(), MemoryTurnStore()
    failure.response = {**failure.response, "status": status}
    with pytest.raises(TurnError) as caught:
        runner(Client(failure), store=store).run("support", "Hi")
    assert caught.value.__cause__ is failure
    assert caught.value.result.telemetry["status"] == terminal
    assert caught.value.result.telemetry["usage"] == {
        "input_tokens": None, "output_tokens": None, "cached_tokens": None}
    assert caught.value.result.responses == (failure.response,)
    assert events(store)[-1]["data"]["response"] == failure.response
    assert store.messages("support") == []


@pytest.mark.parametrize("status", ["failed", "cancelled"])
def test_provider_error_observation_write_failure_retains_unknown_and_recovery(tmp_path, status):
    from plaino.responses import ResponsesProviderError
    from plaino.store import TurnStore

    write_failure = OSError("cannot retain provider observation")

    class BrokenObservationStore(TurnStore):
        def record_observation(self, turn_id, effect_id, result):
            raise write_failure

    raw = response("unwritten-response", call(), status=status)
    provider_failure = ResponsesProviderError(response=raw)
    client, effects = Client(provider_failure), []
    path = tmp_path / "chat.sqlite"
    with BrokenObservationStore(path) as store:
        store.create_session("support")
        with pytest.raises(TurnError) as caught:
            runner(client, registry(lambda order: effects.append(order)), store,
                   clock=iter([10, 12, 15]).__next__).run("support", "lookup")

    failure = caught.value
    assert failure.code == "boundary_error"
    assert failure.__cause__ is write_failure
    assert write_failure.__context__ is provider_failure
    assert failure.result.telemetry["status"] == "unknown"
    assert failure.result.telemetry["time_to_first_response_seconds"] == 2
    assert failure.result.telemetry["total_latency_seconds"] == 5
    assert failure.result.telemetry["response_count"] == 1
    assert failure.result.telemetry["tool_calls"] == 0
    assert failure.result.responses == (raw,)
    assert failure.result.messages == ()
    assert failure.pending_observation["result"] == {
        "type": "model_response", "response": raw}
    assert len(client.requests) == 1
    assert effects == []

    with TurnStore(path) as reopened:
        assert [event["type"] for event in events(reopened)] == ["proposal", "attempt"]
        recovered, = reopened.recover("support")
        assert recovered["status"] == "needs_reconciliation"
        effect, = recovered["effects"]
        assert effect["status"] == "unknown"
        assert effect["result"] is None
        assert effect["effect_id"] == failure.pending_observation["effect_id"]
        retry = Client(response("retry", message("Hello")))
        with pytest.raises(TurnError) as retried:
            runner(retry, store=reopened).run("support", "lookup")
        assert retried.value.result.telemetry["status"] == "needs_reconciliation"
        assert retry.requests == reopened.messages("support") == []


@pytest.mark.parametrize("boundary", ["attempt", "observation"])
def test_tool_store_failure_preserves_effect_boundary_without_continuation(boundary):
    class BrokenToolStore(MemoryTurnStore):
        def record_attempt(self, turn_id, effect_id, proposed):
            if boundary == "attempt" and proposed["name"] == "lookup":
                raise OSError("cannot retain attempt")
            return super().record_attempt(turn_id, effect_id, proposed)

        def record_observation(self, turn_id, effect_id, observed):
            if boundary == "observation" and observed.get("type") == "function_call_output":
                raise OSError("cannot retain tool result")
            return super().record_observation(turn_id, effect_id, observed)

    effects, store, client = [], BrokenToolStore(), Client(response("r1", call()))
    with pytest.raises(TurnError) as caught:
        runner(client, registry(lambda order: effects.append(order) or "shipped"), store).run("support", "lookup")
    assert effects == ([42] if boundary == "observation" else [])
    assert len(client.requests) == 1
    assert store.messages("support") == []
    if boundary == "observation":
        assert events(store)[-1]["type"] == "attempt"
        assert caught.value.pending_observation["result"] == {
            "type": "function_call_output", "call_id": "lookup-42", "output": '"shipped"',
        }


@pytest.mark.parametrize("boundary", ["begin_turn", "record_attempt", "record_observation", "publish_turn"])
def test_failed_store_boundary_stops_later_work_and_retains_unwritten_receipt(boundary):
    class BrokenStore(MemoryTurnStore):
        pass

    def fail(*args):
        raise OSError("injected store write failure")

    store, client = BrokenStore(), Client(response("r1", message("Hello")))
    setattr(store, boundary, fail)
    with pytest.raises(TurnError) as caught:
        runner(client, store=store).run("support", "Hi")
    assert isinstance(caught.value.__cause__, OSError)
    assert len(client.requests) == (1 if boundary in ("record_observation", "publish_turn") else 0)
    assert store.messages("support") == []
    if boundary == "record_observation":
        assert caught.value.pending_observation["result"]["response"]["id"] == "r1"
    if boundary == "publish_turn":
        assert caught.value.result.telemetry["status"] == "unknown"
        assert caught.value.pending_observation["publication"]["messages"][-1]["content"] == "Hello"


def test_attempt_and_observation_are_detached_json_snapshots():
    store = MemoryTurnStore()
    store.begin_turn("support", "turn", {"input": "lookup"})
    arguments = {"order": 42}
    proposed = {"call_id": "call", "name": "lookup", "arguments": arguments}
    store.record_attempt("turn", "effect", proposed)
    arguments.pop("order")
    observed = {"nested": {"status": "shipped"}}
    store.record_observation("turn", "effect", observed)
    observed["nested"].clear()
    assert events(store)[1]["data"]["arguments"] == {"order": 42}
    assert events(store)[2]["data"] == {"nested": {"status": "shipped"}}
    with pytest.raises(ValueError):
        store.record_attempt("turn", "effect-again", proposed)


@pytest.mark.parametrize("limit", [0, 1])
def test_tool_round_limit_stops_new_calls_after_observed_effect(limit):
    client, store, effects = Client(response("r1", call()), response("r2", call("again"))), MemoryTurnStore(), []
    with pytest.raises(TurnError) as caught:
        runner(client, registry(lambda order: effects.append(order)), store).run("support", "lookup", max_tool_rounds=limit)
    assert caught.value.code == "tool_limit"
    assert effects == ([42] if limit else [])
    assert len(client.requests) == limit + 1
    assert store.messages("support") == []


def test_interrupt_after_effect_is_not_replayed_or_published():
    effects, store = [], MemoryTurnStore()

    def interrupted(order):
        effects.append(order)
        raise KeyboardInterrupt()

    client = Client(response("r1", call()))
    with pytest.raises(KeyboardInterrupt):
        runner(client, registry(interrupted), store).run("support", "lookup")
    assert effects == [42]
    assert events(store)[-1]["type"] == "attempt"
    assert events(store)[-1]["data"]["name"] == "lookup"
    assert store.messages("support") == []


def test_mismatched_dispatch_correlation_is_observed_but_never_continued():
    class BadRegistry:
        observations = ToolObservations()

        def specifications(self):
            return registry().specifications()

        def dispatch(self, proposed):
            return {"type": "function_call_output", "call_id": "another-call", "output": "true"}

    store, client = MemoryTurnStore(), Client(response("r1", call()))
    with pytest.raises(TurnError) as caught:
        runner(client, BadRegistry(), store).run("support", "lookup")
    assert caught.value.code == "invalid_tool_output"
    assert caught.value.pending_observation["result"]["call_id"] == "another-call"
    assert events(store)[-1]["type"] == "attempt"
    assert len(client.requests) == 1


def test_real_prerequisite_http_registry_and_sqlite_roundtrip(tmp_path):
    ResponsesClient = pytest.importorskip("plaino.responses", reason="prerequisite not in this checkout").ResponsesClient
    Store = pytest.importorskip("plaino.store", reason="prerequisite not in this checkout").TurnStore
    requests, effects = [], []

    class Provider(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(request)
            raw = response("r1", call()) if len(requests) == 1 else response("r2", message("Order 42 shipped."))
            data = json.dumps(raw).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    path = tmp_path / "chat.sqlite"
    try:
        with Store(path) as store:
            store.create_session("support")
            client = ResponsesClient(f"http://127.0.0.1:{server.server_port}/v1", timeout=5)
            result = runner(client, registry(lambda order: effects.append(order) or {"status": "shipped"}), store).run("support", "Where is order 42?")
        with Store(path) as reopened:
            assert reopened.recover("support")[0]["status"] == "published"
            publication = json.loads(reopened.messages("support")[0]["content"])
            assert publication["responses"][0]["id"] == "r1"
            assert publication["telemetry"]["usage"] == {
                "input_tokens": 34, "output_tokens": 10, "cached_tokens": None}
            assert (0 <= publication["telemetry"]["time_to_first_response_seconds"]
                    <= publication["telemetry"]["total_latency_seconds"])
            followup = Client(response("r3", message("Tomorrow")))
            runner(followup, store=reopened).run("support", "When will it arrive?")
            assert followup.requests[0]["input"] == [
                {"role": "user", "content": "Where is order 42?"},
                {"role": "assistant", "content": "Order 42 shipped."},
                {"role": "user", "content": "When will it arrive?"},
            ]
        assert effects == [42]
        assert requests[0]["tools"][0]["name"] == "lookup"
        assert requests[1]["input"] == [{"type": "function_call_output", "call_id": "lookup-42", "output": '{"status":"shipped"}'}]
        assert requests[0]["stream"] is requests[1]["stream"] is False
        assert result.response_ids == ("r1", "r2")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_real_prerequisite_reopen_preserves_model_evidence_after_continuation_loss(tmp_path):
    Store = pytest.importorskip("plaino.store", reason="prerequisite not in this checkout").TurnStore
    path, effects = tmp_path / "chat.sqlite", []
    with Store(path) as store:
        store.create_session("support")
        with pytest.raises(TurnError):
            runner(Client(response("r1", call()), TimeoutError()), registry(lambda order: effects.append(order)), store).run("support", "lookup")
    with Store(path) as reopened:
        recovered = reopened.recover("support")[0]
        assert recovered["status"] == "needs_reconciliation"
        assert recovered["effects"][0]["result"]["response"]["id"] == "r1"
        assert recovered["effects"][0]["result"]["response"]["output"] == [call()]
        assert recovered["effects"][-1]["status"] == "unknown"
        assert reopened.messages("support") == []
    assert effects == [42]


@pytest.mark.parametrize("failure", ["handler_error", "invalid_result"])
def test_real_prerequisite_sqlite_reopen_fences_ambiguous_dispatch_with_changed_id(tmp_path, failure):
    Store = pytest.importorskip("plaino.store", reason="prerequisite not in this checkout").TurnStore
    path, effects = tmp_path / "charge.sqlite", []

    def charge(order):
        effects.append(order)
        if failure == "handler_error":
            raise TimeoutError()
        return object()

    with Store(path) as store:
        store.create_session("support")
        with pytest.raises(TurnError) as caught:
            runner(Client(response("r1", call("charge-1"))), registry(charge), store).run("support", "Charge once")
        assert caught.value.code == "needs_reconciliation"
    with Store(path) as reopened:
        recovered = reopened.recover("support")[0]
        assert recovered["status"] == "needs_reconciliation"
        assert recovered["response"] is None
        assert recovered["effects"][1]["call_id"] == "charge-1"
        assert recovered["effects"][1]["status"] == "unknown"
        assert recovered["effects"][-1]["result"]["phase"] == "failed"
        assert recovered["effects"][-1]["result"]["handler_started"] is True
        client = Client(response("r2", call("charge-2")))
        with pytest.raises(TurnError) as retried:
            runner(client, registry(charge), reopened).run("support", "retry")
        assert retried.value.code == "needs_reconciliation"
        assert client.requests == []
        assert reopened.messages("support") == []
    assert effects == [42]


def test_real_prerequisite_process_crash_preserves_attempt_and_prevents_replay(tmp_path):
    Store = pytest.importorskip("plaino.store", reason="prerequisite not in this checkout").TurnStore
    path, consequence = tmp_path / "chat.sqlite", tmp_path / "effects.txt"
    code = '''
import os, sys
from pathlib import Path
from plaino.session import ToolObservations, TurnRunner
from plaino.store import TurnStore
from plaino.tools import ToolRegistry
class Client:
    def create(self, payload):
        return {"id":"before-crash","status":"completed","output":[
            {"type":"function_call","call_id":"stable-charge","name":"charge","arguments":"{}"}]}
def charge():
    with Path(sys.argv[2]).open("a") as file:
        file.write("charged\\n")
        file.flush()
        os.fsync(file.fileno())
    os._exit(23)
observations = ToolObservations()
tools = ToolRegistry(observe=observations)
tools.register("charge", "Charge once", {"type":"object"}, charge)
with TurnStore(sys.argv[1]) as store:
    store.create_session("support")
    TurnRunner(Client(), tools, store, tool_observations=observations).run("support", "charge")
'''
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    process = subprocess.run([sys.executable, "-c", code, str(path), str(consequence)],
                             capture_output=True, timeout=15, env=environment)
    assert process.returncode == 23, process.stderr.decode(errors="replace")
    assert consequence.read_text() == "charged\n"
    with Store(path) as reopened:
        recovered = reopened.recover("support")[0]
        assert recovered["status"] == "needs_reconciliation"
        assert recovered["effects"][-1]["tool_call"]["call_id"] == "stable-charge"
        assert recovered["effects"][-1]["status"] == "unknown"
        assert recovered["effects"][0]["result"]["response"]["id"] == "before-crash"
        assert reopened.messages("support") == []
        effects = []
        tools = ToolRegistry()
        tools.register("charge", "Charge once", {"type": "object"}, lambda: effects.append("charged"))
        with pytest.raises(TurnError):
            runner(Client(response("new-response", call("stable-charge", "charge", "{}"))), tools, reopened).run("support", "retry")
        assert effects == []
    assert consequence.read_text() == "charged\n"
