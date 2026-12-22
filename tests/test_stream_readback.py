"""Scripted provider replies over real loopback HTTP, with durable local effects."""

import json

import pytest

from plaino.providers import ProviderCapabilities, ResponsesProvider, UnsupportedCapability
from plaino.responses import ResponsesClient, ResponsesProtocolError
from plaino.store import TurnStore
from plaino.stream_readback import inspect_stream_attempt
from plaino.streaming_store import DurableStreamingTurnError, DurableStreamingTurnRunner
from test_responses import json_reply, provider, reply
from test_streaming_store import append_call, counting_tools, events, tool_stream, wire


WINDOW = {"limit": 1, "max_effects": 10, "max_bytes": 100_000}


def inspector(base):
    client = ResponsesClient(base + "/v1", timeout=3)
    return ResponsesProvider(client, capabilities=ProviderCapabilities(outcome_inspection=True),
                             inspect=client.retrieve)


def test_inspect_interrupted_second_round(tmp_path):
    path, consequences = tmp_path / "turns.sqlite", tmp_path / "appended.txt"
    tools, observations = counting_tools(consequences)
    first = tool_stream(append_call(), identity="resp_first")
    partial = events("resp_second")[:2]
    completed = events("resp_second", "Remote answer")[-1]["response"]
    streams = iter((first, partial))

    def respond(handler):
        if handler.command == "GET":
            json_reply(completed)(handler)
            return
        stream = next(streams)
        if stream is first:
            reply(handler, wire(stream), media_type="text/event-stream")
            return
        body = wire(stream)
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.send_header("Content-Length", str(len(body) + 100))
        handler.end_headers()
        handler.wfile.write(body)
        handler.wfile.flush()
        handler.close_connection = True

    with provider(respond) as (base, requests):
        with TurnStore(path) as store:
            store.create_session("chat")
            runner = DurableStreamingTurnRunner(ResponsesClient(base + "/v1", timeout=3), store,
                                                tools=tools, tool_observations=observations)
            with pytest.raises(DurableStreamingTurnError, match="stream_unknown") as interrupted:
                runner.run("chat", "Append first and summarize", model="explicit-model")
            before = store.recover("chat")
            original_events = store.events("chat")
        posts = [("POST", "/v1/responses")] * 2
        assert [(item["method"], item["path"]) for item in requests] == posts
        continuation = json.loads(requests[1]["body"])
        assert continuation["previous_response_id"] == "resp_first"
        assert continuation["input"] == [{"type": "function_call_output", "call_id": "write-1",
                                           "output": '{"appended":"first"}'}]
        assert consequences.read_text(encoding="utf-8").splitlines() == ["first"]

        adapter = inspector(base)
        with TurnStore(path, read_only=True) as store:
            turn, = store.recovery_page("chat", **WINDOW)["rows"]
            successful, interrupted_model = [effect for effect in turn["effects"]
                                             if effect["tool_call"]["type"] == "model_request"]
            evidence, = [effect for effect in turn["effects"]
                         if effect["tool_call"]["type"] == "stream_evidence"]
            assert successful["result"]["response_id"] == "resp_first"
            assert interrupted_model["status"] == "unknown"
            assert interrupted_model["effect_id"] == interrupted.value.effect_id
            assert turn["turn_id"] == interrupted.value.turn_id
            arguments = evidence["tool_call"]["arguments"]
            assert arguments["model_effect_id"] == interrupted_model["effect_id"]
            assert arguments["observation"]["raw_evidence"] == partial
            selection = dict(session_id="chat", turn_id=turn["turn_id"],
                             effect_id=interrupted_model["effect_id"], **WINDOW)
            with pytest.raises(ValueError, match="unknown model_request"):
                inspect_stream_attempt(store, adapter, **{**selection, "effect_id": successful["effect_id"]})
            with pytest.raises(ValueError, match="matching turn"):
                inspect_stream_attempt(store, adapter, **{**selection, "session_id": "elsewhere"})
            assert len(requests) == 2
            receipt = inspect_stream_attempt(store, adapter, **selection)
            assert (receipt.session_id, receipt.turn_id) == ("chat", turn["turn_id"])
            assert receipt.effect_id == interrupted_model["effect_id"]
            assert receipt.call_id == interrupted_model["call_id"]
            assert receipt.evidence_effect_id == evidence["effect_id"]
            assert receipt.evidence_call_id == evidence["call_id"]
            assert receipt.local_status == "unknown"
            assert receipt.response_id == "resp_second"
            assert receipt.observation == completed
            assert receipt.observation["status"] == "completed"
            assert store.messages("chat") == []
            assert store.recover("chat") == before
            assert store.events("chat") == original_events

        with TurnStore(path) as store:
            successor = DurableStreamingTurnRunner(ResponsesClient(base + "/v1", timeout=3), store,
                                                   tools=tools, tool_observations=observations)
            with pytest.raises(DurableStreamingTurnError, match="needs_reconciliation"):
                successor.run("chat", "Do not replay")
            assert store.recover("chat") == before
            assert store.messages("chat") == []
        assert [(item["method"], item["path"]) for item in requests] == posts + [
            ("GET", "/v1/responses/resp_second")]
        dispatches = consequences.read_text(encoding="utf-8").splitlines()
        assert dispatches == ["first"]
        lookup = requests[-1]
        print(f"{lookup['method']} {lookup['path']} remote={receipt.observation['status']} "
              f"local={receipt.local_status} dispatches={len(dispatches)}")


def record_diagnostic(store, identity, response_id, *, link="model", marker="stream_evidence_recorded"):
    store.record_attempt("selected", identity, {
        "type": "stream_evidence", "name": "stream.evidence", "call_id": "call-" + identity,
        "arguments": {"model_effect_id": link, "observation": {"response_id": response_id}},
    })
    if marker is not None:
        store.record_observation("selected", identity, {"type": marker})


@pytest.fixture
def attempts(tmp_path):
    with TurnStore(tmp_path / "attempts.sqlite") as store:
        store.create_session("chat")
        store.begin_turn("chat", "earlier", {})
        store.begin_turn("chat", "selected", {})
        store.record_attempt("selected", "model", {
            "type": "model_request", "name": "responses.stream", "call_id": "model-call",
            "arguments": {"previous_response_id": "previous", "stream": True},
        })
        record_diagnostic(store, "unrelated", "previous", link="other-model")
        page = store.recovery_page("chat", **WINDOW)
        selection = dict(session_id="chat", turn_id="selected", effect_id="model",
                         after_id=page["next_after_id"], upper_id=page["upper_id"], **WINDOW)
        yield store, selection


def test_reject_missing_ambiguous_or_unrecorded_evidence_before_lookup(attempts):
    store, selection = attempts
    with provider(json_reply({})) as (base, requests):
        adapter = inspector(base)
        with pytest.raises(ValueError, match="exactly one linked"):
            inspect_stream_attempt(store, adapter, **selection)
        record_diagnostic(store, "partial", "remote", marker=None)
        with pytest.raises(ValueError, match="not recorded"):
            inspect_stream_attempt(store, adapter, **selection)
        store.record_observation("selected", "partial", {"type": "stream_evidence_recorded"})
        record_diagnostic(store, "conflicting", "different")
        with pytest.raises(ValueError, match="exactly one linked"):
            inspect_stream_attempt(store, adapter, **selection)
        assert requests == []


def test_other_observations_cannot_stand_in_for_a_recorded_diagnostic(attempts):
    store, selection = attempts
    record_diagnostic(store, "diagnostic", "remote", marker="stream_reconciliation")
    store.record_attempt("selected", "publication", {
        "type": "stream_publication", "name": "stream.publish", "call_id": "publish",
        "arguments": {"model_effect_id": "model"},
    })
    record_diagnostic(store, "wrong-target", "remote", link="publication")
    with provider(json_reply({})) as (base, requests):
        with pytest.raises(ValueError, match="not recorded"):
            inspect_stream_attempt(store, inspector(base), **selection)
        with pytest.raises(ValueError, match="unknown model_request"):
            inspect_stream_attempt(store, inspector(base), **{**selection, "effect_id": "publication"})
        assert requests == []


@pytest.mark.parametrize("identity", [None, " \t", 17])
def test_unusable_response_id_never_reaches_provider(attempts, identity):
    store, selection = attempts
    record_diagnostic(store, "diagnostic", identity)

    class Untouched:
        @property
        def capabilities(self):
            pytest.fail("accessed provider before validating response_id")

    with pytest.raises(ValueError, match="response_id"):
        inspect_stream_attempt(store, Untouched(), **selection)


def test_single_window_and_capability_are_required_before_lookup(attempts):
    store, selection = attempts
    record_diagnostic(store, "diagnostic", "remote")
    with provider(json_reply({})) as (base, requests):
        for changes, reason in [({"after_id": 0}, "matching turn"), ({"upper_id": 0}, "matching turn"),
                                ({"max_effects": 2}, "max_effects"), ({"max_bytes": 1}, "max_bytes")]:
            with pytest.raises(ValueError, match=reason):
                inspect_stream_attempt(store, inspector(base), **{**selection, **changes})
        disabled = ResponsesProvider(ResponsesClient(base), capabilities=ProviderCapabilities())
        with pytest.raises(UnsupportedCapability, match="outcome_inspection"):
            inspect_stream_attempt(store, disabled, **selection)
        assert requests == []


@pytest.mark.parametrize("reply_id", ["other", "remote"])
def test_single_lookup_never_polls_or_settles(attempts, reply_id):
    store, selection = attempts
    record_diagnostic(store, "diagnostic", "remote")
    before = store.recover("chat")
    pending = {"id": reply_id, "status": "in_progress", "output": [], "detail": "still running"}
    with provider(json_reply(pending)) as (base, requests):
        if reply_id == "other":
            with pytest.raises(ResponsesProtocolError, match="identity mismatch"):
                inspect_stream_attempt(store, inspector(base), **selection)
        else:
            receipt = inspect_stream_attempt(store, inspector(base), **selection)
            assert receipt.observation == pending
            assert receipt.local_status == "unknown"
        assert [(item["method"], item["path"]) for item in requests] == [("GET", "/v1/responses/remote")]
    assert store.recover("chat") == before
    assert store.messages("chat") == []
