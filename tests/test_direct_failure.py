"""Ordinary failed attempts, local disposition and installed CLI reentry."""

from contextlib import closing
from dataclasses import asdict, replace
import json
import os
import sqlite3
import subprocess
import sys

import pytest

from plaino.direct_failure import acknowledge_direct_failure, inspect_direct_cutoff, inspect_direct_failure
from plaino.providers import SnapshotLimits
from plaino.session import TurnError, TurnRunner, prepare_conversation_history
from plaino.store import TurnStore
from test_cli import (
    KEY, completed, installed_cli, provider, saved_state_snapshot, sse_reply, sse_wire, stream_events,
)
from test_generate_content import Client, provider as generate_content, reply
import test_cohere_chat as cohere


FAILURE = {"id": "resp-fail", "status": "failed", "output": [],
           "error": {"code": "provider_error", "message": "Private error"}}
ALTERNATIVE = {"token": "unfinished", "bytes": list(b"unfinished"), "logprob": -1.2}
TEXT = {"type": "output_text", "text": "UNFINISHED", "logprobs": [{"token": "UNFINISHED", "bytes": list(b"UNFINISHED"), "logprob": -1.0, "top_logprobs": []}],
    "annotations": [{"type": "url_citation", "start_index": 0, "end_index": 5, "title": "Demo", "url": "https://example.org"},
        {"type": "file_citation", "file_id": "file-review", "filename": "notes.txt", "index": 0}, {"type": "file_path", "file_id": "file-review", "index": 0},
        {"type": "container_file_citation", "container_id": "container-review", "file_id": "file-review", "filename": "notes.txt", "start_index": 0, "end_index": 5}]}
PARTIAL = {"type": "message", "role": "assistant", "status": "incomplete", "content": [TEXT]}
CUTOFF = {"id": "cap", "object": "response", "status": "incomplete", "stream": False, "output": [PARTIAL],
          "error": None, "previous_response_id": None, "incomplete_details": {"reason": "max_output_tokens"}}
ENVELOPE = {"object": "response", "response_id": "cap", "created_at": 1740000000, "completed_at": None,
    "conversation": None, "required_action": None, "prompt": None, "tools": [], "tool_calls": [], "tool_choice": "auto",
    "background": False, "store": True, "instructions": None, "user": "demo", "prompt_cache_key": "demo",
    "safety_identifier": "demo", "system_fingerprint": None, "metadata": {"source": "demo"}, "billing": {"payer": "developer"},
    "model": "fixture-model", "max_output_tokens": 32, "parallel_tool_calls": False, "max_tool_calls": 1,
    "reasoning": {"effort": "low", "summary": None}, "text": {"format": {"type": "text"}, "verbosity": "medium"},
    "service_tier": "auto", "prompt_cache_retention": "24h", "truncation": "disabled", "temperature": 1,
    "top_p": 0.9, "frequency_penalty": 0, "presence_penalty": -1, "top_logprobs": 0}
AUTHORITY = {"actor": "operator", "decision": "allow_new_turn"}
CALL = {"type": "function_call", "call_id": "call_1", "name": "reserve", "arguments": "{}"}
REQUEST = {"model": "demo", "instructions": "Private instruction",
           "input": [{"role": "user", "content": "Failed prompt"}]}
WINDOW = {"session_id": "chat", "turn_id": "turn", "effect_id": "attempt",
          "limit": 1, "max_effects": 2, "max_bytes": 4096}


def expected_receipt(effect_id, response=FAILURE):
    return {
        "schema": "plaino.session.turn/1", "messages": [],
        "host_reconciliation": {**AUTHORITY, "effect_id": effect_id,
                                "provider_id": response["id"], "provider_status": response["status"]},
    }


def record_failure(path, *, request=REQUEST, call=None, response=FAILURE, result=None):
    with TurnStore(path) as store:
        store.create_session("chat")
        store.begin_turn("chat", "turn", request)
        store.record_attempt("turn", "attempt", {
            "type": "model_request", "name": "responses.create", "call_id": "turn:model:0",
            "arguments": request, **(call or {}),
        })
        if response is not None:
            store.record_observation("turn", "attempt", {
                "type": "model_response", "response": response, **(result or {}),
            })


@pytest.mark.parametrize("invalid", [
    {"response": None},
    {"response": {key: value for key, value in CUTOFF.items() if key != "stream"}},
    *({"response": {**CUTOFF, **change}} for change in (
        {"stream": True}, {"stream": 0}, {"usage": {"output_tokens": -1}}, {"max_output_tokens": True},
        {"previous_response_id": "parent"}, {"incomplete_details": {"reason": "content_filter"}}, {"output": [CALL]},
        {"choices": [{"finish_reason": "tool_calls"}]}, {"type": "response.failed", "response": FAILURE}, {"stop_reason": "tool_use"}, {"responseId": "other", "finishReason": "SAFETY"}, {"max_output_tokens": -1},
        {"parallel_tool_calls": [CALL]}, {"max_tool_calls": -1}, {"model": {}}, {"text": {"format": CALL}}, {"created_at": 1740000000, "completed_at": 1}, {"reasoning": {"effort": ""}}, {"object": None},
        *({"created_at": value} for value in (-1, True, "1740000000", {}, [])), {"reasoning": {"summary": "not-a-summary"}}, {"service_tier": " "}, {"prompt_cache_retention": "never-expire"},
        {"max_output_tokens": 32, "usage": {"output_tokens": 96}}, {"object": "not-response"}, {"usage": {"input_tokens": 3, "input_tokens_details": {"cached_tokens": 8}}},
        {"usage": {"output_tokens": 2, "output_tokens_details": {"reasoning_tokens": 8}}}, {"usage": {"input_tokens": 5, "output_tokens": 9, "total_tokens": 1}}, {"object": {}}, {"tools": [CALL]}, {"tool_calls": [CALL]}, {"tool_choice": CALL}, {"response_id": "other"},
        {"conversation": "parent"}, {"required_action": {}}, {"prompt": {}}, {"background": 0}, {"store": 1}, {"instructions": []}, {"metadata": []}, {"billing": {"payer": "other"}}, {"text": {"verbosity": "unknown"}},
        {"temperature": True}, {"top_p": 2}, {"frequency_penalty": -3}, {"presence_penalty": 3}, {"top_logprobs": 21}, )),
    *({"response": {**CUTOFF, "output": [{**PARTIAL, "content": [{**TEXT, **extra}]}]}} for extra in (
        {"text": 0}, {"annotations": "not-a-list"}, {"annotations": [CALL]}, {"annotations": [{**TEXT["annotations"][0], "start_index": "first", "end_index": -1}]},
        {"annotations": [{**TEXT["annotations"][0], "start_index": 3, "end_index": 2}, TEXT["annotations"][0]]},
        *({"annotations": [{**citation, **change}]} for citation in TEXT["annotations"][1:] for change in (
            {"file_id": " "}, {"container_id": " "}, {"tool_calls": [CALL]}, {"index": True}, {"index": -1}, {"index": "0"}, {"filename": ""},
            {"start_index": -1}, {"start_index": True}, {"end_index": True}, {"end_index": 11}, {"start_index": 5, "end_index": 5})),
        *({"annotations": [{key: value for key, value in citation.items() if key != missing}]} for citation in TEXT["annotations"][1:] for missing in citation),
        {"logprobs": [{"token": "bad", "bytes": "bad", "logprob": "bad", "top_logprobs": False}]}, *({"logprobs": [{**TEXT["logprobs"][0], "top_logprobs": [{**ALTERNATIVE, **change}]}]} for change in (
            {"token": 0}, {"bytes": [True]}, {"bytes": [256]}, {"logprob": 1}, {"logprob": "bad"}, {"tool_calls": [CALL]})),
    )),
    {"response": completed()},
    {"response": {**FAILURE, "status": "queued"}},
    {"response": {**FAILURE, "status": "incomplete"}},
    {"response": {**FAILURE, "output": [{"type": "function_call"}]}},
    {"response": {**FAILURE, "id": " "}},
    {"response": {**FAILURE, "error": "Private error"}},
    {"response": {**FAILURE, "error": {}}},
    {"response": {**FAILURE, "error": {"code": [], "message": " "}}},
    {"result": {"type": "tool_result"}},
    {"result": {"response": None}},
    {"request": {**REQUEST, "tools": [{"type": "function"}]}},
    {"request": {**REQUEST, "input": [{"role": "tool", "content": "text"}]}},
    {"request": {"schema": "plaino.session.proposal/1", "request": REQUEST, "context": {}}},
    {"request": {"schema": "plaino.streaming.proposal/1", "request": {**REQUEST, "stream": True}}},
    {"call": {"name": "responses.stream"}},
    {"call": {"type": "function_call"}},
    {"call": {"call_id": "other:model:0"}},
    {"call": {"arguments": {**REQUEST, "instructions": "Different"}}},
])
def test_ineligible_evidence_does_not_change_state(tmp_path, invalid):
    path = tmp_path / "rejected.sqlite"
    record_failure(path, **invalid)
    before = saved_state_snapshot(path)
    with TurnStore(path) as store, pytest.raises(ValueError):
        inspect_direct_failure(store, **WINDOW)
    with TurnStore(path, read_only=True) as store, pytest.raises(ValueError):
        inspect_direct_cutoff(store, **WINDOW)
    assert saved_state_snapshot(path) == before


def test_bounded_private_review_and_explicit_decision(tmp_path):
    path = tmp_path / "review.sqlite"
    record_failure(path)
    before = saved_state_snapshot(path)
    with TurnStore(path, read_only=True) as store:
        review = inspect_direct_failure(store, **WINDOW)
        assert (review.session_id, review.turn_id, review.effect_id, review.call_id) == (
            "chat", "turn", "attempt", "turn:model:0",
        )
        assert (review.provider_id, review.provider_status) == ("resp-fail", "failed")
        assert all(text not in json.dumps(asdict(review))
                   for text in ("Failed prompt", "Private error", "Private instruction"))
        for invalid in ({"session_id": "other"}, {"turn_id": "other"}, {"effect_id": "other"},
                        {"upper_id": 0}, {"after_id": review.upper_id},
                        {"max_bytes": 1}, {"max_effects": 0}):
            with pytest.raises(ValueError):
                inspect_direct_failure(store, **{**WINDOW, **invalid})
    with TurnStore(path) as store:
        for invalid in ({"actor": " "}, {"decision": "retry"}):
            with pytest.raises(ValueError):
                acknowledge_direct_failure(store, review, **{**AUTHORITY, **invalid})
        for invalid in (replace(review, provider_id="other"), replace(review, max_bytes=8192)):
            with pytest.raises(ValueError, match="changed"):
                acknowledge_direct_failure(store, invalid, **AUTHORITY)
    assert saved_state_snapshot(path) == before
    with TurnStore(path) as store:
        store.record_attempt("turn", "tool", {"name": "edit", "call_id": "edit", "arguments": {}})
        store.record_observation("turn", "tool", {"output": "done"})
        altered = saved_state_snapshot(path)
        with pytest.raises(ValueError):
            acknowledge_direct_failure(store, review, **AUTHORITY)
    assert saved_state_snapshot(path) == altered


def test_null_optional_error_field_with_nonblank_message_is_eligible(tmp_path):
    path = tmp_path / "null-error-field.sqlite"
    response = {**FAILURE, "id": "resp-null-code",
                "error": {"code": None, "message": "provider failed"}}
    record_failure(path, response=response)

    with TurnStore(path, read_only=True) as store:
        review = inspect_direct_failure(store, **WINDOW)

    assert (review.provider_id, review.provider_status) == ("resp-null-code", "failed")


def test_changed_private_observation_invalidates_review(tmp_path):
    path = tmp_path / "changed.sqlite"
    record_failure(path)
    with TurnStore(path, read_only=True) as store:
        review = inspect_direct_failure(store, **WINDOW)
    with closing(sqlite3.connect(path)) as database, database:
        database.execute("UPDATE effects SET result_json=json_set(result_json, "
                         "'$.response.error.message', 'Changed error')")
    before = saved_state_snapshot(path)
    with TurnStore(path) as store, pytest.raises(ValueError, match="changed"):
        acknowledge_direct_failure(store, review, **AUTHORITY)
    assert saved_state_snapshot(path) == before


def test_recheck_keeps_the_captured_window_across_later_turns(tmp_path):
    path = tmp_path / "window.sqlite"
    record_failure(path)
    with TurnStore(path) as store:
        review = inspect_direct_failure(store, **{**WINDOW, "limit": 2, "max_effects": 1})
        store.begin_turn("chat", "later", REQUEST)
        store.record_attempt("later", "unresolved", {"name": "edit", "call_id": "later", "arguments": {}})
        with pytest.raises(ValueError, match="max_effects"):
            store.recovery_page("chat", limit=2, max_effects=1, max_bytes=4096)
        result = acknowledge_direct_failure(store, review, **AUTHORITY)
        assert result["response"] == expected_receipt("attempt")
    with TurnStore(path, read_only=True) as store:
        earlier, later = store.recovery_page("chat", limit=2, max_effects=2, max_bytes=4096)["rows"]
        assert (earlier["status"], later["status"]) == ("published", "needs_reconciliation")


@pytest.mark.parametrize("response, inspect", [(FAILURE, inspect_direct_failure), (CUTOFF, inspect_direct_cutoff),
    *(({**CUTOFF, "output": [{**PARTIAL, "content": [{**TEXT, "annotations": [citation]}]}]}, inspect_direct_cutoff) for citation in TEXT["annotations"][1:]),
    *(({**CUTOFF, name: value}, inspect_direct_cutoff) for name, value in ENVELOPE.items()), ({**CUTOFF, **ENVELOPE}, inspect_direct_cutoff), *(({**CUTOFF, "created_at": value}, inspect_direct_cutoff) for value in (None, 0, 1740000000.25)),
    *(({**CUTOFF, "max_output_tokens": 32, "usage": usage}, inspect_direct_cutoff) for usage in (
        None, dict.fromkeys(("input_tokens", "output_tokens", "total_tokens", "input_tokens_details", "output_tokens_details")),
        {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "input_tokens_details": {"cached_tokens": 0}, "output_tokens_details": {"reasoning_tokens": 0}},
        {"input_tokens": 8, "output_tokens": 32, "total_tokens": 40, "input_tokens_details": {"cached_tokens": 8}, "output_tokens_details": {"reasoning_tokens": 32}},
        {"input_tokens": 5, "output_tokens": 9, "total_tokens": 9},
    )),
])
def test_publication_rollback_and_lost_acknowledgement(tmp_path, response, inspect):
    path = tmp_path / "failure.sqlite"
    record_failure(path, response=response)
    with TurnStore(path, read_only=True) as store:
        review = inspect(store, **WINDOW)
    with closing(sqlite3.connect(path)) as database, database:
        database.execute("CREATE TRIGGER stop_publication BEFORE INSERT ON events "
                         "WHEN NEW.kind='published' BEGIN SELECT RAISE(ABORT, 'interrupted'); END")
    before = saved_state_snapshot(path)
    with TurnStore(path) as store, pytest.raises(sqlite3.IntegrityError, match="interrupted"):
        acknowledge_direct_failure(store, review, **AUTHORITY)
    assert saved_state_snapshot(path) == before
    with closing(sqlite3.connect(path)) as database, database:
        database.execute("DROP TRIGGER stop_publication")

    class LostAcknowledgement(TurnStore):
        def publish_turn(self, turn_id, response):
            super().publish_turn(turn_id, response)
            raise ConnectionError("lost after commit")

    with LostAcknowledgement(path) as store:
        fresh = inspect(store, **WINDOW)
        assert fresh == review
        with pytest.raises(ConnectionError, match="lost after commit"):
            acknowledge_direct_failure(store, fresh, **AUTHORITY)
    with TurnStore(path, read_only=True) as store:
        turn, = store.recovery_page("chat", limit=1, max_effects=1, max_bytes=4096)["rows"]
        assert (turn["status"], turn["response"]) == ("published", expected_receipt("attempt", response))
        assert turn["effects"][0]["result"] == {"type": "model_response", "response": response}
        assert turn["effects"][0]["result"]["response"] == response
        assert turn["response"] == expected_receipt("attempt", response)
        assert prepare_conversation_history(store.messages("chat")) == []
        assert [event["type"] for event in store.events("chat")] == [
            "proposal", "attempt", "observation", "published",
        ]
        assert len(store.messages("chat")) == 1
        assert prepare_conversation_history(store.messages("chat")) == []
    settled = saved_state_snapshot(path)
    with TurnStore(path) as store:
        with pytest.raises(ValueError):
            inspect(store, **WINDOW)
        with pytest.raises(ValueError):
            acknowledge_direct_failure(store, review, **AUTHORITY)
    assert saved_state_snapshot(path) == settled


HOST = """
import json
from plaino.direct_failure import acknowledge_direct_failure, inspect_direct_failure
from plaino.store import TurnStore

state, turn_id, effect_id = sys.argv[1:]
with TurnStore(state, read_only=True) as store:
    review = inspect_direct_failure(store, session_id="chat", turn_id=turn_id,
                                    effect_id=effect_id, limit=2, max_effects=2, max_bytes=65536)
assert (review.provider_id, review.provider_status) == ("resp-fail", "failed")
with TurnStore(state) as store:
    print(json.dumps(acknowledge_direct_failure(store, review, actor="operator",
                                               decision="allow_new_turn")))
"""


def installed_session(installed_cli, base, state):
    destination, target = installed_cli
    bootstrap = f"import sys, runpy; sys.path.insert(0, {str(target)!r})\n"
    bootstrap += f"import plaino; assert plaino.__file__ == {str(target / 'plaino' / '__init__.py')!r}\n"

    def installed(script, *arguments):
        return subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-W", "error", "-c", bootstrap + script, *arguments],
            cwd=destination, env={**os.environ, "CHAT_KEY": KEY}, input="", capture_output=True,
            encoding="utf-8", timeout=15,
        )

    def chat(route, prompt, *options):
        return installed("runpy.run_module('plaino.cli', run_name='__main__')",
                         "--state", state, "--model", "fixture-model", "--api-key-env", "CHAT_KEY",
                         "--base-url", base.removesuffix("/v1") + f"/{route}/v1", *options, prompt)

    return installed, chat


def test_failed_plain_chat_to_durable_stream(installed_cli, provider, tmp_path):
    base, posts, replies = provider
    state = tmp_path / "ordinary.sqlite"
    installed, chat = installed_session(installed_cli, base, state)
    replies.extend([completed("Remembered", response_id="resp-first"), FAILURE])
    first = chat("ordinary", "Remember tea.")
    assert (first.returncode, first.stdout, first.stderr) == (0, "Remembered\n", "")
    failed = chat("ordinary", "Failed prompt")
    assert (failed.returncode, failed.stdout) == (1, "") and "No automatic retry" in failed.stderr
    history = [{"role": "user", "content": "Remember tea."},
               {"role": "assistant", "content": "Remembered"}]
    assert [post["body"]["input"] for post in posts] == [
        history[:1], [*history, {"role": "user", "content": "Failed prompt"}],
    ]
    assert all(post["body"]["stream"] is False for post in posts)
    before = saved_state_snapshot(state)
    blocked = chat("next", "Do not send", "--durable-stream")
    assert (blocked.returncode, blocked.stdout) == (1, "") and "no work sent" in blocked.stderr
    assert len(posts) == 2 and saved_state_snapshot(state) == before
    with closing(sqlite3.connect(state)) as database:
        (turn_id, effect_id, original), = database.execute(
            "SELECT turn_id, effect_id, result_json FROM effects "
            "WHERE json_extract(result_json, '$.response.status')='failed'"
        )
    assert json.loads(original) == {"type": "model_response", "response": FAILURE}
    host = installed(HOST, state, turn_id, effect_id)
    assert (host.returncode, host.stderr) == (0, "")
    receipt = expected_receipt(effect_id)
    assert json.loads(host.stdout) == {"turn_id": turn_id, "status": "published", "response": receipt}
    assert len(posts) == 2
    replies.append(sse_reply(sse_wire(stream_events("New answer"))))
    fresh = chat("next", "Next?", "--durable-stream")
    assert (fresh.returncode, fresh.stdout, fresh.stderr) == (0, "New answer\n", "")
    print(fresh.stdout, end="")
    assert [post["path"] for post in posts] == ["/ordinary/v1/responses"] * 2 + ["/next/v1/responses"]
    assert posts[-1]["body"] == {
        "model": "fixture-model", "stream": True,
        "input": [*history, {"role": "user", "content": "Next?"}],
    }
    with closing(sqlite3.connect(state)) as database:
        assert database.execute(
            "SELECT turn_id, effect_id, result_json FROM effects "
            "WHERE json_extract(result_json, '$.response.id')='resp-fail'"
        ).fetchall() == [(turn_id, effect_id, original)]
        (published_id, body), = database.execute(
            "SELECT turn_id, response_json FROM turns WHERE json_extract(response_json, "
            "'$.host_reconciliation.provider_id')='resp-fail'"
        )
        assert (published_id, json.loads(body)) == (turn_id, receipt)
        assert database.execute("SELECT count(*) FROM messages WHERE content=?", (body,)).fetchone() == (1,)


def test_cutoff_rechecks_dispatch_and_original_text(tmp_path):
    state = tmp_path / "dispatch.sqlite"
    record_failure(state, response=CUTOFF)
    client = Client([])
    attempts = {("chat", "turn", "other"): generate_content(client)}
    with TurnStore(state) as store:
        review = inspect_direct_cutoff(store, **WINDOW, native_attempts=attempts)
        attempts["chat", "turn", "attempt"] = attempts["chat", "turn", "other"]
        with pytest.raises(ValueError):
            inspect_direct_cutoff(store, **WINDOW, native_attempts=attempts)
        with pytest.raises(ValueError):
            acknowledge_direct_failure(store, review, **AUTHORITY, native_attempts=attempts)
    with closing(sqlite3.connect(state)) as database, database:
        database.execute("UPDATE effects SET result_json=json_set(result_json, '$.response.output[0].content[0].text', 'changed')")
    before = saved_state_snapshot(state)
    with TurnStore(state) as store, pytest.raises(ValueError, match="changed"):
        acknowledge_direct_failure(store, review, **AUTHORITY)
    assert saved_state_snapshot(state) == before and not client.calls and not before[1]["messages"]


@pytest.mark.parametrize("parts,extra,eligible", [(parts, extra, not extra) for parts, extra in [
    ([], {}), ([{"thought": True, "text": "private"}], {}), ([{"text": "unfinished"}], {}), (None, {}),
    (None, {"required_action": {"submit_tool_outputs": {}}}), ([], {"previous_response_id": "parent"}), (None, {"message": {**cohere.reply()["message"], "citations": [CALL]}}), (None, {"logprobs": "bad"}),
    ([], {"candidate": {"citationMetadata": {"citationSources": [CALL]}}}), ([], {"candidate": {"tool_calls": [CALL]}}), ([], {"candidate": {"tokenCount": -1}}), ([], {"usageMetadata": {"totalTokenCount": -1}}),
    ([], {"candidate": {"avgLogprobs": True}}), (None, {"usage": {"billed_units": {"input_tokens": -1}}}), ([], {"usageMetadata": {"promptTokenCount": 4, "cachedContentTokenCount": 100}}),
    ([], {"usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 6, "totalTokenCount": 1}}), ([], {"usageMetadata": {"thoughtsTokenCount": 8, "totalTokenCount": 2}}),
    *(([], {"createTime": timestamp}) for timestamp in ("not-a-timestamp", "2026-02-30T00:00:00Z", "2026-12-31T10:20:30+00:99",
        "2026-12-31T10:20:30+24:00", "2026-12-31X10:20:30Z", "2026-12-31T10:20:30.1234567890Z")),
    ([], {"promptFeedback": {"safetyRatings": [{"category": ""}]}}), ([], {"candidate": {"safetyRatings": [{"probability": "not-a-probability"}]}}), ([], {"candidate": {"safetyRatings": [{"severity": "not-a-severity"}]}}),
    *(([], {"candidate": change}) for change in (
        {"finishMessage": False}, {"citationMetadata": []}, {"avgLogprobs": 0.1}, {"tokenCount": True})),
]] + [([], {"candidate": {"finishMessage": "Reached token limit", "citationMetadata": {"citationSources": []},
                       "avgLogprobs": -0.2, "tokenCount": 4}, "promptFeedback": {"blockReasonMessage": ""}}, True),
    ([], {"candidate": {"citationMetadata": {}, "avgLogprobs": 0, "tokenCount": 0}}, True), (None, {"logprobs": []}, True), (None, {"logprobs": None}, True), ([], {"createTime": "2026-12-31T10:20:30Z"}, True), ([], {"createTime": "2026-12-31T10:20:30.1-03:00"}, True),
    ([], {"usageMetadata": {"promptTokenCount": 4, "cachedContentTokenCount": 4, "candidatesTokenCount": 2, "thoughtsTokenCount": 8, "totalTokenCount": 14}}, True), ([], {"usageMetadata": {"promptTokenCount": 0, "cachedContentTokenCount": 0, "candidatesTokenCount": 0, "thoughtsTokenCount": None, "totalTokenCount": None}}, True),
    ([], {"createTime": "2026-12-31T10:20:30.123456789Z", "metadata": {"neutral": "kept"},
          "promptFeedback": {"safetyRatings": [{"blocked": False, "category": "HARM_CATEGORY_HARASSMENT", "probability": "NEGLIGIBLE", "severity": "HARM_SEVERITY_LOW", "probabilityScore": 0.01}]},
          "candidate": {"safetyRatings": [{"blocked": False, "category": "HARM_CATEGORY_HATE_SPEECH", "probability": "LOW", "severity": "HARM_SEVERITY_NEGLIGIBLE", "severityScore": 0}]}}, True),
    ([], {"createTime": "2026-12-31T10:20:30+01:30", "promptFeedback": {"safetyRatings": []}}, True),
])
def test_native_token_limit_reopens_without_partial_history(tmp_path, parts, extra, eligible):
    state = tmp_path / "native.sqlite"
    if parts is None:
        client = cohere.Client()
        client.reply.update(finish_reason="MAX_TOKENS", **extra)
        raw, calls = client.reply, client.requests
        adapter = cohere.CohereChatProvider(client, capabilities=cohere.CAPABILITIES)
    else:
        raw = reply("native-cap", parts=parts, **{key: value for key, value in extra.items() if key != "candidate"})
        raw["candidates"][0].update(finishReason="MAX_TOKENS", **extra.get("candidate", {}))
        client = Client([raw])
        adapter, calls = generate_content(client), client.calls
    with TurnStore(state) as store:
        store.create_session("chat")
        with pytest.raises(TurnError) as stopped:
            TurnRunner(adapter, store=store).run("chat", "Question", model="alt", instructions="Use Python 3.14.")
        assert stopped.value.result.telemetry["status"] == "incomplete"
        turn, = store.recover("chat")
        effect, = turn["effects"]
    key = ("chat", turn["turn_id"], effect["effect_id"])
    window = {**WINDOW, "turn_id": key[1], "effect_id": key[2]}
    before = saved_state_snapshot(state)
    with TurnStore(state) as store:
        if not eligible:
            with pytest.raises(ValueError):
                inspect_direct_cutoff(store, **window, native_attempts={key: adapter})
            assert saved_state_snapshot(state) == before and len(calls) == 1
            return
        review = inspect_direct_cutoff(store, **window, native_attempts={key: adapter})
        assert (review.provider_id, review.provider_status) == (stopped.value.result.response_ids[0], "incomplete")
        assert saved_state_snapshot(state) == before and len(calls) == 1
        size = len(json.dumps(raw, ensure_ascii=True).encode("ascii"))
        incompatible = type(adapter)(client, capabilities=replace(adapter.capabilities, instructions=False))
        restricted = (type(adapter)(client, capabilities=adapter.capabilities, result_limits=limits)
                      for limits in (SnapshotLimits(max_bytes=size - 1), SnapshotLimits(max_depth=1),
                                     SnapshotLimits(max_occurrences=1)))
        for attempts in ({}, {key: incompatible}, *({key: value} for value in restricted)):
            with pytest.raises(ValueError):
                inspect_direct_cutoff(store, **window, native_attempts=attempts)
            with pytest.raises(ValueError):
                acknowledge_direct_failure(store, review, **AUTHORITY, native_attempts=attempts)
            assert saved_state_snapshot(state) == before and len(calls) == 1
        restored = type(adapter)(client, capabilities=adapter.capabilities, result_limits=SnapshotLimits(max_bytes=size))
        assert inspect_direct_cutoff(store, **window, native_attempts={key: restored}) == review
        acknowledge_direct_failure(store, review, native_attempts={key: restored}, **AUTHORITY)
    with TurnStore(state, read_only=True) as store:
        assert prepare_conversation_history(store.messages("chat")) == [] and len(calls) == 1
        assert store.recover("chat")[0]["effects"][0]["result"]["response"]["provider_evidence"] == raw


CUTOFF_HOST = """
from dataclasses import asdict
import json
from plaino.direct_failure import DirectFailureReview, acknowledge_direct_failure, inspect_direct_cutoff
from plaino.store import TurnStore
state, *args = sys.argv[1:]
with TurnStore(state, read_only=len(args) == 2) as store:
    if len(args) == 2:
        result = asdict(inspect_direct_cutoff(store, session_id="chat", turn_id=args[0], effect_id=args[1], limit=2, max_effects=2, max_bytes=65536))
    else:
        result = acknowledge_direct_failure(store, DirectFailureReview(**json.loads(args[0])), actor="operator", decision="allow_new_turn")
    print(json.dumps(result))
"""


@pytest.mark.parametrize("with_history", [True, False], ids=["existing", "fresh"])
def test_installed_direct_cutoff_to_durable_stream(installed_cli, provider, tmp_path, with_history):
    base, posts, replies = provider
    state = tmp_path / ("cutoff.sqlite" if with_history else "first.sqlite")
    installed, chat = installed_session(installed_cli, base, state)
    history = [{"role": "user", "content": "Old version?"}, {"role": "assistant", "content": "3.13"}] if with_history else []
    if with_history:
        replies.append(completed("3.13", response_id="old"))
        first = chat("ordinary", "Old version?")
        assert (first.returncode, first.stdout, first.stderr) == (0, "3.13\n", "")
    observed = {**CUTOFF, **ENVELOPE, "output": [{**PARTIAL, "content": [{**TEXT, "logprobs": [
        {**TEXT["logprobs"][0], "top_logprobs": [ALTERNATIVE]}]}]}] if with_history else []}
    replies.append(observed)
    cut = chat("ordinary", "Explain changes")
    assert (cut.returncode, cut.stdout) == (1, "") and "No automatic retry" in cut.stderr
    assert posts[-1]["body"] == {"model": "fixture-model", "stream": False,
                                 "input": [*history, {"role": "user", "content": "Explain changes"}]}
    ordinary = ["/ordinary/v1/responses"] * (2 if with_history else 1)
    before = saved_state_snapshot(state)
    blocked = chat("next", "Do not send", "--durable-stream")
    assert (blocked.returncode, blocked.stdout) == (1, "") and "no work sent" in blocked.stderr
    query = "SELECT turn_id, effect_id, CAST(result_json AS BLOB) FROM effects WHERE json_extract(result_json,'$.response.id')='cap'"
    with closing(sqlite3.connect(state)) as database:
        (turn_id, effect_id, original), = database.execute(query)
    assert json.loads(original) == {"type": "model_response", "response": observed}
    inspection = installed(CUTOFF_HOST, state, turn_id, effect_id)
    assert (inspection.returncode, inspection.stderr) == (0, "")
    assert "UNFINISHED" not in inspection.stdout and "Explain changes" not in inspection.stdout
    assert saved_state_snapshot(state) == before and [post["path"] for post in posts] == ordinary
    host = installed(CUTOFF_HOST, state, inspection.stdout)
    receipt = expected_receipt(effect_id, CUTOFF)
    assert (host.returncode, host.stderr) == (0, "") and [post["path"] for post in posts] == ordinary
    assert json.loads(host.stdout) == {"turn_id": turn_id, "status": "published", "response": receipt}
    replies.append(sse_reply(sse_wire(stream_events("Use 3.14."))))
    fresh = chat("next", "Current version?", "--durable-stream", "--instructions", "Use Python 3.14.")
    assert (fresh.returncode, fresh.stdout, fresh.stderr) == (0, "Use 3.14.\n", "")
    print(fresh.stdout, end="")
    assert [post["path"] for post in posts] == [*ordinary, "/next/v1/responses"]
    assert posts[-1]["body"] == {"model": "fixture-model", "stream": True, "instructions": "Use Python 3.14.",
                                 "input": [*history, {"role": "user", "content": "Current version?"}]}
    with closing(sqlite3.connect(state)) as database:
        assert database.execute(query).fetchall() == [(turn_id, effect_id, original)]
        (published_id, body), = database.execute("SELECT turn_id, response_json FROM turns WHERE "
                                                "json_extract(response_json,'$.host_reconciliation') IS NOT NULL")
        assert (published_id, json.loads(body)) == (turn_id, receipt)
        assert database.execute("SELECT count(*) FROM messages WHERE content=?", (body,)).fetchone() == (1,)
