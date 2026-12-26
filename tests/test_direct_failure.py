"""Ordinary failed attempts, local disposition and installed CLI reentry."""

from contextlib import closing
from dataclasses import asdict, replace
import json
import os
import sqlite3
import subprocess
import sys

import pytest

from plaino.direct_failure import acknowledge_direct_failure, inspect_direct_failure
from plaino.session import prepare_conversation_history
from plaino.store import TurnStore
from test_cli import (
    KEY, completed, installed_cli, provider, saved_state_snapshot, sse_reply, sse_wire, stream_events,
)


FAILURE = {"id": "resp-fail", "status": "failed", "output": [],
           "error": {"code": "provider_error", "message": "Private error"}}
AUTHORITY = {"actor": "operator", "decision": "allow_new_turn"}
REQUEST = {"model": "demo", "instructions": "Private instruction",
           "input": [{"role": "user", "content": "Failed prompt"}]}
WINDOW = {"session_id": "chat", "turn_id": "turn", "effect_id": "attempt",
          "limit": 1, "max_effects": 2, "max_bytes": 4096}


def expected_receipt(effect_id):
    return {
        "schema": "plaino.session.turn/1", "messages": [],
        "host_reconciliation": {**AUTHORITY, "effect_id": effect_id,
                                "provider_id": "resp-fail", "provider_status": "failed"},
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


def test_publication_rollback_and_lost_acknowledgement(tmp_path):
    path = tmp_path / "failure.sqlite"
    record_failure(path)
    with TurnStore(path, read_only=True) as store:
        review = inspect_direct_failure(store, **WINDOW)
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
        fresh = inspect_direct_failure(store, **WINDOW)
        assert fresh == review
        with pytest.raises(ConnectionError, match="lost after commit"):
            acknowledge_direct_failure(store, fresh, **AUTHORITY)
    with TurnStore(path, read_only=True) as store:
        turn, = store.recovery_page("chat", limit=1, max_effects=1, max_bytes=4096)["rows"]
        assert (turn["status"], turn["response"]) == ("published", expected_receipt("attempt"))
        assert turn["effects"][0]["result"] == {"type": "model_response", "response": FAILURE}
        assert [event["type"] for event in store.events("chat")] == [
            "proposal", "attempt", "observation", "published",
        ]
        assert len(store.messages("chat")) == 1
        assert prepare_conversation_history(store.messages("chat")) == []
    settled = saved_state_snapshot(path)
    with TurnStore(path) as store:
        with pytest.raises(ValueError):
            inspect_direct_failure(store, **WINDOW)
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


def test_failed_plain_chat_to_durable_stream(installed_cli, provider, tmp_path):
    destination, target = installed_cli
    base, posts, replies = provider
    state = tmp_path / "ordinary.sqlite"
    bootstrap = f"import sys, runpy; sys.path.insert(0, {str(target)!r})\n"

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
