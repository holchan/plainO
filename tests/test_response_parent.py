"""Direct CLI exchanges followed by an explicitly verified Responses parent."""

import json
import os
import sqlite3
import subprocess
import sys
from contextlib import closing, contextmanager
from copy import copy
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread

import pytest

from plaino.providers import ProviderCapabilities, ResponsesProvider, UnsupportedCapability
from plaino.response_parent import prepare_parent_turn
from plaino.responses import (
    ResponsesClient, ResponsesHTTPError, ResponsesProtocolError, ResponsesTransportError,
)
from plaino.session import TurnError, TurnRunner, prepare_conversation_history
from plaino.store import TurnStore


HISTORY = [
    {"role": "user", "content": "Prior?"},
    {"role": "assistant", "content": "Old."},
    {"role": "user", "content": "Now?"},
    {"role": "assistant", "content": "Python 3.14 applies."},
]
PRIOR = {"model": "text", "input": HISTORY[:1], "instructions": "Use 3.13"}
LOGICAL = {"model": "text", "input": HISTORY[:3], "instructions": "Use 3.14"}
NATIVE = {"model": "text", "input": HISTORY[2:3], "previous_response_id": "r1",
          "instructions": "Use 3.14"}


def reply(response_id, text):
    return {"id": response_id, "status": "completed", "model": "resolved-text",
            "output": [{"id": f"msg_{response_id}", "type": "message", "role": "assistant", "status": "completed",
                        "content": [{"type": "output_text", "text": text, "annotations": []}]}]}


@contextmanager
def service(route, *, echo_stream=True):
    requests = []
    parent = reply("r1", "Old.")

    class Handler(BaseHTTPRequestHandler):
        def respond(self, value, *, streaming=False):
            if streaming:
                events = [
                    {"type": "response.created", "response": {"id": "r1", "status": "in_progress"}},
                    {"type": "response.output_text.delta", "item_id": "msg_r1", "output_index": 0,
                     "content_index": 0, "delta": "Old."},
                    {"type": "response.completed", "response": value},
                ]
                body = b"".join(b"data: " + json.dumps(event).encode() + b"\n\n" for event in events)
            else:
                body = json.dumps(value).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream" if streaming else "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            requests.append(("GET", self.path))
            if self.path != f"/{route}/v1/responses/r1":
                self.send_error(404)
            else:
                self.respond(parent)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(("POST", self.path, body))
            if (self.path != f"/{route}/v1/responses" or len(body["input"]) != 1
                    or body["input"][0]["role"] != "user"):
                self.send_error(400)
            elif len(requests) == 1:
                if echo_stream:
                    parent["stream"] = body["stream"]
                self.respond(parent, streaming=body["stream"])
            elif route == "lost":
                self.close_connection = True
            else:
                self.respond(reply("r2", "Python 3.14 applies."))

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, args=(0.05,))
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/{route}/v1", requests, parent
        finally:
            server.shutdown()
            thread.join()


def start_cli(path, url, *options):
    process = subprocess.run(
        [sys.executable, "-B", "-W", "error", "-m", "plaino.cli", "--base-url", url,
         "--model", "text", "--session-id", "release", "--state", str(path),
         "--api-key-env", "PLAINO_PARENT_TEST", "--instructions", "Use 3.13", *options, "Prior?"],
        env={**os.environ, "PLAINO_PARENT_TEST": "loopback-only-token"},
        text=True, capture_output=True, timeout=15,
    )
    assert (process.returncode, process.stdout, process.stderr) == (0, "Old.\n", "")
    with closing(sqlite3.connect(path)) as database:
        [(turn_id,)] = database.execute(
            "SELECT turn_id FROM turns WHERE session_id='release' AND response_json IS NOT NULL"
        )
    return turn_id


def provider_for(client, *, instructions=True, inspection=True):
    capabilities = ProviderCapabilities(message_roles={"user"}, instructions=instructions,
                                        outcome_inspection=inspection)
    return ResponsesProvider(client, capabilities=capabilities,
                             inspect=client.retrieve if inspection else None)


def prepare(store, provider, turn_id, **changes):
    options = dict(session_id="release", turn_id=turn_id, response_id="r1", user_input="Now?",
                   model="text", instructions="Use 3.14", limit=2, max_effects=2, max_bytes=16_384)
    return prepare_parent_turn(store, provider, **(options | changes))


@pytest.mark.parametrize("preview, echo", [(True, False), (True, True), (False, False)])
def test_cli_requires_positive_nonstreaming_evidence(tmp_path, preview, echo):
    path = tmp_path / "mode.sqlite"
    with service("mode", echo_stream=echo) as (url, requests, parent):
        turn_id = start_cli(path, url, *(["--stream"] if preview else []))
        assert parent == reply("r1", "Old.") | ({"stream": preview} if echo else {})
        provider = provider_for(ResponsesClient(url, api_key="loopback-only-token", timeout=5))
        with TurnStore(path, read_only=True) as store:
            [saved] = store.recover("release")
            assert saved["request"] == PRIOR
            assert saved["response"]["responses"] == [parent]
            assert prepare_conversation_history(store.messages("release")) == HISTORY[:2]
            with pytest.raises(ValueError, match="nonstreaming"):
                prepare(store, provider, turn_id)
        assert requests == [("POST", "/mode/v1/responses", PRIOR | {"stream": preview})]


def test_continue_cli_parent_on_user_only_endpoint(tmp_path):
    path = tmp_path / "parent.sqlite"
    endpoint = "/parent/v1/responses"
    with service("parent") as (url, requests, parent):
        turn_id = start_cli(path, url)
        assert parent == reply("r1", "Old.") | {"stream": False}
        provider = provider_for(ResponsesClient(url, api_key="loopback-only-token", timeout=5))
        before = path.read_bytes()
        with TurnStore(path, read_only=True) as store:
            adapter = prepare(store, provider, turn_id)
            assert adapter.logical_request == LOGICAL
            assert adapter.native_request == NATIVE
            adapter.logical_request["input"][0]["content"] = "Edited"
            adapter.native_request["input"].clear()
        assert path.read_bytes() == before
        assert requests == [("POST", endpoint, PRIOR | {"stream": False}), ("GET", endpoint + "/r1")]
        with TurnStore(path) as store:
            result = TurnRunner(adapter, store=store).run(
                "release", "Now?", model="text", instructions="Use 3.14",
            )
            assert result.messages == tuple(HISTORY[2:])
            with pytest.raises(ValueError, match="spent"):
                adapter.create(LOGICAL)
        assert requests == [("POST", endpoint, PRIOR | {"stream": False}), ("GET", endpoint + "/r1"),
                            ("POST", endpoint, NATIVE | {"stream": False})]

    with closing(sqlite3.connect(path)) as database:
        rows = database.execute(
            "SELECT request_json, response_json FROM turns WHERE session_id='release' ORDER BY rowid"
        ).fetchall()
        assert [json.loads(request) for request, _ in rows] == [PRIOR, LOGICAL]
        publications = [json.loads(response) for _, response in rows]
        assert [item["responses"] for item in publications] == [[parent], [reply("r2", "Python 3.14 applies.")]]
        calls = database.execute("SELECT tool_call_json, result_json FROM effects ORDER BY rowid").fetchall()
        assert [json.loads(call)["arguments"] for call, _ in calls] == [PRIOR, LOGICAL]
        assert [json.loads(value)["response"]["id"] for _, value in calls] == ["r1", "r2"]
    with TurnStore(path, read_only=True) as store:
        history = prepare_conversation_history(store.messages("release"))
        assert history == HISTORY
        print(history[-1]["content"])


def test_parent_mismatch_and_lost_reply(tmp_path):
    path = tmp_path / "lost.sqlite"
    endpoint = "/lost/v1/responses"
    with service("lost") as (url, requests, parent):
        turn_id = start_cli(path, url)
        provider = provider_for(ResponsesClient(url, api_key="loopback-only-token", timeout=5))
        with TurnStore(path) as store:
            before = store.events("release")
            parent["output"][0]["content"][0]["annotations"] = [{"changed": True}]
            with pytest.raises(ResponsesProtocolError, match="readback"):
                prepare(store, provider, turn_id)
            assert store.events("release") == before
            assert requests == [("POST", endpoint, PRIOR | {"stream": False}), ("GET", endpoint + "/r1")]
            parent.update(reply("r1", "Old."))
            adapter = prepare(store, provider, turn_id)
            alias = copy(adapter)
            with pytest.raises(TurnError) as lost:
                TurnRunner(adapter, store=store).run("release", "Now?", model="text", instructions="Use 3.14")
            assert isinstance(lost.value.__cause__, ResponsesTransportError)
            with pytest.raises(ValueError, match="spent"):
                adapter.create(LOGICAL)
            with pytest.raises(ValueError, match="spent"):
                alias.create(LOGICAL)
        with TurnStore(path) as store:
            with pytest.raises(ValueError, match="latest"):
                prepare(store, provider, turn_id)
            with pytest.raises(TurnError) as successor:
                TurnRunner(provider, store=store).run("release", "Next?", model="text")
            assert successor.value.code == "needs_reconciliation"
            print(successor.value.code)
            assert prepare_conversation_history(store.messages("release")) == HISTORY[:2]
        assert requests == [("POST", endpoint, PRIOR | {"stream": False}), ("GET", endpoint + "/r1"),
                            ("GET", endpoint + "/r1"), ("POST", endpoint, NATIVE | {"stream": False})]
    with closing(sqlite3.connect(path)) as database:
        [(attempt,)] = database.execute(
            "SELECT tool_call_json FROM effects WHERE result_json IS NULL "
            "AND json_extract(tool_call_json,'$.type')='model_request'"
        )
        assert json.loads(attempt)["arguments"] == LOGICAL
        assert database.execute("SELECT count(*), count(response_json) FROM turns").fetchone() == (2, 1)


class Endpoint:
    def __init__(self):
        self.posts = []
        self.lookups = []
        self.parent = reply("r1", "Old.") | {"stream": False}

    def create(self, payload):
        self.posts.append(payload)
        if len(self.posts) == 1:
            return self.parent
        return reply(f"r{len(self.posts)}", "Python 3.14 applies.") | {"stream": False}

    def retrieve(self, response_id):
        self.lookups.append(response_id)
        if self.parent is None:
            raise ResponsesHTTPError(404, b"not retained")
        return self.parent


@pytest.fixture
def exchange(tmp_path):
    endpoint = Endpoint()
    with TurnStore(tmp_path / "chat.sqlite") as store:
        store.create_session("release")
        first = TurnRunner(endpoint, store=store).run(
            "release", "Prior?", model="text", instructions="Use 3.13",
        )
        yield store, endpoint, first.turn_id


@pytest.mark.parametrize("instructions", [None, ""])
def test_full_prefix_from_last_page_and_current_instructions_only(exchange, instructions):
    store, endpoint, first_id = exchange
    second = TurnRunner(endpoint, store=store).run("release", "Now?", model="text", instructions="Use 3.14")
    assert endpoint.posts == [PRIOR, LOGICAL]
    endpoint.parent = second.responses[0]
    provider = provider_for(endpoint, instructions=instructions is not None)
    with pytest.raises(ValueError, match="latest"):
        prepare(store, provider, first_id, instructions=instructions, limit=1)
    with pytest.raises(ValueError, match="latest"):
        prepare(store, provider, first_id, instructions=instructions)
    assert endpoint.lookups == []
    adapter = prepare(store, provider, second.turn_id, response_id="r2", user_input="Why?",
                      limit=1, after_id=1, max_effects=1, instructions=instructions)
    current = {} if instructions is None else {"instructions": ""}
    fresh = {"role": "user", "content": "Why?"}
    assert adapter.logical_request == {"model": "text", "input": [*HISTORY, fresh], **current}
    TurnRunner(adapter, store=store).run("release", "Why?", model="text", instructions=instructions)
    assert endpoint.lookups == ["r2"]
    assert endpoint.posts[2:] == [{"model": "text", "previous_response_id": "r2", "input": [fresh], **current}]


def test_changed_history_spends_adapter_before_submission(exchange):
    store, endpoint, turn_id = exchange
    adapter = prepare(store, provider_for(endpoint), turn_id)
    store.append_user_message("release", "Another question")
    with pytest.raises(TurnError) as rejected:
        TurnRunner(adapter, store=store).run("release", "Now?", model="text", instructions="Use 3.14")
    assert isinstance(rejected.value.__cause__, ValueError)
    assert "differs" in str(rejected.value.__cause__)
    with pytest.raises(ValueError, match="spent"):
        adapter.create(LOGICAL)
    assert endpoint.posts == [PRIOR]
    assert endpoint.lookups == ["r1"]


def test_changed_question_cannot_use_approved_prefix(exchange):
    store, endpoint, turn_id = exchange
    adapter = prepare(store, provider_for(endpoint), turn_id)
    alias = copy(adapter)
    edited = adapter.logical_request
    edited["input"][-1]["content"] = "Instead?"
    with pytest.raises(ValueError, match="differs"):
        adapter.create(edited)
    with pytest.raises(ValueError, match="spent"):
        alias.create(LOGICAL)
    assert endpoint.posts == [PRIOR]


def test_history_already_changed_before_preparation(exchange):
    store, endpoint, turn_id = exchange
    store.append_user_message("release", "Already saved")
    before = store.events("release")
    with pytest.raises(ValueError, match="history"):
        prepare(store, provider_for(endpoint), turn_id)
    assert store.events("release") == before
    assert endpoint.lookups == []
    assert endpoint.posts == [PRIOR]


@pytest.mark.parametrize("combined", [False, True])
def test_cursor_cannot_hide_a_late_attempt(tmp_path, combined):
    path = tmp_path / "cursor.sqlite"
    with TurnStore(path) as store:
        store.create_session("release")
        store.begin_turn("release", "earlier", PRIOR)
    with service("cursor") as (url, requests, _):
        turn_id = start_cli(path, url, *(["--stream"] if combined else []))
        provider = provider_for(ResponsesClient(url, api_key="loopback-only-token", timeout=5))
        with TurnStore(path) as store:
            store.record_attempt("earlier", "late", {
                "type": "model_request", "name": "responses.create",
                "call_id": "earlier:model:0", "arguments": PRIOR,
            })
            if combined:
                store.append_user_message("release", "Already saved")
            before = store.events("release")
        with TurnStore(path, read_only=True) as store:
            with pytest.raises(ValueError, match="nonstreaming" if combined else "unresolved"):
                prepare(store, provider, turn_id, after_id=1, limit=1, max_effects=1)
            assert store.events("release") == before
        assert requests == [("POST", "/cursor/v1/responses", PRIOR | {"stream": combined})]


def test_unrelated_pending_attempts_require_complete_identity_page(exchange):
    store, endpoint, turn_id = exchange
    store.create_session("other")
    store.begin_turn("other", "unrelated", PRIOR)
    for index in (0, 1):
        store.record_attempt("unrelated", f"unknown-{index}", {
            "type": "model_request", "name": "responses.create",
            "call_id": f"unrelated:model:{index}", "arguments": PRIOR,
        })
    with pytest.raises(ValueError, match="unresolved"):
        prepare(store, provider_for(endpoint), turn_id, max_effects=1)
    assert endpoint.lookups == []
    assert prepare(store, provider_for(endpoint), turn_id, max_effects=2).logical_request == LOGICAL
    assert endpoint.lookups == ["r1"]
    assert endpoint.posts == [PRIOR]


def test_preparation_admission_precedes_lookup(exchange):
    store, endpoint, turn_id = exchange
    before = store.events("release")
    with pytest.raises(UnsupportedCapability, match="outcome_inspection"):
        prepare(store, provider_for(endpoint, inspection=False), turn_id)
    with pytest.raises(UnsupportedCapability, match="instructions"):
        prepare(store, provider_for(endpoint, instructions=False), turn_id, instructions="")
    for change in ({"model": "other"}, {"response_id": "stale"}, {"after_id": 1},
                   {"max_bytes": 1}, {"max_effects": 0}):
        with pytest.raises(ValueError):
            prepare(store, provider_for(endpoint), turn_id, **change)
    assert endpoint.lookups == []
    assert endpoint.posts == [PRIOR]
    assert store.events("release") == before


def test_unavailable_or_unconfirmed_parent_is_not_submitted(exchange):
    store, endpoint, turn_id = exchange
    before = store.events("release")
    for changed in (reply("other", "Old."), reply("r1", "Changed."), {"status": "in_progress"},
                    {"stream": True}):
        endpoint.parent = reply("r1", "Old.") | changed
        with pytest.raises(ResponsesProtocolError):
            prepare(store, provider_for(endpoint), turn_id)
    endpoint.parent = None
    with pytest.raises(ResponsesHTTPError) as missing:
        prepare(store, provider_for(endpoint), turn_id)
    assert missing.value.status_code == 404
    assert endpoint.lookups == ["r1"] * 5
    assert endpoint.posts == [PRIOR]
    assert store.events("release") == before


@pytest.mark.parametrize("change", ["tools", "stream", "prepared", "attempt", "response", "text", "refusal"])
def test_ineligible_journal_rejected_before_inspection(exchange, change):
    store, endpoint, original = exchange
    [saved] = store.recover("release")
    assert saved["turn_id"] == original
    proposal = saved["request"]
    publication = saved["response"]
    observed = saved["effects"][0]["result"]
    if change == "tools":
        proposal["tools"] = [{"type": "function", "name": "lookup"}]
    elif change == "stream":
        proposal["stream"] = True
    elif change == "prepared":
        proposal = {"schema": "plaino.session.proposal/1", "request": proposal, "context": {}}
    elif change == "response":
        observed["response"]["model"] = "another-model"
    elif change == "text":
        publication["messages"][1]["content"] = "Changed."
    elif change == "refusal":
        for output in (observed["response"]["output"], publication["output"], publication["responses"][0]["output"]):
            output[0]["content"] = [{"type": "refusal", "refusal": "Old."}]
    store.create_session("other")
    store.begin_turn("other", "saved", proposal)
    store.record_attempt("saved", "effect", {
        "type": "model_request", "name": "responses.create", "call_id": "saved:model:0",
        "arguments": proposal if change != "attempt" else proposal | {"instructions": "Different"},
    })
    store.record_observation("saved", "effect", observed)
    store.publish_turn("saved", publication)
    with pytest.raises(ValueError):
        prepare(store, provider_for(endpoint), "saved", session_id="other")
    assert endpoint.lookups == []
    assert endpoint.posts == [PRIOR]
