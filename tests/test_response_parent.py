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

from test_cli import (
    installed_cli, installed_quote_host, provider as weather_service, sse_reply, sse_wire, stream_events,
)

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
def service(route, *, echo_stream=True, completion=None, echo_parent=False):
    requests = []
    parent = reply("r1", "Old.") | (completion or {})
    retained = {"r1": parent}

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
            prefix = f"/{route}/v1/responses/"
            response_id = self.path.removeprefix(prefix)
            if not self.path.startswith(prefix) or response_id not in retained:
                self.send_error(404)
            else:
                self.respond(retained[response_id])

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
                response_id = f"r{len(retained) + 1}"
                response = reply(response_id, "Python 3.14 applies.")
                if echo_parent:
                    response.update(stream=body["stream"], previous_response_id=body["previous_response_id"])
                retained[response_id] = response
                self.respond(response)

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, args=(0.05,))
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/{route}/v1", requests, parent
        finally:
            server.shutdown()
            thread.join()


def run_cli(path, *options, installed=None):
    launcher = ["-m", "plaino.cli"]
    if installed is not None:
        _, target = installed
        launcher = ["-I", "-S", "-c", (
            "import sys,runpy;sys.path.insert(0," + repr(str(target)) + ");"
            "runpy.run_module('plaino.cli',run_name='__main__')"
        )]
    return subprocess.run(
        [sys.executable, "-B", "-W", "error", *launcher, "--state", str(path), *options],
        env={**os.environ, "PLAINO_PARENT_TEST": "loopback-only-token"},
        cwd=path.parent if installed is not None else None,
        text=True, capture_output=True, timeout=15,
    )


def start_cli(path, url, *options, installed=None):
    process = run_cli(path, "--base-url", url, "--model", "text", "--session-id", "release",
                      "--api-key-env", "PLAINO_PARENT_TEST", "--instructions", "Use 3.13",
                      *options, "Prior?", installed=installed)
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


def test_installed_parent_readback_rejects_changed_ancestry(tmp_path, installed_cli, installed_quote_host):
    path = tmp_path / "parent.sqlite"
    endpoint = "/parent/v1/responses"
    with service("parent") as (url, requests, parent):
        turn_id = start_cli(path, url, installed=installed_cli)
        journal = path.read_bytes()
        parent["previous_response_id"] = "foreign-parent"
        refused = installed_quote_host(r'''
import sys
from plaino.providers import ProviderCapabilities, ResponsesProvider
from plaino.response_parent import prepare_parent_turn
from plaino.responses import ResponsesClient, ResponsesProtocolError
from plaino.session import prepare_conversation_history
from plaino.store import TurnStore

path, url, turn_id = sys.argv[1:]
client = ResponsesClient(url, api_key="loopback-only-token", timeout=5)
provider = ResponsesProvider(client, inspect=client.retrieve, capabilities=ProviderCapabilities(
    message_roles={"user"}, instructions=True, outcome_inspection=True))
question = dict(session_id="release", user_input="Now?", model="text", instructions="Use 3.14")
with TurnStore(path, read_only=True) as store:
    saved = store.recover("release")
    events = store.events("release")
    adapter = None
    try:
        adapter = prepare_parent_turn(store, provider, turn_id=turn_id, response_id="r1",
                                      limit=2, max_effects=2, max_bytes=16384, **question)
    except ResponsesProtocolError as error:
        assert str(error) == "Parent readback does not match the saved response"
    else:
        raise AssertionError("Changed ancestry accepted")
    assert adapter is None
    assert store.recover("release") == saved
    assert store.events("release") == events
    assert prepare_conversation_history(store.messages("release")) == [
        {"role": "user", "content": "Prior?"}, {"role": "assistant", "content": "Old."}]
    assert question["instructions"] == "Use 3.14"
print("contradictory parent refused")
''', str(path), url, turn_id)
        assert refused == "contradictory parent refused\n"
        print(refused, end="")
        assert path.read_bytes() == journal
        assert requests == [("POST", endpoint, PRIOR | {"stream": False}), ("GET", endpoint + "/r1")]
        parent["previous_response_id"] = None
        answer = installed_quote_host(r'''
import sys
from plaino.providers import ProviderCapabilities, ResponsesProvider
from plaino.response_parent import prepare_parent_turn
from plaino.responses import ResponsesClient
from plaino.session import TurnRunner
from plaino.store import TurnStore

path, url, turn_id = sys.argv[1:]
client = ResponsesClient(url, api_key="loopback-only-token", timeout=5)
provider = ResponsesProvider(client, inspect=client.retrieve, capabilities=ProviderCapabilities(
    message_roles={"user"}, instructions=True, outcome_inspection=True))
question = dict(session_id="release", user_input="Now?", model="text", instructions="Use 3.14")
with TurnStore(path, read_only=True) as store:
    adapter = prepare_parent_turn(store, provider, turn_id=turn_id, response_id="r1",
                                  limit=2, max_effects=2, max_bytes=16384, **question)
with TurnStore(path) as store:
    result = TurnRunner(adapter, store=store).run(**question)
    print(result.messages[-1]["content"])
''', str(path), url, turn_id)
        assert answer == "Python 3.14 applies.\n"
        print(answer, end="")
        assert requests == [("POST", endpoint, PRIOR | {"stream": False}), ("GET", endpoint + "/r1"),
                            ("GET", endpoint + "/r1"), ("POST", endpoint, NATIVE | {"stream": False})]
    with TurnStore(path, read_only=True) as store:
        assert prepare_conversation_history(store.messages("release")) == HISTORY
        assert [turn["request"] for turn in store.recover("release")] == [PRIOR, LOGICAL]
    with closing(sqlite3.connect(path)) as database:
        assert database.execute(
            "SELECT count(*), count(response_json) FROM turns WHERE session_id='release'"
        ).fetchone() == (2, 2)
        assert database.execute("SELECT count(*), count(result_json) FROM effects").fetchone() == (2, 2)


def test_installed_parent_continuation_preserves_matching_ancestry(tmp_path, installed_cli, installed_quote_host):
    path = tmp_path / "parent-chain.sqlite"
    endpoint = "/parent/v1/responses"
    fresh = {"role": "user", "content": "Why?"}
    with service("parent", completion={"previous_response_id": None}, echo_parent=True) as (url, requests, _):
        turn_id = start_cli(path, url, installed=installed_cli)
        for response_id, text, history in (("r1", "Now?", HISTORY[:3]), ("r2", "Why?", [*HISTORY, fresh])):
            publication = installed_quote_host(r'''
import json
import sys
from pathlib import Path
from plaino.providers import ProviderCapabilities, ResponsesProvider
from plaino.response_parent import prepare_parent_turn
from plaino.responses import ResponsesClient
from plaino.session import TurnRunner
from plaino.store import TurnStore

path, url, turn_id, response_id, text, history = sys.argv[1:]
client = ResponsesClient(url, api_key="loopback-only-token", timeout=5)
provider = ResponsesProvider(client, inspect=client.retrieve, capabilities=ProviderCapabilities(
    message_roles={"user"}, instructions=True, outcome_inspection=True))
question = dict(session_id="release", user_input=text, model="text", instructions="Use 3.14")
before = Path(path).read_bytes()
with TurnStore(path, read_only=True) as store:
    adapter = prepare_parent_turn(store, provider, turn_id=turn_id, response_id=response_id,
                                  limit=3, max_effects=3, max_bytes=32768, **question)
    assert adapter.logical_request == dict(model="text", instructions="Use 3.14", input=json.loads(history))
    assert adapter.native_request == dict(model="text", instructions="Use 3.14",
        previous_response_id=response_id, input=[dict(role="user", content=text)])
assert Path(path).read_bytes() == before
with TurnStore(path) as store:
    result = TurnRunner(adapter, store=store).run(**question)
    assert result.messages[-1]["content"] == "Python 3.14 applies."
    print(result.turn_id)
''', str(path), url, turn_id, response_id, text, json.dumps(history))
            turn_id = publication.strip()
        assert requests == [("POST", endpoint, PRIOR | {"stream": False}), ("GET", endpoint + "/r1"),
                            ("POST", endpoint, NATIVE | {"stream": False}), ("GET", endpoint + "/r2"),
                            ("POST", endpoint, {"model": "text", "instructions": "Use 3.14",
                                                "input": [fresh], "previous_response_id": "r2", "stream": False})]
    with TurnStore(path, read_only=True) as store:
        assert prepare_conversation_history(store.messages("release")) == [
            *HISTORY, fresh, {"role": "assistant", "content": "Python 3.14 applies."}]
        turns = store.recover("release")
        assert [turn["status"] for turn in turns] == ["published"] * 3
        assert [turn["effects"][0]["result"]["response"]["previous_response_id"] for turn in turns] == [None, "r1", "r2"]
        assert turns[-1]["request"] == {"model": "text", "instructions": "Use 3.14", "input": [*HISTORY, fresh]}
    with closing(sqlite3.connect(path)) as database:
        assert database.execute(
            "SELECT count(*), count(response_json) FROM turns WHERE session_id='release'"
        ).fetchone() == (3, 3)
    print("matching parent continued")


def test_installed_independent_parent_after_other_stream_loss(
    tmp_path, installed_cli, installed_quote_host, weather_service,
):
    path = tmp_path / "turns.sqlite"
    weather_url, weather_posts, replies = weather_service
    partial = stream_events("Partial")[:-1]
    replies.append(sse_reply(sse_wire(partial)))
    weather = ["--session-id", "weather", "--durable-stream"]
    send = [*weather, "--model", "text", "--base-url", weather_url, "--anonymous"]
    endpoint = "/parent/v1/responses"
    with service("parent") as (url, requests, _):
        turn_id = start_cli(path, url, installed=installed_cli)
        stopped = run_cli(path, *send, "Rain?", installed=installed_cli)
        assert (stopped.returncode, stopped.stdout) == (1, "Partial")
        assert "displayed text is partial" in stopped.stderr
        with TurnStore(path, read_only=True) as store:
            [interrupted] = store.recover("weather")
            model, publication, evidence = interrupted["effects"]
            assert [effect["tool_call"]["type"] for effect in (model, publication, evidence)] == [
                "model_request", "stream_publication", "stream_evidence",
            ]
            assert model["result"] is publication["result"] is None
            assert evidence["tool_call"]["arguments"]["observation"]["raw_evidence"] == partial
            assert not store.messages("weather")

        answer = installed_quote_host(r'''
import sys
from pathlib import Path

from plaino.providers import ProviderCapabilities, ResponsesProvider
from plaino.response_parent import prepare_parent_turn
from plaino.responses import ResponsesClient
from plaino.session import TurnRunner
from plaino.store import TurnStore

path, url, turn_id = sys.argv[1:]
client = ResponsesClient(url, api_key="loopback-only-token", timeout=5)
provider = ResponsesProvider(client, inspect=client.retrieve, capabilities=ProviderCapabilities(
    message_roles={"user"}, instructions=True, outcome_inspection=True))
question = dict(session_id="release", user_input="Now?", model="text", instructions="Use 3.14")
selection = dict(turn_id=turn_id, response_id="r1", limit=1, max_effects=1, max_bytes=16384)
before = Path(path).read_bytes()
with TurnStore(path, read_only=True) as store:
    try:
        prepare_parent_turn(store, provider, **selection, **question)
    except ValueError as error:
        assert "unresolved attempts" in str(error)
    else:
        raise AssertionError("Default accepted an incomplete pending page")
    adapter = prepare_parent_turn(store, provider, independent_session=True, **selection, **question)
assert Path(path).read_bytes() == before
with TurnStore(path) as store:
    result = TurnRunner(adapter, store=store).run(**question)
    print(result.messages[-1]["content"])
''', str(path), url, turn_id)
        assert answer == "Python 3.14 applies.\n"
        print(answer, end="")
        assert requests == [("POST", endpoint, PRIOR | {"stream": False}), ("GET", endpoint + "/r1"),
                            ("POST", endpoint, NATIVE | {"stream": False})]

    blocked = run_cli(path, *send, "Rain?", installed=installed_cli)
    assert (blocked.returncode, blocked.stdout) == (1, "")
    assert "retained outcomes require inspection" in blocked.stderr
    status = run_cli(path, *weather, "--state-status", installed=installed_cli)
    assert (status.returncode, status.stderr) == (0, "")
    [pending] = json.loads(status.stdout)["turns"]
    assert pending["turn_id"] == interrupted["turn_id"]
    assert pending["status"] == "needs_reconciliation"
    assert [(effect["effect_id"], effect["status"]) for effect in pending["effects"]] == [
        (model["effect_id"], "unknown"), (publication["effect_id"], "unknown"),
        (evidence["effect_id"], "observed"),
    ]
    print(status.stdout, end="")
    assert [post["path"] for post in weather_posts] == ["/v1/responses"]
    assert weather_posts[0]["body"] == {"model": "text", "stream": True,
                                       "input": [{"role": "user", "content": "Rain?"}]}
    with TurnStore(path, read_only=True) as store:
        assert prepare_conversation_history(store.messages("release")) == HISTORY
        release = store.recover("release")
        assert [turn["status"] for turn in release] == ["published", "published"]
        assert [turn["request"] for turn in release] == [PRIOR, LOGICAL]
        assert store.recover("weather") == [interrupted]
        assert not store.messages("weather")


def test_continue_cli_parent_with_null_completion(tmp_path):
    path = tmp_path / "null.sqlite"
    endpoint = "/parent/v1/responses"
    with service("parent", completion={"incomplete_details": None}) as (url, requests, parent):
        turn_id = start_cli(path, url)
        assert parent == reply("r1", "Old.") | {"stream": False, "incomplete_details": None}
        provider = provider_for(ResponsesClient(url, api_key="loopback-only-token", timeout=5))
        before = path.read_bytes()
        with TurnStore(path, read_only=True) as store:
            adapter = prepare(store, provider, turn_id)
            assert adapter.logical_request == LOGICAL
            assert adapter.native_request == NATIVE
        assert path.read_bytes() == before
        assert requests == [("POST", endpoint, PRIOR | {"stream": False}), ("GET", endpoint + "/r1")]
        with TurnStore(path) as store:
            result = TurnRunner(adapter, store=store).run(
                "release", "Now?", model="text", instructions="Use 3.14",
            )
            assert result.messages == tuple(HISTORY[2:])
        assert requests == [("POST", endpoint, PRIOR | {"stream": False}), ("GET", endpoint + "/r1"),
                            ("POST", endpoint, NATIVE | {"stream": False})]
    with closing(sqlite3.connect(path)) as database:
        rows = database.execute(
            "SELECT request_json, response_json FROM turns WHERE session_id='release' ORDER BY rowid"
        ).fetchall()
        assert [json.loads(request) for request, _ in rows] == [PRIOR, LOGICAL]
        assert [json.loads(response)["responses"] for _, response in rows] == [
            [parent], [reply("r2", "Python 3.14 applies.")]]
    with TurnStore(path, read_only=True) as store:
        assert prepare_conversation_history(store.messages("release")) == HISTORY
    print(result.messages[-1]["content"])


@pytest.mark.parametrize("where", ["saved", "readback"])
@pytest.mark.parametrize("details", [
    pytest.param({"reason": "max_output_tokens", "private": "parent-payload-marker"}, id="reason"),
    pytest.param({}, id="empty-object"), pytest.param(False, id="false"),
    pytest.param(0, id="zero"), pytest.param("", id="empty-text"), pytest.param([], id="empty-list"),
])
def test_installed_cli_refuses_incomplete_parent(installed_cli, tmp_path, where, details):
    """Reject historical saved contradictions and newly contradictory readbacks.

    Seed the historical journal from a valid CLI exchange, not a publication
    that the current runner must reject.
    """
    _, target = installed_cli
    path = tmp_path / "parent.sqlite"
    endpoint = "/parent/v1/responses"
    contradiction = {"incomplete_details": details}

    def snapshot():
        with closing(sqlite3.connect(path)) as database:
            return {table: database.execute(f"SELECT * FROM {table} ORDER BY rowid").fetchall()
                    for table in ("sessions", "turns", "messages", "effects", "events")}

    with service("parent", completion=contradiction if where == "saved" else {}) as (url, requests, parent):
        if where == "saved":
            parent.pop("incomplete_details")
        turn_id = start_cli(path, url, installed=installed_cli)
        if where == "saved":
            with TurnStore(path, read_only=True) as store:
                [saved] = store.recover("release")
            parent.update(contradiction)
            [effect] = saved["effects"]
            effect["result"]["response"].update(contradiction)
            saved["response"]["responses"][0].update(contradiction)
            path = tmp_path / "historical-parent.sqlite"
            with TurnStore(path) as store:
                store.create_session("release")
                store.begin_turn("release", turn_id, saved["request"])
                store.record_attempt(turn_id, effect["effect_id"], effect["tool_call"])
                store.record_observation(turn_id, effect["effect_id"], effect["result"])
                store.publish_turn(turn_id, saved["response"])
        original = json.loads(json.dumps(parent))
        before = snapshot()
        assert len(before["turns"]) == len(before["messages"]) == len(before["effects"]) == 1
        [(saved_turn, session_id, request, publication)] = before["turns"]
        assert (saved_turn, session_id, json.loads(request)) == (turn_id, "release", PRIOR)
        assert json.loads(publication)["responses"] == [original]
        [(_, effect_turn, call_id, call, observation)] = before["effects"]
        assert (effect_turn, call_id) == (turn_id, f"{turn_id}:model:0")
        assert json.loads(call)["arguments"] == PRIOR
        assert json.loads(observation) == {"type": "model_response", "response": original}
        if where == "readback":
            parent.update(contradiction)
        journal = path.read_bytes()
        host = r'''
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from plaino import response_parent
from plaino.providers import ProviderCapabilities, ResponsesProvider
from plaino.responses import ResponsesClient, ResponsesProtocolError
from plaino.session import prepare_conversation_history
from plaino.store import TurnStore

assert Path(response_parent.__file__).resolve().is_relative_to(Path(sys.argv[1]).resolve())
client = ResponsesClient(sys.argv[3], api_key="loopback-only-token", timeout=5)
provider = ResponsesProvider(client, inspect=client.retrieve, capabilities=ProviderCapabilities(
    message_roles={"user"}, instructions=True, outcome_inspection=True))
question = dict(session_id="release", user_input="Now?", model="text", instructions="Use 3.14")
expected = ValueError if sys.argv[5] == "saved" else ResponsesProtocolError
message = ("Expected the selected completed response with one answer" if sys.argv[5] == "saved"
           else "Parent readback does not match the saved response")
with TurnStore(sys.argv[2], read_only=True) as store:
    [saved] = store.recover("release")
    assert saved["turn_id"] == sys.argv[4]
    assert saved["request"]["instructions"] == "Use 3.13"
    history = [{"role": "user", "content": "Prior?"}, {"role": "assistant", "content": "Old."}]
    assert prepare_conversation_history(store.messages("release")) == history
    adapter = None
    try:
        adapter = response_parent.prepare_parent_turn(
            store, provider, turn_id=sys.argv[4], response_id="r1",
            limit=2, max_effects=2, max_bytes=16_384, **question)
    except expected as error:
        assert str(error) == message
    else:
        raise AssertionError("Contradictory completion accepted")
    assert adapter is None
    assert question == dict(session_id="release", user_input="Now?", model="text", instructions="Use 3.14")
    assert store.recover("release") == [saved]
    assert prepare_conversation_history(store.messages("release")) == history
print("contradictory parent rejected; no follow-up sent")
'''
        process = subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-W", "error", "-c", host,
             str(target), str(path), url, turn_id, where],
            cwd=tmp_path, text=True, capture_output=True, timeout=15,
        )
        assert (process.returncode, process.stdout, process.stderr) == (
            0, "contradictory parent rejected; no follow-up sent\n", "")
        assert requests == [("POST", endpoint, PRIOR | {"stream": False})] + (
            [("GET", endpoint + "/r1")] if where == "readback" else [])
        assert path.read_bytes() == journal
        assert snapshot() == before
        with closing(sqlite3.connect(path)) as database:
            assert database.execute("SELECT count(*) FROM turns WHERE session_id='release'").fetchone() == (1,)
            assert database.execute("SELECT count(*) FROM messages WHERE session_id='release'").fetchone() == (1,)
            assert database.execute("SELECT count(*), count(result_json) FROM effects").fetchone() == (1, 1)
        print(process.stdout, end="")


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
            published = store.recover("release")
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
            uncertain = store.recover("release")
            assert uncertain[0] == published[0]
            assert uncertain[-1]["effects"][0]["result"] is None
        journal = path.read_bytes()
        with TurnStore(path) as store:
            assert store.recover("release") == uncertain
            with pytest.raises(ValueError, match="latest"):
                prepare(store, provider, turn_id)
            with pytest.raises(TurnError) as successor:
                TurnRunner(provider, store=store).run("release", "Next?", model="text")
            assert successor.value.code == "needs_reconciliation"
            print(successor.value.code)
            assert prepare_conversation_history(store.messages("release")) == HISTORY[:2]
            assert store.recover("release") == uncertain
        assert path.read_bytes() == journal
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


@pytest.mark.parametrize("independent", [False, True])
def test_changed_history_spends_adapter_before_submission(exchange, independent):
    store, endpoint, turn_id = exchange
    adapter = prepare(store, provider_for(endpoint), turn_id, independent_session=independent)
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


@pytest.mark.parametrize("independent", [False, True])
def test_history_already_changed_before_preparation(exchange, independent):
    store, endpoint, turn_id = exchange
    store.append_user_message("release", "Already saved")
    before = store.events("release")
    with pytest.raises(ValueError, match="history"):
        prepare(store, provider_for(endpoint), turn_id, independent_session=independent)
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


def test_independent_parent_requires_complete_session_before_lookup(tmp_path):
    path = tmp_path / "release.sqlite"
    endpoint = Endpoint()
    provider = provider_for(endpoint)
    with TurnStore(path) as store:
        store.create_session("release")
        store.begin_turn("release", "earlier", PRIOR)
        tip = TurnRunner(endpoint, store=store).run("release", "Prior?", model="text", instructions="Use 3.13")
        store.record_attempt("earlier", "late", {
            "type": "model_request", "name": "responses.create",
            "call_id": "earlier:model:0", "arguments": PRIOR,
        })
    with TurnStore(path, read_only=True) as store:
        for changes, reason in [({"after_id": 1}, "after_id"), ({"limit": 1}, "latest"),
                                ({"max_effects": 1}, "max_effects"), ({"max_bytes": 1}, "max_bytes"),
                                ({}, "unresolved")]:
            with pytest.raises(ValueError, match=reason):
                prepare(store, provider, tip.turn_id, independent_session=True, **changes)
    assert endpoint.lookups == []
    assert endpoint.posts == [PRIOR]


def test_independent_parent_keeps_full_history_and_checks_readback(exchange):
    store, endpoint, first_id = exchange
    provider = provider_for(endpoint)
    second = TurnRunner(endpoint, store=store).run("release", "Now?", model="text", instructions="Use 3.14")
    selection = dict(independent_session=True, response_id="r2", user_input="Why?")
    with pytest.raises(ValueError, match="latest"):
        prepare(store, provider, first_id, **selection)
    assert endpoint.lookups == []
    endpoint.parent = reply("r2", "Changed.")
    with pytest.raises(ResponsesProtocolError, match="readback"):
        prepare(store, provider, second.turn_id, **selection)
    assert endpoint.lookups == ["r2"]
    endpoint.parent = second.responses[0]
    store.create_session("other")
    store.begin_turn("other", "unrelated", PRIOR)
    store.record_attempt("unrelated", "large-" + "x" * 16_384, {
        "type": "model_request", "name": "responses.create",
        "call_id": "unrelated:model:0", "arguments": PRIOR,
    })
    with pytest.raises(ValueError, match="max_metadata_bytes"):
        prepare(store, provider, second.turn_id, response_id="r2", user_input="Why?")
    adapter = prepare(store, provider, second.turn_id, **selection)
    assert adapter.logical_request["input"] == [*HISTORY, {"role": "user", "content": "Why?"}]
    assert endpoint.lookups == ["r2", "r2"]
    assert endpoint.posts == [PRIOR, LOGICAL]


def test_preparation_admission_precedes_lookup(exchange):
    store, endpoint, turn_id = exchange
    before = store.events("release")
    for invalid in (0, 1, None, "false"):
        with pytest.raises(TypeError, match="independent_session"):
            prepare(store, provider_for(endpoint), turn_id, independent_session=invalid)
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


@pytest.mark.parametrize("saved, echoed, accepted", [
    ({}, {"previous_response_id": None}, True),
    ({"previous_response_id": None}, {"previous_response_id": None}, True),
    ({"previous_response_id": None}, {}, True),
    ({"previous_response_id": "Root"}, {}, True),
    ({"previous_response_id": "Root"}, {"previous_response_id": "Root"}, True),
    ({}, {"previous_response_id": "foreign-parent"}, False),
    ({"previous_response_id": "Root"}, {"previous_response_id": "foreign-parent"}, False),
    ({"previous_response_id": "Root"}, {"previous_response_id": None}, False),
    ({"previous_response_id": "Root"}, {"previous_response_id": "root"}, False),
    ({"previous_response_id": "Root"}, {"previous_response_id": "r1"}, False),
    ({}, {"previous_response_id": False}, False),
    ({}, {"previous_response_id": 0}, False),
    ({}, {"previous_response_id": []}, False),
    ({}, {"previous_response_id": {}}, False),
    ({"previous_response_id": 1}, {"previous_response_id": True}, False),
    ({"previous_response_id": 1}, {"previous_response_id": 1.0}, False),
])
def test_parent_echo_matches_saved_observation(tmp_path, saved, echoed, accepted):
    path = tmp_path / "ancestry.sqlite"
    endpoint = Endpoint()
    endpoint.parent.update(saved)
    with TurnStore(path) as store:
        store.create_session("release")
        first = TurnRunner(endpoint, store=store).run("release", "Prior?", model="text", instructions="Use 3.13")
    endpoint.parent = reply("r1", "Old.") | {"stream": False} | echoed
    before = path.read_bytes()
    with TurnStore(path, read_only=True) as store:
        if accepted:
            adapter = prepare(store, provider_for(endpoint), first.turn_id)
            assert adapter.logical_request == LOGICAL
            assert adapter.native_request == NATIVE
        else:
            with pytest.raises(ResponsesProtocolError) as rejected:
                prepare(store, provider_for(endpoint), first.turn_id)
            assert str(rejected.value) == "Parent readback does not match the saved response"
    assert endpoint.posts == [PRIOR]
    assert endpoint.lookups == ["r1"]
    assert path.read_bytes() == before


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
