"""Serialized Python host and installed terminal chat on the same journal."""

from contextlib import closing
import json
import os
import sqlite3
import subprocess
import sys
from textwrap import dedent

import pytest

from plaino.context import Record, Source, select
from plaino.conversation_context import ConversationBinding, prepare_conversation_context
from plaino.governing_state import GoverningStore
from plaino.responses import ResponsesClient
from plaino.session import TurnError, TurnRunner, prepare_conversation_history
from plaino.store import TurnStore
from test_cli import (
    KEY, adopt_cli_rule, completed, installed_cli, provider, saved_state_snapshot,
    sse_reply, sse_wire, stream_events,
)


@pytest.fixture
def terminal(installed_cli, provider):
    destination, target = installed_cli
    bootstrap = (
        f"import sys,runpy;sys.path.insert(0,{str(target)!r});"
        "runpy.run_module('plaino.cli',run_name='__main__')"
    )

    def run(state, *args, prompt=None, rules=None):
        options = ["--state", state, *args] if state is not None else list(args)
        if prompt is not None:
            route = state.stem if state is not None else "independent"
            base = provider[0].removesuffix("/v1") + f"/{route}/v1"
            if state is not None:
                options.append("--durable-stream")
            options.extend(["--base-url", base, "--api-key-env", "CHAT_KEY",
                            "--model", "fixture-model", prompt])
        if rules is not None:
            options.extend(["--governing-state", rules, "--project-scope", "catalogue"])
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-W", "error", "-c", bootstrap, *options],
            cwd=destination, env={**os.environ, "CHAT_KEY": KEY}, input="", capture_output=True,
            encoding="utf-8", timeout=15,
        )
        assert KEY not in result.stdout + result.stderr
        print(result.stdout, end="")
        print(result.stderr, end="", file=sys.stderr)
        return result

    return run


def inspect_status(terminal, state, *, durable=True):
    """Validate admitted identities and the closed base schema; return the original report."""
    before = saved_state_snapshot(state)
    result = terminal(state, "--state-status", *(["--durable-stream"] if durable else []))
    assert (result.returncode, result.stderr) == (0, "")
    assert saved_state_snapshot(state) == before
    status = json.loads(result.stdout)
    assert status.keys() == {"session_id", "turns"} and status["session_id"] == "chat"
    with closing(sqlite3.connect(state)) as db:
        identities = {
            (turn_id, effect_id): response_id for turn_id, effect_id, response_id in db.execute(
                "SELECT turn_id, effect_id, json_extract(tool_call_json, '$.arguments.observation.response_id') "
                "FROM effects WHERE json_extract(tool_call_json, '$.type')='stream_evidence' "
                "AND json_type(tool_call_json, '$.arguments.observation.response_id')='text' "
                "AND length(json_extract(tool_call_json, '$.arguments.observation.response_id'))>0"
            )
        }
    for turn in status["turns"]:
        assert turn.keys() == {"turn_id", "effects", "status"}
        base_effects = []
        for effect in turn["effects"]:
            base_effect = effect.copy()
            response_id = identities.get((turn["turn_id"], effect["effect_id"]))
            if response_id is not None:
                assert base_effect.get("response_id") == response_id
                del base_effect["response_id"]
            base_effects.append(base_effect)
        turn = {**turn, "effects": base_effects}
        assert all(effect.keys() == {"effect_id", "call_id", "status"} for effect in turn["effects"])
    return status["turns"]


def assert_fenced(terminal, state, rules=None):
    before = saved_state_snapshot(state)
    turns = inspect_status(terminal, state)
    result = terminal(state, prompt="Do not send", rules=rules)
    assert (result.returncode, result.stdout) == (1, "")
    assert "retained outcomes require inspection" in result.stderr
    assert "retained outcomes require inspection; no work sent" in result.stderr
    assert json.loads(result.stderr.splitlines()[-1]) == {"session_id": "chat", "turns": turns}
    assert saved_state_snapshot(state) == before
    return turns


def test_status_schema_rejects_unretained_identity_and_extra_fields(terminal, provider, tmp_path):
    state = tmp_path / "schema.sqlite"
    provider[2].append(sse_reply(sse_wire(stream_events("Preview")[:-1])))
    stopped = terminal(state, prompt="Question?")
    assert (stopped.returncode, stopped.stdout) == (1, "Preview")
    assert "displayed text is partial" in stopped.stderr
    before = saved_state_snapshot(state)
    turns = inspect_status(terminal, state)
    turn, = turns
    model, publication, diagnostic = turn["effects"]
    assert model["status"] == publication["status"] == "unknown"
    assert diagnostic["status"] == "observed" and diagnostic["response_id"] == "resp_fixture"

    for change in ("missing_identity", "wrong_identity", "extra_field", "model_identity"):
        status = json.loads(json.dumps({"session_id": "chat", "turns": turns}))
        effects = status["turns"][0]["effects"]
        if change == "missing_identity":
            del effects[2]["response_id"]
        elif change == "wrong_identity":
            effects[2]["response_id"] = "resp_other"
        elif change == "extra_field":
            effects[2]["preview"] = "must not appear"
        else:
            effects[0]["response_id"] = diagnostic["response_id"]

        def altered_status(*args):
            return subprocess.CompletedProcess(args, 0, json.dumps(status), "")

        with pytest.raises(AssertionError):
            inspect_status(altered_status, state)

    assert saved_state_snapshot(state) == before and len(provider[1]) == 1


@pytest.fixture
def installed_host(installed_cli, provider):
    destination, target = installed_cli
    setup = """
import json, os, sys
from pathlib import Path
target, origin, state = sys.argv[1:]
sys.path.insert(0, target)
from plaino.composition import compose_host
from plaino.providers import FixtureProvider, ProviderCapabilities, ResponsesProvider, UnsupportedCapability
from plaino.responses import ResponsesClient
from plaino.store import TurnStore
from plaino.streaming_store import DurableStreamingTurnError

def client(route):
    return ResponsesClient(f"{origin}/{route}/v1", api_key=os.environ["CHAT_KEY"], timeout=5)

roles = {"user", "assistant"}
supported = ResponsesProvider(client(Path(state).stem),
                              capabilities=ProviderCapabilities(message_roles=roles, streaming=True))
"""

    def run(state, script):
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-W", "error", "-c", setup + dedent(script),
             target, provider[0].removesuffix("/v1"), state], cwd=destination,
            env={**os.environ, "CHAT_KEY": KEY}, capture_output=True, encoding="utf-8", timeout=15,
        )
        assert KEY not in result.stdout + result.stderr
        assert (result.returncode, result.stderr) == (0, ""), result.stderr
        return result.stdout

    return run


def first_exchange(terminal, provider, state):
    provider[2].append(sse_reply(sse_wire(stream_events("Earlier answer."))))
    first = terminal(state, prompt="First question?")
    assert (first.returncode, first.stdout, first.stderr) == (0, "Earlier answer.\n", "")
    assert [post["path"] for post in provider[1]] == [f"/{state.stem}/v1/responses"]
    assert provider[1][0]["body"]["input"] == [{"role": "user", "content": "First question?"}]


def test_declared_stream_mismatch_leaves_cli_chat_resumable(terminal, installed_host, provider, tmp_path):
    state = tmp_path / "switch.sqlite"
    _, posts, replies = provider
    first_exchange(terminal, provider, state)
    before = saved_state_snapshot(state)
    installed_host(state, """
        class DirectOnly:
            def submit(self, request):
                raise AssertionError("unexpected submission")

        def rejected(operation):
            try:
                operation()
            except UnsupportedCapability as error:
                assert error.capability == "streaming"
            else:
                raise AssertionError("unavailable stream accepted")

        disabled = ProviderCapabilities(message_roles=roles, streaming=False)
        rejected(lambda: disabled.require(ProviderCapabilities(streaming=True)))
        with TurnStore(state) as store:
            for adapter in (ResponsesProvider(client("disabled"), capabilities=disabled),
                            FixtureProvider(DirectOnly(), capabilities=disabled)):
                rejected(lambda: compose_host(adapter, store=store, streaming=True))
                assert compose_host(adapter, store=store).streams is None
    """)
    assert saved_state_snapshot(state) == before
    first, = inspect_status(terminal, state)
    assert first["status"] == "published" and len(posts) == 1

    replies.append(sse_reply(sse_wire(stream_events("Second answer."))))
    installed_host(state, """
        with TurnStore(state) as store:
            host = compose_host(supported, store=store, streaming=True)
            host.streams.run("chat", "Second question?", model="fixture-model")
    """)
    replies.append(sse_reply(sse_wire(stream_events("Resumed."))))
    resumed = terminal(state, prompt="Continue?")
    assert (resumed.returncode, resumed.stdout, resumed.stderr) == (0, "Resumed.\n", "")
    assert [post["path"] for post in posts] == ["/switch/v1/responses"] * 3
    dialogue = [
        {"role": "user", "content": "First question?"}, {"role": "assistant", "content": "Earlier answer."},
        {"role": "user", "content": "Second question?"}, {"role": "assistant", "content": "Second answer."},
        {"role": "user", "content": "Continue?"}, {"role": "assistant", "content": "Resumed."},
    ]
    assert [post["body"] for post in posts] == [
        {"model": "fixture-model", "stream": True, "input": dialogue[:end]} for end in (1, 3, 5)
    ]
    with closing(sqlite3.connect(state)) as db:
        rows = db.execute("SELECT response_json FROM turns WHERE session_id='chat' ORDER BY rowid")
        assert [json.loads(row[0])["messages"] for row in rows] == [dialogue[:2], dialogue[2:4], dialogue[4:]]
        assert db.execute("SELECT count(*) FROM effects WHERE result_json IS NULL").fetchone() == (0,)


def test_declared_stream_disconnect_still_fences_cli_reentry(terminal, installed_host, provider, tmp_path):
    state = tmp_path / "lost.sqlite"
    _, posts, replies = provider
    first_exchange(terminal, provider, state)
    replies.append(sse_reply(sse_wire(stream_events("Unfinished preview")[:-1])))
    stopped = installed_host(state, """
        with TurnStore(state) as store:
            host = compose_host(supported, store=store, streaming=True)
            previews = []
            try:
                host.streams.run("chat", "Second question?", model="fixture-model", on_output=previews.append)
            except DurableStreamingTurnError as error:
                assert error.code == "stream_unknown" and not error.evidence_write_failed
                assert [output.event.text for output in previews if output.event.text] == ["Unfinished preview"]
                print(json.dumps([error.turn_id, error.effect_id]))
            else:
                raise AssertionError("published a disconnected stream")
    """)
    turn_id, model_id = json.loads(stopped)
    assert [post["path"] for post in posts] == ["/lost/v1/responses"] * 2
    assert posts[1]["body"]["input"] == [
        {"role": "user", "content": "First question?"}, {"role": "assistant", "content": "Earlier answer."},
        {"role": "user", "content": "Second question?"},
    ]
    before = saved_state_snapshot(state)
    with closing(sqlite3.connect(state)) as db:
        first, lost = db.execute("SELECT turn_id, response_json FROM turns WHERE session_id='chat' ORDER BY rowid")
        assert first[1] is not None and lost == (turn_id, None)
        assert db.execute("SELECT count(*) FROM messages").fetchone() == (1,)
        unknown = db.execute(
            "SELECT json_extract(tool_call_json, '$.type'), effect_id FROM effects "
            "WHERE turn_id=? AND result_json IS NULL ORDER BY rowid", (turn_id,),
        ).fetchall()
        model, publication = unknown
        assert model == ("model_request", model_id) and publication[0] == "stream_publication"

    installed_host(state, """
        with TurnStore(state) as store:
            replacement = compose_host(client("replacement"), store=store, streaming=True)
            try:
                replacement.streams.run("chat", "Continue?")
            except DurableStreamingTurnError as error:
                assert error.code == "needs_reconciliation"
            else:
                raise AssertionError("switching clients bypassed recovery")
    """)
    published, pending = assert_fenced(terminal, state)
    assert (published["turn_id"], published["status"]) == (first[0], "published")
    assert (pending["turn_id"], pending["status"]) == (turn_id, "needs_reconciliation")
    assert [effect["effect_id"] for effect in pending["effects"] if effect["status"] == "unknown"] == [
        model_id, publication[1],
    ]
    assert saved_state_snapshot(state) == before and len(posts) == 2

    replies.append(completed("Independent answer."))
    independent = terminal(None, "--instructions", "Use Python 3.14", prompt="Independent question?")
    assert (independent.returncode, independent.stdout, independent.stderr) == (0, "Independent answer.\n", "")
    assert len(posts) == 3 and posts[-1]["path"] == "/independent/v1/responses"
    assert posts[-1]["body"] == {
        "model": "fixture-model", "stream": False, "instructions": "Use Python 3.14",
        "input": [{"role": "user", "content": "Independent question?"}],
    }
    assert saved_state_snapshot(state) == before


def failed_publication(state, rules, client):
    def passage(key, role, text):
        record = Record(Source("chat", key, "1", role), text)
        return select(record, start=0, end=len(text))

    authority = GoverningStore(rules, read_only=True).load("catalogue")
    with closing(sqlite3.connect(state)) as db, db:
        db.execute("""CREATE TRIGGER reject_publication BEFORE INSERT ON events
            WHEN NEW.kind = 'published' BEGIN SELECT RAISE(ABORT, 'publication fault'); END""")
    with TurnStore(state) as store:
        recent = prepare_conversation_history(store.messages("chat"))
        prepared = prepare_conversation_context(
            ConversationBinding("catalogue", "chat", authority.revision), authority=authority,
            current_input=passage("direct", "user", "Unpublished question?"),
            recent=tuple(passage(str(index), message["role"], message["content"])
                         for index, message in enumerate(recent)),
            model="fixture-model", max_items=32, max_bytes=10_000, max_request_bytes=20_000,
        )
        with pytest.raises(TurnError) as failure:
            TurnRunner(client, store=store).run("chat", "Unpublished question?", model="fixture-model",
                                               prepared_context=prepared, authority=authority)
        assert isinstance(failure.value.__cause__, sqlite3.IntegrityError)
        assert str(failure.value.__cause__) == "publication fault"
    with closing(sqlite3.connect(state)) as db, db:
        db.execute("DROP TRIGGER reject_publication")


def read_direct(state):
    with closing(sqlite3.connect(state)) as db:
        (turn_id, proposal, publication), = db.execute(
            "SELECT turn_id, request_json, response_json FROM turns "
            "WHERE json_extract(request_json, '$.schema') = 'plaino.session.proposal/1'"
        )
        assert publication is None
        assert not db.execute("SELECT 1 FROM events WHERE turn_id=? AND kind='published'", (turn_id,)).fetchall()
        (response,), = db.execute(
            "SELECT result_json FROM effects WHERE turn_id=? AND json_extract(tool_call_json, '$.type')='model_request'",
            (turn_id,),
        )
        assert json.loads(response) == {"type": "model_response", "response": completed(
            "Unpublished answer.", response_id="resp_direct",
        )}
        return turn_id, proposal, response


def test_installed_cli_after_direct_reconciliation(terminal, provider, tmp_path):
    state, rules = tmp_path / "handoff.sqlite", tmp_path / "rules.sqlite"
    base, posts, replies = provider
    replies.extend([sse_reply(sse_wire(stream_events("Published answer."))),
                    completed("Unpublished answer.", response_id="resp_direct"),
                    sse_reply(sse_wire(stream_events("Current rule: 3.14")))])
    adopt_cli_rule(rules, "Use Python 3.13")
    first = terminal(state, prompt="First question?", rules=rules)
    assert (first.returncode, first.stdout, first.stderr) == (0, "Published answer.\n", "")
    assert posts[0]["body"]["instructions"] == "Use Python 3.13"
    adopt_cli_rule(rules, "Use Python 3.13", source_key="confirmed-version")
    client = ResponsesClient(base.removesuffix("/v1") + "/handoff/v1", api_key=KEY, timeout=5)
    failed_publication(state, rules, client)
    assert [turn["status"] for turn in assert_fenced(terminal, state, rules)] == ["published", "proposed"]
    original = read_direct(state)
    turn_id, proposal, response = original
    assert {**json.loads(proposal)["request"], "stream": False} == posts[1]["body"]
    assert posts[1]["body"]["input"][-1]["content"][0]["text"] == "Unpublished question?"
    observed = json.loads(response)["response"]
    evidence = {"provider": {key: observed[key] for key in ("id", "status")}, "publication": "not_published"}
    with TurnStore(state) as store:
        TurnRunner(client, store=store).reconcile("chat", turn_id, evidence)
        assert store.recover("chat")[-1]["status"] == "proposed"
    assert inspect_status(terminal, state, durable=False)[-1]["status"] == "proposed"
    turns = inspect_status(terminal, state)
    assert [turn["status"] for turn in turns] == ["published", "reconciled"]
    assert turns[1]["turn_id"] == turn_id
    assert [effect["status"] for effect in turns[1]["effects"]] == ["observed", "observed"]
    assert len(posts) == 2

    replacement = tmp_path / "replacement.sqlite"
    adopt_cli_rule(replacement, "Use Python 3.13")
    adopt_cli_rule(replacement, "Use Python 3.12", source_key="confirmed-version")
    original_rules = rules.read_bytes()
    rules.write_bytes(replacement.read_bytes())
    before = saved_state_snapshot(state)
    rejected = terminal(state, prompt="Changed history?", rules=rules)
    assert (rejected.returncode, rejected.stdout) == (1, "")
    assert "governing history mismatch" in rejected.stderr
    assert saved_state_snapshot(state) == before and len(posts) == 2
    rules.write_bytes(original_rules)
    adopt_cli_rule(rules, "Use Python 3.14")
    resumed = terminal(state, prompt="Which version now?", rules=rules)
    assert (resumed.returncode, resumed.stdout, resumed.stderr) == (0, "Current rule: 3.14\n", "")
    assert [post["path"] for post in posts] == ["/handoff/v1/responses"] * 3
    assert posts[-1]["body"] == {
        "model": "fixture-model", "stream": True, "instructions": "Use Python 3.14",
        "input": [{"role": role, "content": [{"type": "input_text", "text": text}]} for role, text in (
            ("user", "First question?"), ("assistant", "Published answer."), ("user", "Which version now?"),
        )],
    }
    assert read_direct(state) == original
    with closing(sqlite3.connect(state)) as db:
        assert db.execute("SELECT count(*) FROM events WHERE kind='published'").fetchone() == (2,)
        assert db.execute("SELECT count(*) FROM messages").fetchone() == (2,)
        (marker, call_id, call, result), = db.execute(
            "SELECT effect_id, call_id, tool_call_json, result_json FROM effects "
            "WHERE turn_id=? AND json_extract(tool_call_json, '$.type')='context_reconciliation'", (turn_id,),
        )
        assert call_id == f"{turn_id}:reconcile:{marker}"
        assert json.loads(call) == {"type": "context_reconciliation", "name": "session.reconcile",
                                    "call_id": call_id, "arguments": {}}
        assert json.loads(result) == {"schema": "plaino.session.reconciliation/1", "complete": True,
                                      "evidence": evidence}
        assert json.loads(result)["complete"] is True
        assert db.execute("SELECT kind, payload_json FROM events WHERE turn_id=? AND effect_id=? ORDER BY event_id",
                          (turn_id, marker)).fetchall() == [("attempt", call), ("observation", result)]


def test_incomplete_direct_marker_keeps_cli_fenced(terminal, provider, tmp_path):
    class LocalModel:
        def create(self, payload):
            return completed("Unpublished answer.", response_id="resp_direct")

    state, rules = tmp_path / "blocked.sqlite", tmp_path / "rules.sqlite"
    adopt_cli_rule(rules, "Use Python 3.13")
    with TurnStore(state) as store:
        store.create_session("chat")
    failed_publication(state, rules, LocalModel())
    original = read_direct(state)
    turn_id = original[0]
    evidence = {"provider": "resp_direct completed", "publication": "not_published"}
    with TurnStore(state) as store:
        store.record_attempt(turn_id, "other", {"call_id": "other", "name": "quote", "arguments": {}})
        store.record_observation(turn_id, "other", {
            "schema": "plaino.session.reconciliation/1", "complete": True, "evidence": evidence,
        })
    assert assert_fenced(terminal, state)[0]["status"] == "proposed"
    with closing(sqlite3.connect(state)) as db, db:
        db.execute("""CREATE TRIGGER interrupt_marker BEFORE INSERT ON events
            WHEN NEW.kind='observation' AND json_extract(NEW.payload_json, '$.complete')=1
            BEGIN SELECT RAISE(ABORT, 'marker fault'); END""")
    with TurnStore(state) as store:
        with pytest.raises(sqlite3.IntegrityError, match="marker fault"):
            TurnRunner(LocalModel(), store=store).reconcile("chat", turn_id, evidence)
    with closing(sqlite3.connect(state)) as db, db:
        db.execute("DROP TRIGGER interrupt_marker")
        (marker,), = db.execute("SELECT effect_id FROM effects WHERE result_json IS NULL "
                                "AND json_extract(tool_call_json, '$.type')='context_reconciliation'")
    turn, = assert_fenced(terminal, state)
    assert turn["status"] == "needs_reconciliation"
    assert turn["effects"][-1] == {"effect_id": marker, "status": "unknown",
                                  "call_id": f"{turn_id}:reconcile:{marker}"}
    assert read_direct(state) == original and provider[1] == []


def test_durable_inspection_requires_the_marker_on_its_own_turn(terminal, provider, tmp_path):
    state = tmp_path / "mismatched.sqlite"
    direct = {"schema": "plaino.session.proposal/1"}
    receipt = {"schema": "plaino.session.reconciliation/1", "complete": True,
               "evidence": {"readback": "confirmed"}}
    with TurnStore(state) as store:
        store.create_session("chat")
        store.begin_turn("chat", "empty", direct)
        for turn_id in ("unprepared", "numeric", "no-evidence", "wrong-call", "wrong-name", "detached"):
            store.begin_turn("chat", turn_id, {"input": "ordinary"} if turn_id == "unprepared" else direct)
            marker = f"marker-{turn_id}"
            call_id = f"{turn_id}:reconcile:{marker}"
            store.record_attempt(turn_id, marker, {
                "type": "context_reconciliation", "arguments": {},
                "name": "other" if turn_id == "wrong-name" else "session.reconcile",
                "call_id": "empty:reconcile:marker-wrong-call" if turn_id == "wrong-call" else call_id,
            })
            result = dict(receipt)
            if turn_id == "numeric":
                result["complete"] = 1
            if turn_id == "no-evidence":
                result["evidence"] = {}
            store.record_observation(turn_id, marker, result)
    with closing(sqlite3.connect(state)) as db, db:
        db.execute("UPDATE events SET turn_id='empty' WHERE turn_id='detached' AND kind='observation'")
    turns = assert_fenced(terminal, state)
    assert [turn["status"] for turn in turns] == ["proposed"] * 7
    with closing(sqlite3.connect(state)) as db, db:
        db.execute("UPDATE events SET payload_json='broken-private-data' WHERE effect_id='marker-detached'")
    before = saved_state_snapshot(state)
    failed = terminal(state, "--state-status", "--durable-stream")
    assert (failed.returncode, failed.stdout) == (1, "")
    assert "could not inspect saved state" in failed.stderr and "broken-private-data" not in failed.stderr
    assert saved_state_snapshot(state) == before and provider[1] == []


def test_cli_cannot_reconcile_unknown_direct_request(terminal, provider, tmp_path):
    state = tmp_path / "unknown.sqlite"
    with TurnStore(state) as store:
        store.create_session("chat")
        store.begin_turn("chat", "direct", {"schema": "plaino.session.proposal/1"})
        store.record_attempt("direct", "model", {
            "type": "model_request", "name": "responses.create", "call_id": "direct:model:0", "arguments": {},
        })
    evidence = tmp_path / "readback.json"
    evidence.write_text(json.dumps({
        "session_id": "chat", "turn_id": "direct", "effect_ids": ["model"],
        "provider": {"status": "completed", "response_id": "resp_direct", "readback_id": "check"},
        "publication": {"status": "not_published"},
        "authority": {"actor": "operator", "decision": "allow_new_turn"},
    }), encoding="utf-8")
    before = saved_state_snapshot(state)
    rejected = terminal(state, "--reconcile-turn", "direct", "--reconciliation", evidence)
    assert (rejected.returncode, rejected.stdout) == (1, "")
    assert "reconciliation rejected" in rejected.stderr
    assert assert_fenced(terminal, state)[0]["status"] == "needs_reconciliation"
    assert saved_state_snapshot(state) == before and provider[1] == []


def test_installed_cli_reconciles_exact_retained_incomplete_reply(terminal, provider, tmp_path):
    state = tmp_path / "incomplete.sqlite"
    provider[2].append(sse_reply(sse_wire(stream_events("Preview", status="incomplete"))))

    stopped = terminal(state, prompt="State my cost?")
    assert (stopped.returncode, stopped.stdout) == (1, "Preview")
    assert "displayed text is partial" in stopped.stderr and "No automatic retry" in stopped.stderr
    assert len(provider[1]) == 1

    before = saved_state_snapshot(state)
    with closing(sqlite3.connect(state)) as db:
        turn_id, request_json = db.execute(
            "SELECT turn_id, request_json FROM turns WHERE json_extract(request_json, '$.schema')"
            "='plaino.streaming.proposal/1'"
        ).fetchone()
        effects = db.execute("SELECT effect_id, tool_call_json, result_json FROM effects ORDER BY rowid").fetchall()
        published = db.execute("SELECT payload_json FROM events WHERE kind='published'").fetchall()
    assert len(effects) == 3 and published == []
    model, publication, diagnostic = effects
    proposal = json.loads(request_json)
    assert proposal["request"]["model"] == "fixture-model" and proposal["request"]["stream"] is True
    assert proposal["request"]["input"] == [{"role": "user", "content": "State my cost?"}]
    assert model[2] is None and publication[2] is None and diagnostic[2] is not None
    arguments = json.loads(diagnostic[1])["arguments"]
    observation = arguments["observation"]
    response_id = "resp_fixture"
    assert observation["schema"] == "plaino.streaming.observation/1"
    assert observation["status"] == observation["terminal_status"] == "incomplete"
    assert observation["response_id"] == response_id
    raw = observation["raw_evidence"]
    assert isinstance(raw, list) and raw[-1]["type"] == "response.incomplete"
    assert isinstance(raw[-1].get("response"), dict)
    assert raw[-1]["response"]["status"] == "incomplete"
    assert raw[-1]["response"]["id"] == observation["response_id"]
    assert arguments["model_effect_id"] == model[0]

    turns = inspect_status(terminal, state)
    turn, = turns
    assert turn["turn_id"] == turn_id
    assert [e["effect_id"] for e in turn["effects"]] == [model[0], publication[0], diagnostic[0]]
    assert [e["status"] for e in turn["effects"]] == ["unknown", "unknown", "observed"]
    assert turn["status"] == "needs_reconciliation"
    assert saved_state_snapshot(state) == before and len(provider[1]) == 1

    transcript = tmp_path / "incomplete.jsonl"
    exported = terminal(state, "--export-transcript", transcript)
    assert (exported.returncode, exported.stderr) == (0, "")
    assert transcript.read_text(encoding="utf-8").count("response.incomplete") >= 1
    assert saved_state_snapshot(state) == before and len(provider[1]) == 1

    evidence = {
        "session_id": "chat", "turn_id": turn_id,
        "effect_ids": [model[0], publication[0]],
        "provider": {"status": "incomplete", "response_id": response_id, "readback_id": "retained-terminal"},
        "publication": {"status": "not_published"},
        "authority": {"actor": "local-operator", "decision": "allow_new_turn"},
    }
    receipt = tmp_path / "readback.json"
    receipt.write_text(json.dumps(evidence), encoding="utf-8")

    blocked = terminal(state, prompt="Do not send")
    assert (blocked.returncode, blocked.stdout) == (1, "")
    assert "retained outcomes require inspection" in blocked.stderr
    assert saved_state_snapshot(state) == before and len(provider[1]) == 1

    for change in (
        {"effect_ids": [model[0]]},
        {"effect_ids": [publication[0], model[0]]},
        {"provider": {"status": "incomplete", "response_id": "other", "readback_id": "r"}},
        {"provider": {"status": "cancelled", "response_id": response_id, "readback_id": "r"}},
        {"publication": {"status": "published"}},
        {"authority": {"actor": "local-operator", "decision": "ignore"}},
    ):
        receipt.write_text(json.dumps({**evidence, **change}), encoding="utf-8")
        rejected = terminal(state, "--reconcile-turn", turn_id, "--reconciliation", receipt)
        assert rejected.returncode == 1 and rejected.stdout == ""
        assert "reconciliation rejected" in rejected.stderr
        assert saved_state_snapshot(state) == before and len(provider[1]) == 1

    receipt.write_text(json.dumps(evidence), encoding="utf-8")
    reconciled = terminal(state, "--reconcile-turn", turn_id, "--reconciliation", receipt)
    assert (reconciled.returncode, reconciled.stderr) == (0, "")
    report = json.loads(reconciled.stdout)
    assert report["turns"][0]["status"] == "reconciled"
    assert all(effect["status"] == "observed" for effect in report["turns"][0]["effects"])
    assert '\"status\": \"reconciled\"' in reconciled.stdout
    assert len(provider[1]) == 1

    with closing(sqlite3.connect(state)) as db, db:
        assert db.execute("SELECT count(*) FROM messages").fetchone() == (0,)
        assert db.execute("SELECT count(*) FROM events WHERE kind='published'").fetchone() == (0,)
        assert db.execute(
            "SELECT count(*) FROM effects WHERE json_extract(tool_call_json, '$.type')"
            "='stream_reconciliation' AND result_json IS NOT NULL"
        ).fetchone() == (1,)
        assert db.execute("SELECT count(*) FROM effects WHERE result_json IS NULL").fetchone() == (0,)
        assert db.execute("SELECT json_extract(tool_call_json, '$.arguments.observation.terminal_status') "
                          "FROM effects WHERE json_extract(tool_call_json, '$.type')='stream_evidence'"
                          ).fetchone() == ("incomplete",)
        marker_row = db.execute("SELECT result_json FROM effects WHERE "
                                "json_extract(tool_call_json, '$.type')='stream_reconciliation'").fetchone()
        marker = json.loads(marker_row[0])
        assert marker["schema"] == "plaino.streaming.reconciliation/1"
        assert marker["evidence"] == evidence

    provider[2].append(sse_reply(sse_wire(stream_events("New answer."))))
    corrected = terminal(state, prompt="Re-send under the corrected rule")
    assert (corrected.returncode, corrected.stdout, corrected.stderr) == (0, "New answer.\n", "")
    assert [post["path"] for post in provider[1]] == ["/" + state.stem + "/v1/responses"] * 2
    assert provider[1][1]["body"] == {
        "model": "fixture-model", "stream": True,
        "input": [{"role": "user", "content": "Re-send under the corrected rule"}],
    }
    with closing(sqlite3.connect(state)) as db, db:
        assert db.execute("SELECT count(*) FROM messages").fetchone() == (1,)
        assert db.execute("SELECT count(*) FROM events WHERE kind='published'").fetchone() == (1,)
