"""Real SQLite and loopback HTTP evidence, with explicit local fault injection."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from enum import StrEnum
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import hashlib
import os
from pathlib import Path
import socket
import sqlite3
import subprocess
import sys
import threading
import traceback

import pytest

from test_cli import installed_cli, provider as incomplete_provider, sse_reply, sse_wire
from test_session import (
    exercise_installed_incomplete_archive, incomplete_archive_program, incomplete_database_rows,
    installed_incomplete_process,
)

from plaino.cancellation import CancellationToken
from plaino.responses import ResponsesClient
from plaino.session import ToolObservations, TurnError, TurnRunner
from plaino.tools import ToolRegistry
from plaino.store import TurnStore
from plaino.streaming_store import DurableStreamingTurnError, DurableStreamingTurnRunner, _snapshot
from plaino.streaming_turn import StreamingTurnLimits
from test_session import expected_drafts, expected_drafts_basis, prepared_drafts


class InstructionRule(StrEnum):
    EMPTY = ""
    CURRENT = " \tRule A: e\u0301 \U0001f680\x00\nLiteral \\ud800\r "
    INVALID = "private-pair-\ud83d\ude80"


class InstructionText(str):
    def __str__(self):
        return "Display label, not instruction contents"

    def __iter__(self):
        return iter(())


def events(identity="resp-1", text="Compare café labels."):
    response = {
        "id": identity, "status": "completed", "model": "observed-model",
        "output": [{"id": "msg-1", "type": "message", "role": "assistant",
                    "status": "completed", "content": [{"type": "output_text", "text": text}]}],
        "usage": {"input_tokens": 21, "output_tokens": 4,
                  "input_tokens_details": {"cached_tokens": 2}},
    }
    return [
        {"type": "response.created", "response": {"id": identity, "status": "in_progress"}},
        {"type": "response.output_text.delta", "item_id": "msg-1", "output_index": 0,
         "content_index": 0, "delta": "Preview is not the answer"},
        {"type": "future.provider.metric", "value": {"preserve": [1, None, True]}},
        {"type": "response.completed", "response": response},
    ]


def wire(values):
    return b"".join(b"data: " + json.dumps(event, ensure_ascii=False).encode("utf-8") + b"\n\n"
                    for event in values)


@contextmanager
def provider(body=None, *, respond=None):
    requests, errors = [], []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(request)
            try:
                if respond is not None:
                    respond(self, request)
                else:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            except BaseException as error:
                errors.append(error)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        assert not thread.is_alive()
        assert not errors, errors


def create_database(path, *sessions):
    with TurnStore(path) as store:
        for session in sessions or ("chat",):
            store.create_session(session)


def fail_write(path, condition):
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute(f"""CREATE TRIGGER reject_write BEFORE INSERT ON events
            WHEN {condition} BEGIN SELECT RAISE(ABORT, 'injected disk write failure'); END""")


def remove_write_failure(path):
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("DROP TRIGGER reject_write")


def runner(store, base, **kwargs):
    return DurableStreamingTurnRunner(ResponsesClient(base, timeout=3), store, **kwargs)


def test_complete_prepared_stream_pins_full_wire_and_reopened_submission_basis(tmp_path):
    path = tmp_path / "prepared-stream.sqlite"
    create_database(path, "support")
    prepared, authority = prepared_drafts()

    with provider(wire(events(text="Private."))) as (base, requests):
        class MutatingClient:
            def stream(self, payload):
                prepared.request.payload["instructions"] = "Changed after admission"
                prepared.request.payload["input"].clear()
                return ResponsesClient(base, timeout=3).stream(payload)

        with TurnStore(path) as store:
            store.append_user_message("support", "Unselected history")
            result = DurableStreamingTurnRunner(MutatingClient(), store).run(
                "support", "Where do drafts go?", model="example-model",
                prepared_context=prepared, authority=authority)
            assert result.publication["messages"] == [{"role": "user", "content": "Where do drafts go?"},
                                                      {"role": "assistant", "content": "Private."}]
        assert requests == [{**expected_drafts(), "stream": True}]
    with TurnStore(path) as store:
        turn = store.recover("support")[0]
        assert turn["status"] == "published"
        assert turn["request"] == {
            "schema": "plaino.streaming.proposal/1", "request": {**expected_drafts(), "stream": True},
            "limits": {"max_events": 1000, "max_raw_evidence_chars": 1000000,
                       "max_output_events": 1000, "max_output_chars": 100000,
                       "max_event_chars": 100000, "max_depth": 32, "max_nodes": 10000},
            "context": expected_drafts_basis(),
        }
        assert turn["effects"][0]["tool_call"]["arguments"] == {**expected_drafts(), "stream": True}
        assert turn["effects"][0]["result"]["raw_evidence"] == events(text="Private.")
        assert len(turn["effects"]) == 2  # Model and local publication, no dispatch/continuation.
        turn["request"]["context"]["provenance"].clear()
    with TurnStore(path) as store:
        assert store.recover("support")[0]["request"]["context"] == expected_drafts_basis()
        from test_session import Client, message, response
        client = Client(response("later", message("Later.")))
        TurnRunner(client, store=store).run("support", "Continue")
        assert client.requests == [{"model": "gpt-4.1", "input": [
            {"role": "user", "content": "Unselected history"},
            {"role": "user", "content": "Where do drafts go?"},
            {"role": "assistant", "content": "Private."},
            {"role": "user", "content": "Continue"}]}]


def test_prepared_stream_rejects_stale_binding_and_edited_payload_before_store_io(tmp_path):
    prepared, authority = prepared_drafts()
    path = tmp_path / "invalid-prepared-stream.sqlite"
    create_database(path, "support")
    from plaino.authority import Authority

    class NoStream:
        def stream(self, payload):
            pytest.fail("invalid context reached provider")

    with TurnStore(path) as store:
        durable = DurableStreamingTurnRunner(NoStream(), store)
        store.recover = lambda *args: pytest.fail("invalid context reached store")
        for options in ({"authority": Authority("project")}, {"session_id": "other"},
                        {"user_input": "Changed"}, {"model": "different"},
                        {"instructions": "Override"}, {"authority": None}):
            args = {"session_id": "support", "user_input": "Where do drafts go?",
                    "model": "example-model", "prepared_context": prepared, "authority": authority}
            args.update(options)
            with pytest.raises((TypeError, ValueError)):
                durable.run(**args)
        prepared.request.payload["input"].append({"role": "user", "content": "Injected"})
        with pytest.raises(ValueError):
            durable.run("support", "Where do drafts go?", model="example-model",
                        prepared_context=prepared, authority=authority)
    with TurnStore(path) as store:
        assert store.events("support") == []


@pytest.mark.parametrize("failure", ["interrupt", "publication"])
def test_prepared_stream_unknown_basis_survives_and_reconciliation_never_publishes_partial(tmp_path, failure):
    path = tmp_path / "prepared-unknown.sqlite"
    create_database(path, "support")
    prepared, authority = prepared_drafts()
    if failure == "publication":
        fail_write(path, "NEW.kind = 'published'")

    class Interrupted:
        def stream(self, payload):
            assert payload == {**expected_drafts(), "stream": True}
            yield from events()[:2]
            raise KeyboardInterrupt()

    with provider(wire(events())) as (base, requests):
        with TurnStore(path) as store:
            durable = (DurableStreamingTurnRunner(Interrupted(), store) if failure == "interrupt"
                       else runner(store, base))
            with pytest.raises(KeyboardInterrupt if failure == "interrupt" else DurableStreamingTurnError):
                durable.run("support", "Where do drafts go?", model="example-model",
                            prepared_context=prepared, authority=authority)
        if failure == "publication":
            remove_write_failure(path)
        with TurnStore(path) as store:
            durable = runner(store, base)
            turn = durable.recover("support")[0]
            assert turn["status"] == "needs_reconciliation"
            assert turn["request"]["context"] == expected_drafts_basis()
            assert turn["effects"][0]["tool_call"]["arguments"] == {**expected_drafts(), "stream": True}
            assert turn["response"] is None and store.messages("support") == []
            if failure == "interrupt":
                assert turn["effects"][0]["status"] == "unknown"
                assert stream_diagnostics(turn)["raw_evidence"] == events()[:2]
            else:
                assert turn["unknown"] == "publication"
                assert turn["effects"][0]["result"]["raw_evidence"] == events()
            with pytest.raises(DurableStreamingTurnError, match="needs_reconciliation"):
                durable.run("support", "Blocked", instructions="New rule")
            with pytest.raises(TurnError, match="reconciliation"):
                TurnRunner(ResponsesClient(base, timeout=3), store=store).run("support", "Blocked")
            durable.reconcile("support", turn["turn_id"], {
                "provider_lookup": "original request stopped or completed; no outstanding work",
                "local_readback": "no published assistant", "decision": "Allow deliberate later work",
            })
            assert store.messages("support") == []
            assert len(requests) == (0 if failure == "interrupt" else 1)
        with TurnStore(path) as store:
            # A deliberate new preparation owns its current instructions.
            from plaino.authority import adopt, propose
            from plaino.context import Passage, Record, Source
            rule = Record(Source("project", "storage", "r2", "user"), "Keep only accepted drafts.")
            selected = Passage(rule.source, 0, len(rule.text), rule.text)
            new_authority = adopt(authority, propose(authority, "storage", selected),
                                  decision=Passage(Source("project", "decision", "r2", "user"), 0, 6, "Adopt."),
                                  current_record=rule)
            later, _ = prepared_drafts(authority=new_authority)
            runner(store, base).run("support", "Where do drafts go?", model="example-model",
                                    prepared_context=later, authority=new_authority)
            assert len(store.messages("support")) == 1
            assert len(store.recover("support")) == 2
            assert store.recover("support")[0]["request"]["context"] == expected_drafts_basis()
            assert store.recover("support")[1]["request"]["context"]["binding"]["authority_revision"] == 2
        assert requests == ([{**expected_drafts(), "stream": True}] if failure == "publication" else []) + [
            {**expected_drafts(), "instructions": "Keep only accepted drafts.", "stream": True}]


@pytest.mark.parametrize("streamed", [False, True])
def test_prepared_attempt_process_exit_retains_exact_basis_and_fences_successors(tmp_path, streamed):
    path = tmp_path / "prepared-crash.sqlite"
    create_database(path, "support")
    script = r'''
import os, sys
from plaino.session import TurnRunner
from plaino.store import TurnStore
from plaino.streaming_store import DurableStreamingTurnRunner
from test_session import prepared_drafts
class CrashStore(TurnStore):
    def record_attempt(self, turn_id, effect_id, call):
        super().record_attempt(turn_id, effect_id, call)
        os._exit(37)
class NoProvider:
    def create(self, payload):
        os._exit(99)
    def stream(self, payload):
        os._exit(99)
prepared, authority = prepared_drafts()
with CrashStore(sys.argv[1]) as store:
    runner = (DurableStreamingTurnRunner(NoProvider(), store) if sys.argv[2] == 'stream'
              else TurnRunner(NoProvider(), store=store))
    runner.run('support', 'Where do drafts go?', model='example-model',
               prepared_context=prepared, authority=authority)
'''
    root = Path(__file__).resolve().parents[1]
    child = subprocess.run([sys.executable, "-B", "-c", script, str(path), "stream" if streamed else "direct"],
                           env={**os.environ, "PYTHONPATH": os.pathsep.join([str(root / "src"), str(root / "tests")])},
                           capture_output=True, timeout=15)
    assert child.returncode == 37, child.stderr.decode("utf-8", "replace")
    from test_session import Client, message, response
    client = Client(response("new", message("Later.")))
    class NoStream:
        def stream(self, payload):
            pytest.fail("recovery opened a provider stream")
    with TurnStore(path) as store:
        turn = store.recover("support")[0]
        expected = {**expected_drafts(), **({"stream": True} if streamed else {})}
        assert turn["status"] == "needs_reconciliation"
        assert turn["request"]["context"] == expected_drafts_basis()
        assert turn["request"]["request"] == expected
        assert turn["effects"][0]["status"] == "unknown"
        assert turn["effects"][0]["tool_call"]["arguments"] == expected
        direct = TurnRunner(client, store=store)
        durable = DurableStreamingTurnRunner(NoStream(), store)
        with pytest.raises(TurnError, match="reconciliation"):
            direct.run("support", "Blocked")
        with pytest.raises(DurableStreamingTurnError, match="needs_reconciliation"):
            durable.run("support", "Blocked")
        assert client.requests == [] and store.messages("support") == []
        (durable if streamed else direct).reconcile("support", turn["turn_id"], {
            "provider_check": "No dispatch occurred; process exited after attempt commit"})
        direct.run("support", "Deliberate new work")
        assert client.requests == [{"model": "gpt-4.1", "input": [
            {"role": "user", "content": "Deliberate new work"}]}]
        assert len(store.messages("support")) == 1
        assert len(store.recover("support")) == 2


@pytest.mark.parametrize("instruction_type", [str, InstructionRule, InstructionText])
def test_explicit_instruction_replacement_omission_and_isolation_survive_streamed_reopen(tmp_path, instruction_type):
    path = tmp_path / "instruction-history.sqlite"
    create_database(path, "chat", "other", "default")
    rule_a = " \tRule A: e\u0301 \U0001f680\x00\nLiteral \\ud800\r "
    answer = 'Answer quotes "Rule A" as ordinary content.'
    history = [
        {"role": "user", "content": 'Document quotes "Rule A".'},
        {"role": "assistant", "content": answer},
        {"role": "user", "content": "Correct it."},
        {"role": "assistant", "content": answer},
        {"role": "user", "content": "Continue."},
        {"role": "assistant", "content": answer},
        {"role": "user", "content": "Empty rule."},
        {"role": "assistant", "content": answer},
    ]
    expected = [
        {"model": "gpt-4.1", "stream": True, "instructions": rule_a, "input": history[:1]},
        {"model": "gpt-4.1", "stream": True, "instructions": "Rule B", "input": history[:3]},
        {"model": "gpt-4.1", "stream": True, "input": history[:5]},
        {"model": "gpt-4.1", "stream": True, "instructions": "", "input": history[:7]},
        {"model": "gpt-4.1", "stream": True, "input": [{"role": "user", "content": "Separate."}]},
        {"model": "gpt-4.1", "stream": True, "input": [{"role": "user", "content": "Default."}]},
    ]
    with provider(wire(events(text=answer))) as (base, requests):
        for session, text, kwargs in [
            ("chat", history[0]["content"], {"instructions": instruction_type(rule_a)}),
            ("chat", "Correct it.", {"instructions": "Rule B"}),
            ("chat", "Continue.", {"instructions": None}),
            ("chat", "Empty rule.", {"instructions": instruction_type("")}),
            ("other", "Separate.", {"instructions": None}),
            ("default", "Default.", {}),
        ]:
            with TurnStore(path) as store:
                result = runner(store, base).run(session, text, **kwargs)
                assert result.publication["messages"] == [{"role": "user", "content": text},
                                                           {"role": "assistant", "content": answer}]
        assert requests == expected
    # Independent JSON readback after closing all runner-owned connections.
    with closing(sqlite3.connect(path)) as connection, connection:
        proposals = [json.loads(row[0]) for row in connection.execute("SELECT request_json FROM turns ORDER BY rowid")]
        assert [proposal["request"] for proposal in proposals] == expected
        calls = [json.loads(row[0]) for row in connection.execute("SELECT tool_call_json FROM effects ORDER BY rowid")]
        assert [call["arguments"] for call in calls if call["type"] == "model_request"] == expected
        publications = [json.loads(row[0]) for row in connection.execute(
            "SELECT content FROM messages WHERE session_id = 'chat' ORDER BY message_id")]
        assert [message for receipt in publications for message in receipt["messages"]] == history
        other = json.loads(connection.execute("SELECT content FROM messages WHERE session_id = 'other'").fetchone()[0])
        assert other["messages"] == [{"role": "user", "content": "Separate."}, {"role": "assistant", "content": answer}]


@pytest.mark.parametrize("invalid", [False, 7, b"private-input", ["private-input"], {"private-input": 1},
                                     "private-high-\ud800", "private-low-\udfff", "private-pair-\ud83d\ude80",
                                     InstructionRule.INVALID, InstructionText("private-pair-\ud83d\ude80")])
def test_invalid_instructions_precede_every_stream_boundary(tmp_path, invalid, caplog, capsys):
    path = tmp_path / "invalid-instructions.sqlite"
    create_database(path)
    with TurnStore(path) as store:
        store.append_user_message("chat", "Existing history quotes a rule.")
    before = durable_rows(path)
    touched = []
    with provider(wire(events())) as (base, requests):
        with TurnStore(path) as store:
            durable = runner(store, base, clock=lambda: touched.append("clock") or 0)
            statements, results = [], []
            store._connection.set_trace_callback(statements.append)
            category = ValueError if isinstance(invalid, str) else TypeError
            with pytest.raises(category) as caught:
                results.append(durable.run("chat", "Compare", instructions=invalid))
            assert type(caught.value) is category
            assert str(caught.value) == ("strings must contain only Unicode scalar values" if category is ValueError
                                         else "instructions must be a string or None")
            captured = capsys.readouterr()
            assert "private-" not in ("".join(traceback.format_exception(caught.value))
                                      + caplog.text + captured.out + captured.err)
            assert results == statements == touched == requests == []
        assert durable_rows(path) == before
    with TurnStore(path) as store:
        assert store.recover("chat") == []
        assert store.messages("chat")[0]["content"] == "Existing history quotes a rule."


@pytest.mark.parametrize("failure", ["partial-stream", "publication"])
def test_instruction_evidence_and_recovery_fences_survive_stream_failure(tmp_path, failure):
    path = tmp_path / "instruction-recovery.sqlite"
    create_database(path)
    if failure == "publication":
        fail_write(path, "NEW.kind = 'published'")
    first_events = events("earlier", "Earlier answer must remain unpublished.")
    body = wire(first_events[:2] if failure == "partial-stream" else first_events)
    original = {"model": "gpt-4.1", "stream": True, "instructions": "Rule A",
                "input": [{"role": "user", "content": "Earlier request"}]}
    with provider(body) as (base, requests):
        with TurnStore(path) as store:
            with pytest.raises(DurableStreamingTurnError) as caught:
                runner(store, base).run("chat", "Earlier request", instructions="Rule A")
            assert caught.value.code == ("stream_unknown" if failure == "partial-stream" else "publication_write_failed")
        if failure == "publication":
            remove_write_failure(path)
        before = durable_rows(path)
        with TurnStore(path) as store:
            durable = runner(store, base)
            original_turn, = durable.recover("chat")
            assert original_turn["request"]["request"] == original
            model_effect = original_turn["effects"][0]
            assert model_effect["tool_call"]["arguments"] == original
            assert model_effect["status"] == ("unknown" if failure == "partial-stream" else "observed")
            if failure == "partial-stream":
                assert stream_diagnostics(original_turn)["raw_evidence"] == first_events[:2]
            else:
                assert model_effect["result"]["raw_evidence"] == first_events
            assert original_turn["status"] == "needs_reconciliation"
            with pytest.raises(DurableStreamingTurnError, match="needs_reconciliation"):
                durable.run("chat", "Blocked", instructions="Rule B")
            with pytest.raises(TurnError) as blocked:
                TurnRunner(ResponsesClient(base, timeout=3), store=store).run("chat", "Blocked", instructions="Rule B")
            assert blocked.value.code == "needs_reconciliation"
            assert durable_rows(path) == before
            assert requests == [original]
            durable.reconcile("chat", original_turn["turn_id"], {
                "caller_lookup": "Earlier provider outcome established; no local publication",
                "decision": "Abandon earlier answer; permit a deliberate new invocation",
            })
            assert durable.recover("chat")[0]["status"] == "reconciled"
            assert store.messages("chat") == []
            assert requests == [original]
    later = {"model": "gpt-4.1", "stream": True, "instructions": "Rule B",
             "input": [{"role": "user", "content": "Deliberate new request"}]}
    with provider(wire(events("new", "Fresh answer"))) as (base, requests):
        with TurnStore(path) as store:
            result = runner(store, base).run("chat", "Deliberate new request", instructions="Rule B")
            assert result.publication["messages"] == [{"role": "user", "content": "Deliberate new request"},
                                                       {"role": "assistant", "content": "Fresh answer"}]
            assert store.recover("chat")[0]["response"] is None
        assert requests == [later]
    with closing(sqlite3.connect(path)) as connection, connection:
        proposals = [json.loads(row[0]) for row in connection.execute("SELECT request_json FROM turns ORDER BY rowid")]
        assert [proposal["request"] for proposal in proposals] == [original, later]
        calls = [json.loads(row[0]) for row in connection.execute("SELECT tool_call_json FROM effects ORDER BY rowid")]
        assert [call["arguments"] for call in calls if call["type"] == "model_request"] == [original, later]
        publications = [json.loads(row[0]) for row in connection.execute("SELECT content FROM messages")]
        assert len(publications) == 1
        assert publications[0]["messages"] == [{"role": "user", "content": "Deliberate new request"},
                                               {"role": "assistant", "content": "Fresh answer"}]


def stream_diagnostics(turn):
    return next(effect["tool_call"]["arguments"]["observation"] for effect in turn["effects"]
                if effect["tool_call"].get("type") == "stream_evidence")


def durable_rows(path):
    """Read canonical rows independently of TurnStore's recovery projections."""
    with closing(sqlite3.connect(path)) as connection, connection:
        return {table: connection.execute(f"SELECT * FROM {table} ORDER BY rowid").fetchall()
                for table in ("turns", "effects", "messages", "events")}


def test_sqlite_fixture_helpers_close_connections_after_success_and_sql_error(tmp_path, monkeypatch):
    path = tmp_path / "fixture-connections.sqlite"
    create_database(path)
    real_connect = sqlite3.connect
    connections = []

    def observe_connect(*args, **kwargs):
        connection = real_connect(*args, **kwargs)
        connections.append(connection)
        return connection

    monkeypatch.setattr(sqlite3, "connect", observe_connect)
    try:
        assert durable_rows(path) == {"turns": [], "effects": [], "messages": [], "events": []}
        fail_write(path, "1")
        statement = "INSERT INTO events(session_id, kind, payload_json) VALUES ('chat', 'proposal', '{}')"
        # A separate real connection observes committed trigger setup/removal.
        with closing(real_connect(path)) as verification:
            with pytest.raises(sqlite3.IntegrityError, match="injected disk write failure"), verification:
                verification.execute(statement)
            remove_write_failure(path)
            with verification:
                verification.execute(statement)
        assert durable_rows(path)["events"] == [(1, "chat", None, None, "proposal", "{}")]
        with pytest.raises(sqlite3.OperationalError, match="no such trigger"):
            remove_write_failure(path)
        # Retain real connections so GC cannot hide a missing deterministic close.
        for connection in connections:
            with pytest.raises(sqlite3.ProgrammingError, match="closed database"):
                connection.execute("SELECT 1")
    finally:
        for connection in connections:
            connection.close()


INVALID_TEXT = ["private-high-\ud800", "private-low-\udfff", "private-pair-\ud83d\ude80"]
SCALAR_ERROR = "stored evidence must contain only valid Unicode scalar values"


def assert_scalar_error(error):
    assert type(error) is ValueError
    assert str(error) == SCALAR_ERROR
    assert error.__cause__ is None
    rendered = "".join(traceback.format_exception(error))
    assert "private-" not in rendered
    assert "UnicodeEncodeError" not in rendered


@pytest.mark.parametrize("invalid", INVALID_TEXT, ids=["high", "low", "surrogate-pair"])
@pytest.mark.parametrize("location", ["root-value", "array", "object", "key", "nested-key"])
def test_invalid_unicode_reconciliation_never_admits_marker(tmp_path, invalid, location):
    evidence = {
        "root-value": {"receipt": invalid},
        "array": {"receipt": ["checked", [invalid]]},
        "object": {"receipt": {"lookup": {"status": invalid}}},
        "key": {invalid: "checked"},
        "nested-key": {"receipt": [{invalid: "checked"}]},
    }[location]
    path = tmp_path / "scalar-reconciliation.sqlite"
    create_database(path)
    with provider(wire(events()[:2])) as (base, requests):
        with TurnStore(path) as store:
            with pytest.raises(DurableStreamingTurnError):
                runner(store, base).run("chat", "Compare")
        before = durable_rows(path)
        with TurnStore(path) as store:
            durable = runner(store, base)
            original = durable.recover("chat")[0]
            statements = []
            store._connection.set_trace_callback(statements.append)
            with pytest.raises(ValueError) as caught:
                durable.reconcile("chat", original["turn_id"], evidence)
            assert_scalar_error(caught.value)
            assert not any(s.lstrip().upper().startswith("BEGIN") for s in statements)
            assert durable_rows(path) == before
        with TurnStore(path) as store:
            durable = runner(store, base)
            assert durable_rows(path) == before
            assert durable.recover("chat")[0] == original
            assert original["status"] == "needs_reconciliation"
            assert not any(e["tool_call"]["type"] == "stream_reconciliation"
                           for e in original["effects"])
            with pytest.raises(DurableStreamingTurnError, match="needs_reconciliation"):
                durable.run("chat", "Blocked")
            with pytest.raises(TurnError) as blocked:
                TurnRunner(ResponsesClient(base, timeout=3), store=store).run("chat", "Blocked")
            assert blocked.value.code == "needs_reconciliation"
            assert durable_rows(path) == before
            assert len(requests) == 1
            durable.reconcile("chat", original["turn_id"], {"receipt": "checked"})
            assert durable.recover("chat")[0]["status"] == "reconciled"
            assert store.messages("chat") == []
            assert len(requests) == 1
    with provider(wire(events("resp-later"))) as (base, requests):
        with TurnStore(path) as store:
            runner(store, base).run("chat", "Deliberate later run")
            assert len(requests) == 1
            assert requests[0]["input"] == [{"role": "user", "content": "Deliberate later run"}]


@pytest.mark.parametrize("invalid", INVALID_TEXT, ids=["high", "low", "surrogate-pair"])
@pytest.mark.parametrize("boundary", ["root", "request", "proposal", "observation", "publication"])
def test_snapshot_rejects_invalid_scalar_text_without_echoing_payload(invalid, boundary):
    values = {
        "root": invalid,
        "request": {"input": [{"role": "user", "content": invalid}]},
        "proposal": {"schema": "plaino.streaming.proposal/1", "request": {"model": invalid}},
        "observation": {"raw_evidence": [{"nested": {invalid: "value"}}]},
        "publication": {"schema": "plaino.session.turn/1", "messages": [{"content": invalid}]},
    }
    with pytest.raises(ValueError) as caught:
        _snapshot(values[boundary], 10_000)
    assert_scalar_error(caught.value)


@pytest.mark.parametrize("invalid", INVALID_TEXT, ids=["high", "low", "surrogate-pair"])
@pytest.mark.parametrize("field", ["user_input", "model"])
def test_invalid_request_text_fails_before_any_proposal(tmp_path, invalid, field):
    path = tmp_path / "invalid-request.sqlite"
    create_database(path)
    before = durable_rows(path)
    with provider(wire(events())) as (base, requests):
        with TurnStore(path) as store:
            statements = []
            store._connection.set_trace_callback(statements.append)
            with pytest.raises(ValueError) as caught:
                runner(store, base).run("chat", invalid if field == "user_input" else "Compare",
                                        model=invalid if field == "model" else "requested-model")
            assert_scalar_error(caught.value)
            assert not any(s.lstrip().upper().startswith("BEGIN") for s in statements)
        assert requests == []
    assert durable_rows(path) == before


@pytest.mark.parametrize("invalid", INVALID_TEXT, ids=["high", "low", "surrogate-pair"])
@pytest.mark.parametrize("location", ["value", "key", "assistant-text"])
def test_invalid_custom_client_evidence_cannot_settle_or_publish(tmp_path, invalid, location):
    path = tmp_path / "invalid-returned-evidence.sqlite"
    create_database(path)
    values = events(text="Answer")
    if location == "value":
        values[2]["value"] = {"nested": [invalid]}
    elif location == "key":
        values[2]["value"] = {"nested": [{invalid: "value"}]}
    else:
        # Reject the whole terminal, including its valid first output item.
        values[-1]["response"]["output"].append({
            "id": "bad-last-item", "type": "message", "role": "assistant",
            "status": "completed", "content": [{"type": "output_text", "text": invalid}],
        })
    expected_raw = events()[:3 if location == "assistant-text" else 2]
    requests = []

    class DictionaryStream:
        def __init__(self):
            self.events = iter(values)
            self.reads = self.closes = 0

        def __iter__(self):
            return self

        def __next__(self):
            self.reads += 1
            return next(self.events)

        def close(self):
            self.closes += 1

    stream = DictionaryStream()

    class Client:
        def stream(self, payload):
            requests.append(payload)
            return stream

        def create(self, payload):
            pytest.fail("recovery must fence ordinary model requests")

    with TurnStore(path) as store:
        with pytest.raises(DurableStreamingTurnError) as caught:
            DurableStreamingTurnRunner(Client(), store).run("chat", "Compare")
        error = caught.value
        assert error.code == "stream_unknown"
        assert not error.evidence_write_failed
        result = error.stream_result
        assert result.status == result.telemetry["status"] == "failed"
        assert result.error == "malformed_event"
        assert result.terminal_status is result.cleanup_error is None
        assert result.raw_evidence == tuple(expected_raw)
        assert result.telemetry["event_count"] == len(expected_raw)
        assert not any(o.event.complete for o in result.output_events)
        assert [o.event.text for o in result.output_events] == (
            [None, "Preview is not the answer", None]
            if location == "assistant-text" else [None, "Preview is not the answer"]
        )
    # Independent readback crosses a real SQLite connection boundary. Close it
    # explicitly: the sqlite connection context manager only ends transactions.
    connection = sqlite3.connect(path)
    try:
        assert connection.execute("SELECT response_json FROM turns").fetchall() == [(None,)]
        assert connection.execute("SELECT * FROM messages").fetchall() == []
        effects = connection.execute(
            "SELECT tool_call_json, result_json FROM effects ORDER BY rowid"
        ).fetchall()
        assert len(effects) == 3
        assert [(json.loads(call)["type"], json.loads(receipt) if receipt else None)
                for call, receipt in effects] == [
            ("model_request", None), ("stream_publication", None),
            ("stream_evidence", {"type": "stream_evidence_recorded"}),
        ]
        observation = json.loads(effects[2][0])["arguments"]["observation"]
        assert observation["raw_evidence"] == expected_raw
        assert observation["status"] == "failed"
        assert observation["error"] == "malformed_event"
        assert observation["terminal_status"] is observation["cleanup_error"] is None
        assert observation["telemetry"]["status"] == "failed"
        assert observation["telemetry"]["event_count"] == len(expected_raw)
        assert observation == error.pending_observation
        outputs = observation["output_events"]
        assert len(outputs) == len(expected_raw)
        assert [json.loads(o["event"]["raw"]) for o in outputs] == expected_raw
        assert [o["event"]["reference"] for o in outputs] == [
            {"origin": error.effect_id, "turn": error.turn_id,
             "source": source, "sequence": None}
            for source in (["events/0", "events/1", "events/2"]
                           if location == "assistant-text" else ["events/0", "events/1"])
        ]
        assert all(not o["event"]["complete"] and o["response_status"] == "in_progress"
                   for o in outputs)
        ledger = connection.execute("SELECT kind, payload_json FROM events ORDER BY event_id").fetchall()
        assert [kind for kind, _ in ledger] == ["proposal", "attempt", "attempt", "attempt", "observation"]
        assert all("private-" not in payload for _, payload in ledger)
    finally:
        connection.close()
    with TurnStore(path, read_only=True) as store:
        turn = DurableStreamingTurnRunner(Client(), store).recover("chat")[0]
        assert turn["status"] == "needs_reconciliation"
        assert turn["response"] is None
        assert [e["status"] for e in turn["effects"]] == ["unknown", "unknown", "observed"]
        assert stream_diagnostics(turn) == observation
        assert store.messages("chat") == []
        before = store.events("chat")
        with pytest.raises(DurableStreamingTurnError, match="needs_reconciliation"):
            DurableStreamingTurnRunner(Client(), store).run("chat", "Blocked")
        with pytest.raises(TurnError) as blocked:
            TurnRunner(Client(), store=store).run("chat", "Blocked")
        assert blocked.value.code == "needs_reconciliation"
        assert store.events("chat") == before
    assert requests == [{"model": "gpt-4.1", "stream": True,
                         "input": [{"role": "user", "content": "Compare"}]}]
    assert stream.reads == len(expected_raw) + 1
    assert stream.closes == 1


@pytest.mark.parametrize("text", ["\U0001f680", "e\u0301", "", r"\ud800"])
def test_scalar_text_round_trips_in_stream_and_reconciliation(tmp_path, text):
    path = tmp_path / "valid-scalars.sqlite"
    create_database(path)
    original = events(text=text)
    original[2]["value"] = {text: [text]}
    with provider(wire(original)) as (base, requests):
        with TurnStore(path) as store:
            runner(store, base).run("chat", text)
        with TurnStore(path) as store:
            turn = runner(store, base).recover("chat")[0]
            assert turn["request"]["request"]["input"] == [{"role": "user", "content": text}]
            assert turn["effects"][0]["result"]["raw_evidence"] == original
            assert turn["response"]["responses"] == [original[-1]["response"]]
            assert turn["response"]["messages"][0]["content"] == text
            assert turn["response"]["messages"][-1]["content"] == text
        assert len(requests) == 1
    with provider(wire(events()[:2])) as (base, requests):
        with TurnStore(path) as store:
            durable = runner(store, base)
            with pytest.raises(DurableStreamingTurnError):
                durable.run("chat", "Interrupted")
            turn_id = durable.recover("chat")[-1]["turn_id"]
            evidence = {text: {"nested": [text]}}
            durable.reconcile("chat", turn_id, evidence)
            evidence.clear()
        with TurnStore(path) as store:
            turn = runner(store, base).recover("chat")[-1]
            assert turn["status"] == "reconciled"
            assert turn["effects"][-1]["result"]["evidence"] == {text: {"nested": [text]}}
        assert len(requests) == 1


def test_completed_loopback_turn_reopens_with_original_and_source_linked_evidence(tmp_path):
    path = tmp_path / "turn.sqlite"
    create_database(path)
    original = events()
    with provider(wire(original)) as (base, requests):
        with TurnStore(path) as store:
            result = runner(store, base).run("chat", "Compare labels", model="requested-model")
            assert len(requests) == 1
            assert requests[0] == {"model": "requested-model", "stream": True,
                                   "input": [{"role": "user", "content": "Compare labels"}]}
            result.stream_result.raw_evidence[0]["response"]["id"] = "mutated"
            result.publication["messages"].clear()
    with TurnStore(path) as store:
        recovered = runner(store, base).recover("chat")
        assert len(recovered) == 1
        turn = recovered[0]
        assert turn["status"] == "published"
        assert turn["request"]["request"] == requests[0]
        assert [event["type"] for event in store.events("chat")] == [
            "proposal", "attempt", "attempt", "observation", "observation", "published",
        ]
        effect = turn["effects"][0]
        assert effect["effect_id"] == result.effect_id
        assert effect["call_id"] == f"{result.turn_id}:model:0"
        publication = turn["effects"][1]
        assert publication["tool_call"] == {
            "type": "stream_publication", "name": "stream.publish",
            "call_id": f"{result.turn_id}:publication",
            "arguments": {"model_effect_id": result.effect_id},
        }
        assert publication["result"] == {"type": "stream_publication_recorded"}
        observation = effect["result"]
        assert observation["raw_evidence"] == original
        assert observation["telemetry"]["usage"] == {
            "input_tokens": 21, "output_tokens": 4, "cached_tokens": 2,
        }
        source = observation["output_events"][-1]["event"]["reference"]
        assert source == {"origin": result.effect_id, "turn": result.turn_id,
                          "sequence": None, "source": "events/3/response/output/0/content/0"}
        assert turn["response"]["responses"] == [original[-1]["response"]]
        assert turn["response"]["requested_model"] == "requested-model"
        records = store.messages("chat")
        assert len(records) == 1 and records[0]["role"] == "assistant"
        assert json.loads(records[0]["content"])["messages"] == [
            {"role": "user", "content": "Compare labels"},
            {"role": "assistant", "content": "Compare café labels."},
        ]
        observation["raw_evidence"].clear()
        assert store.recover("chat")[0]["effects"][0]["result"]["raw_evidence"] == original


def mixed_message_events(field, value):
    original = events("private-response-id", "private-before-text")
    middle = {
        "id": "private-middle-id", "type": "message", "role": "assistant",
        "status": "completed", "content": [{"type": "output_text", "text": "private-middle-text"}],
    }
    if value == "missing":
        del middle[field]
    else:
        middle[field] = value
    original[-1]["response"]["output"].extend([
        middle,
        {"id": "private-after-id", "type": "message", "role": "assistant",
         "status": "completed", "content": [{"type": "output_text", "text": "private-after-text"}]},
    ])
    return original


@pytest.mark.parametrize("field,value", [
    ("status", "in_progress"), ("status", "missing"), ("status", None),
    ("status", "unknown"), ("status", "incomplete"), ("status", "failed"),
    ("status", "cancelled"), ("status", "private-status"),
    ("role", "user"), ("role", "system"), ("role", "developer"),
    ("role", "missing"), ("role", None), ("role", "private-role"),
])
def test_completed_stream_rejects_entire_publication_and_fences_recovery(
    tmp_path, capsys, field, value,
):
    path = tmp_path / "rejected-publication.sqlite"
    create_database(path)
    with provider(wire(events("prior-response", "Earlier published answer"))) as (base, requests):
        with TurnStore(path) as store:
            runner(store, base).run("chat", "Earlier prompt")
        assert len(requests) == 1
    before = durable_rows(path)
    original = mixed_message_events(field, value)
    body = wire(original)
    prompt = "private-rejected-prompt"
    closed = threading.Event()

    def respond(handler, request):
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)
        handler.wfile.flush()
        handler.connection.settimeout(3)
        assert handler.connection.recv(1) == b""
        closed.set()

    with provider(respond=respond) as (base, requests):
        with TurnStore(path) as store:
            with pytest.raises(DurableStreamingTurnError) as caught:
                runner(store, base).run("chat", prompt)
            error = caught.value
            assert error.code == "invalid_response"
            assert str(error) == "invalid_response; inspect durable recovery before submitting another turn"
            assert str(error.__cause__) == "stream publication requires completed assistant messages"
            assert not error.evidence_write_failed
            assert error.stream_result.status == error.stream_result.terminal_status == "completed"
            assert error.stream_result.cleanup_error is None
            assert error.stream_result.raw_evidence == tuple(original)
            assert error.pending_observation["raw_evidence"] == original
            assert "messages" not in error.pending_observation
            assert not hasattr(error, "publication")
            completed_text = [o.event.text for o in error.stream_result.output_events
                              if o.event.kind == "assistant" and o.event.complete]
            assert "private-before-text" in completed_text
            assert "private-after-text" in completed_text
            assert any(o.event.text == "Preview is not the answer"
                       for o in error.stream_result.output_events)
            assert closed.wait(3), "client did not close the completed stream transport"
            assert len(requests) == 1

        # Inspect canonical rows on a fresh SQLite connection, independently of
        # the recovery projection and the returned, caller-mutable evidence.
        rows = durable_rows(path)
        assert rows["turns"][:-1] == before["turns"]
        assert rows["turns"][-1][0] == error.turn_id
        assert rows["turns"][-1][3] is None
        assert rows["messages"] == before["messages"]
        effects = rows["effects"][len(before["effects"]):]
        assert [(json.loads(e[3])["type"], e[4] is None) for e in effects] == [
            ("model_request", False), ("stream_publication", True),
        ]
        observed = json.loads(effects[0][4])
        assert observed["status"] == observed["terminal_status"] == "completed"
        assert observed["raw_evidence"] == original
        assert wire(observed["raw_evidence"]) == body
        assert observed["raw_evidence"][-1]["response"] == original[-1]["response"]
        new_events = rows["events"][len(before["events"]):]
        assert [row[4] for row in new_events] == ["proposal", "attempt", "attempt", "observation"]
        assert json.loads(new_events[-1][5]) == observed
        error.stream_result.raw_evidence[-1]["response"]["output"].clear()
        error.pending_observation["raw_evidence"].clear()

        with TurnStore(path) as store:
            durable = runner(store, base)
            rejected = durable.recover("chat")[-1]
            assert rejected["status"] == "needs_reconciliation"
            assert rejected["unknown"] == "publication"
            assert rejected["response"] is None
            assert [e["status"] for e in rejected["effects"]] == ["observed", "unknown"]
            assert rejected["effects"][0]["result"] == observed
            with pytest.raises(DurableStreamingTurnError, match="needs_reconciliation"):
                durable.run("chat", "Blocked stream")
            with pytest.raises(TurnError) as blocked:
                TurnRunner(ResponsesClient(base, timeout=3), store=store).run("chat", "Blocked ordinary turn")
            assert blocked.value.code == "needs_reconciliation"
            assert durable_rows(path) == rows
            assert len(requests) == 1
            durable.reconcile("chat", error.turn_id, {
                "local_readback": "unpublished", "decision": "abandon rejected answer",
            })
            assert durable.recover("chat")[-1]["status"] == "reconciled"
            assert durable_rows(path)["messages"] == before["messages"]
            assert len([e for e in store.events("chat") if e["type"] == "published"]) == 1
            assert len(requests) == 1

    def later_response(handler, request):
        answer = json.dumps(events("later-response", "Later answer")[-1]["response"]).encode()
        handler.send_response(200)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(answer)))
        handler.end_headers()
        handler.wfile.write(answer)

    with provider(respond=later_response) as (base, requests):
        with TurnStore(path) as store:
            result = TurnRunner(ResponsesClient(base, timeout=3), store=store).run("chat", "Deliberate later prompt")
            assert result.messages[-1] == {"role": "assistant", "content": "Later answer"}
            assert len(store.messages("chat")) == 2
        assert len(requests) == 1
        assert requests[0]["input"] == [
            {"role": "user", "content": "Earlier prompt"},
            {"role": "assistant", "content": "Earlier published answer"},
            {"role": "user", "content": "Deliberate later prompt"},
        ]
    captured = capsys.readouterr()
    rendered = "".join(traceback.format_exception(error))
    assert "private-" not in rendered + captured.out + captured.err


def test_rejected_message_cannot_replace_an_observation_write_failure(tmp_path, capsys):
    path = tmp_path / "rejected-observation.sqlite"
    create_database(path)
    fail_write(path, "NEW.kind = 'observation'")
    original = mixed_message_events("status", "in_progress")
    prompt = "private-rejected-prompt"
    with provider(wire(original)) as (base, requests):
        with TurnStore(path) as store:
            with pytest.raises(DurableStreamingTurnError) as caught:
                runner(store, base).run("chat", prompt)
            error = caught.value
            assert error.code == "observation_write_failed"
            assert error.evidence_write_failed
            assert error.stream_result.raw_evidence == tuple(original)
            assert error.pending_observation["raw_evidence"] == original
        with TurnStore(path) as store:
            turn = runner(store, base).recover("chat")[0]
            assert turn["status"] == "needs_reconciliation"
            assert turn["unknown"] == "model_or_evidence"
            assert all(e["status"] == "unknown" for e in turn["effects"])
            assert turn["response"] is None
            assert store.messages("chat") == []
            assert not any(e["type"] in ("observation", "published") for e in store.events("chat"))
        assert len(requests) == 1
    captured = capsys.readouterr()
    assert "private-" not in "".join(traceback.format_exception(error)) + captured.out + captured.err


@pytest.mark.parametrize("variant", ["multiple-messages", "empty-output", "tool-only"])
def test_admitted_completed_stream_preserves_original_and_exact_history(tmp_path, variant):
    path = tmp_path / "admitted.sqlite"
    create_database(path)
    original = events("accepted-response")
    if variant == "multiple-messages":
        original[-1]["response"]["output"] = [
            {"id": "msg-1", "type": "message", "role": "assistant", "status": "completed",
             "content": [{"type": "output_text", "text": "Ol\u00e1 \U0001f680"},
                         {"type": "refusal", "refusal": " / refusal / "},
                         {"type": "output_text", "text": "e\u0301"},
                         {"type": "output_text", "text": ""},
                         {"type": "future_part", "original": [None, True]}]},
            {"id": "reasoning-1", "type": "reasoning", "status": "in_progress",
             "summary": [{"type": "summary_text", "text": "Original evidence only"}]},
            {"id": "empty-1", "type": "message", "role": "assistant", "status": "completed",
             "content": [{"type": "refusal", "refusal": ""}, {"type": "output_text", "text": ""}]},
            {"id": "last-1", "type": "message", "role": "assistant", "status": "completed",
             "content": [{"type": "refusal", "refusal": "Refusal first"},
                         {"type": "output_text", "text": " then text"}]},
        ]
        expected = [
            {"role": "user", "content": "First prompt"},
            {"role": "assistant", "content": "Ol\u00e1 \U0001f680 / refusal / e\u0301"},
            {"role": "assistant", "content": ""},
            {"role": "assistant", "content": "Refusal first then text"},
        ]
    else:
        # No delta refers to a message that is absent from this terminal.
        del original[1]
        original[-1]["response"]["output"] = [] if variant == "empty-output" else [
            {"id": "tool-1", "type": "function_call", "call_id": "call-1",
             "name": "write_file", "arguments": '{"path":"unrequested.txt"}'},
        ]
        expected = [{"role": "user", "content": "First prompt"}]
    body = wire(original)
    with provider(body) as (base, requests):
        with TurnStore(path) as store:
            result = runner(store, base).run("chat", "First prompt")
            assert result.publication["messages"] == expected
            assert result.publication["responses"] == [original[-1]["response"]]
            assert result.publication["output"] == original[-1]["response"]["output"]
        with TurnStore(path) as store:
            durable = runner(store, base)
            turn = durable.recover("chat")[0]
            assert turn["status"] == "published"
            assert turn["response"]["messages"] == expected
            assert turn["effects"][0]["result"]["raw_evidence"] == original
            assert wire(turn["effects"][0]["result"]["raw_evidence"]) == body
            assert [e["tool_call"]["type"] for e in turn["effects"]] == [
                "model_request", "stream_publication",
            ]
            assert len(requests) == 1
            durable.run("chat", "Next prompt")
            assert len(requests) == 2
            assert requests[1]["input"] == [*expected, {"role": "user", "content": "Next prompt"}]
            assert len(store.messages("chat")) == 2
        assert not (tmp_path / "unrequested.txt").exists()


def test_proposal_and_stable_attempt_are_durable_even_for_eager_client(tmp_path):
    path = tmp_path / "eager.sqlite"
    create_database(path)

    class EagerClient:
        def stream(self, payload):
            with TurnStore(path) as reopened:
                turn = reopened.recover("chat")[0]
                assert turn["status"] == "needs_reconciliation"
                assert turn["request"]["request"] == payload
                assert turn["effects"][0]["tool_call"]["arguments"] == payload
            return iter_stream(events())

    with TurnStore(path) as store:
        DurableStreamingTurnRunner(EagerClient(), store).run("chat", "Hi")


def iter_stream(values):
    yield from values


@pytest.mark.parametrize("tail", [
    b"", b"data: [DONE]\n\n", b"data: {", b"data: \xff\n\n",
    wire([{"type": "error", "code": "provider-fault", "message": "original diagnostic"}]),
    wire([{"type": "response.failed", "response": {"id": "resp-1", "status": "failed",
                                                  "output": []}}]),
    wire([{"type": "response.incomplete", "response": {"id": "resp-1", "status": "incomplete",
                                                      "output": []}}]),
])
def test_partial_malformed_and_provider_failures_stay_unknown_and_fence_reopen(tmp_path, tail):
    path = tmp_path / "unknown.sqlite"
    create_database(path)
    partial = events()[:3]
    with provider(wire(partial) + tail) as (base, requests):
        with TurnStore(path) as store:
            with pytest.raises(DurableStreamingTurnError) as caught:
                runner(store, base).run("chat", "Compare")
            assert caught.value.code == "stream_unknown"
            assert caught.value.stream_result.raw_evidence[:3] == tuple(partial)
            assert not caught.value.evidence_write_failed
        with TurnStore(path) as store:
            durable = runner(store, base)
            recovered = durable.recover("chat")[0]
            assert recovered["status"] == "needs_reconciliation"
            assert recovered["effects"][0]["status"] == "unknown"
            diagnostics = stream_diagnostics(recovered)
            assert diagnostics["raw_evidence"][:3] == partial
            assert diagnostics["status"] != "completed"
            if b"provider-fault" in tail:
                assert diagnostics["raw_evidence"][-1]["code"] == "provider-fault"
            assert store.messages("chat") == []
            before = store.events("chat")
            with pytest.raises(DurableStreamingTurnError, match="needs_reconciliation"):
                durable.run("chat", "Try with changed input", model="another-model")
            assert store.events("chat") == before
            assert len(requests) == 1


def test_socket_disconnect_after_acceptance_is_not_replayed(tmp_path):
    path = tmp_path / "disconnect.sqlite"
    create_database(path)

    def disconnect(handler, request):
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.end_headers()
        handler.wfile.write(wire(events()[:2]) + b"data: {")
        handler.wfile.flush()
        handler.connection.shutdown(socket.SHUT_RDWR)
        handler.close_connection = True

    with provider(respond=disconnect) as (base, requests):
        with TurnStore(path) as store:
            with pytest.raises(DurableStreamingTurnError):
                runner(store, base).run("chat", "Compare")
        with TurnStore(path) as store:
            assert runner(store, base).recover("chat")[0]["effects"][0]["status"] == "unknown"
            with pytest.raises(DurableStreamingTurnError, match="needs_reconciliation"):
                runner(store, base).run("chat", "Compare")
        assert len(requests) == 1


@pytest.mark.parametrize("stage", ["attempt", "observation", "published"])
def test_real_sqlite_write_failures_retain_recovery_fence(tmp_path, stage):
    path = tmp_path / "failed-write.sqlite"
    create_database(path)
    fail_write(path, f"NEW.kind = '{stage}'")
    with provider(wire(events())) as (base, requests):
        with TurnStore(path) as store:
            with pytest.raises(DurableStreamingTurnError) as caught:
                runner(store, base).run("chat", "Compare")
            expected = "publication_write_failed" if stage == "published" else f"{stage}_write_failed"
            assert caught.value.code == expected
            if stage == "observation":
                assert caught.value.evidence_write_failed
                assert caught.value.pending_observation["raw_evidence"] == events()
        remove_write_failure(path)
        with TurnStore(path) as store:
            durable = runner(store, base)
            turn = durable.recover("chat")[0]
            assert turn["status"] == "needs_reconciliation"
            assert store.messages("chat") == []
            if stage == "published":
                assert turn["unknown"] == "publication"
                assert turn["effects"][0]["result"]["raw_evidence"] == events()
            with pytest.raises(DurableStreamingTurnError, match="needs_reconciliation"):
                durable.run("chat", "Do not retry")
        assert len(requests) == (0 if stage == "attempt" else 1)


@pytest.mark.parametrize("boundary", ["observation", "publication"])
def test_lost_sqlite_acknowledgement_uses_durable_facts_without_republication(tmp_path, boundary):
    path = tmp_path / "ack.sqlite"
    create_database(path)

    class LostAck(TurnStore):
        def record_observation(self, turn_id, effect_id, result):
            super().record_observation(turn_id, effect_id, result)
            if boundary == "observation":
                raise OSError("lost local acknowledgement")

    class LostPublicationAck(DurableStreamingTurnRunner):
        def _publish(self, *args):
            super()._publish(*args)
            raise OSError("lost local acknowledgement")

    with provider(wire(events())) as (base, requests):
        with LostAck(path) as store:
            with pytest.raises(DurableStreamingTurnError):
                LostPublicationAck(ResponsesClient(base, timeout=3), store).run("chat", "Compare")
        with TurnStore(path) as store:
            durable = runner(store, base)
            recovered = durable.recover("chat")[0]
            if boundary == "observation":
                assert recovered["status"] == "needs_reconciliation"
                with pytest.raises(DurableStreamingTurnError, match="needs_reconciliation"):
                    durable.run("chat", "Blocked")
                assert store.messages("chat") == []
            else:
                # Publication itself is durable evidence despite lost local ack.
                assert recovered["status"] == "published"
                assert len(store.messages("chat")) == 1
                assert len([e for e in store.events("chat") if e["type"] == "published"]) == 1
            assert len(requests) == 1


def test_only_explicit_durable_reconciliation_allows_a_later_deliberate_turn(tmp_path):
    path = tmp_path / "reconcile.sqlite"
    create_database(path, "chat", "other")
    with provider(wire(events()[:2])) as (base, requests):
        with TurnStore(path) as store:
            durable = runner(store, base)
            with pytest.raises(DurableStreamingTurnError):
                durable.run("chat", "Compare old labels")
            turn_id = durable.recover("chat")[0]["turn_id"]
            with pytest.raises(ValueError, match="session"):
                durable.reconcile("other", turn_id, {"receipt": "checked"})
            with pytest.raises(ValueError, match="nonempty"):
                durable.reconcile("chat", turn_id, {})
            evidence = {"provider_lookup": {"status": "cancelled", "receipt": "manual-42"}}
            durable.reconcile("chat", turn_id, evidence)
            evidence.clear()
            assert store.messages("chat") == []
            assert len(requests) == 1
    with provider(wire(events("resp-new"))) as (base, requests):
        with TurnStore(path) as store:
            durable = runner(store, base)
            assert durable.recover("chat")[0]["status"] == "reconciled"
            marker = store.recover("chat")[0]["effects"][-1]
            assert marker["result"]["evidence"]["provider_lookup"]["receipt"] == "manual-42"
            durable.run("chat", "Compare new labels")
            assert requests[0]["input"] == [{"role": "user", "content": "Compare new labels"}]
            assert len(store.messages("chat")) == 1


def test_interrupted_reconciliation_cannot_discharge_unpublished_fence(tmp_path):
    path = tmp_path / "reconcile-failure.sqlite"
    create_database(path)
    with provider(wire(events()[:2])) as (base, requests):
        with TurnStore(path) as store:
            with pytest.raises(DurableStreamingTurnError):
                runner(store, base).run("chat", "Compare")
            turn_id = store.recover("chat")[0]["turn_id"]
        fail_write(path, "NEW.kind = 'observation' AND json_extract(NEW.payload_json, '$.schema') "
                   "= 'plaino.streaming.reconciliation/1' AND "
                   "EXISTS (SELECT 1 FROM effects WHERE effect_id = NEW.effect_id "
                   "AND json_extract(tool_call_json, '$.type') = 'stream_reconciliation')")
        with TurnStore(path) as store:
            with pytest.raises(sqlite3.IntegrityError):
                runner(store, base).reconcile("chat", turn_id, {"receipt": "checked"})
        with TurnStore(path) as store:
            assert runner(store, base).recover("chat")[0]["status"] == "needs_reconciliation"
            with pytest.raises(DurableStreamingTurnError):
                runner(store, base).run("chat", "Still blocked")
            with pytest.raises(TurnError) as blocked:
                TurnRunner(ResponsesClient(base, timeout=3), store=store).run("chat", "Still blocked")
            assert blocked.value.code == "needs_reconciliation"
        assert len(requests) == 1


@pytest.mark.parametrize("limit", [
    {"max_events": 2}, {"max_raw_evidence_chars": 180},
    {"max_output_events": 2}, {"max_output_chars": 5}, {"max_event_chars": 180},
])
def test_stream_bounds_reject_without_publishing_or_replaying(tmp_path, limit):
    path = tmp_path / "bounded.sqlite"
    create_database(path)
    limits = StreamingTurnLimits(**limit)
    with provider(wire(events())) as (base, requests):
        with TurnStore(path) as store:
            with pytest.raises(DurableStreamingTurnError) as caught:
                runner(store, base, limits=limits).run("chat", "Compare")
            partial = caught.value.stream_result
            assert partial.status != "completed"
            assert len(partial.raw_evidence) <= limits.max_events
            assert len(partial.output_events) <= limits.max_output_events
            stored = store.recover("chat")[0]
            assert stored["effects"][0]["status"] == "unknown"
            assert store.messages("chat") == []
            assert len(requests) == 1


def test_storage_budgets_fail_visibly_and_leave_model_unknown(tmp_path):
    path = tmp_path / "storage-budget.sqlite"
    create_database(path)
    with provider(wire(events())) as (base, requests):
        with TurnStore(path) as store:
            with pytest.raises(ValueError, match="budget"):
                runner(store, base, max_request_chars=20).run("chat", "Compare")
            assert store.events("chat") == []
            assert requests == []
            with pytest.raises(DurableStreamingTurnError) as caught:
                runner(store, base, max_stored_chars=1500).run("chat", "Compare")
            assert caught.value.evidence_write_failed
            assert store.recover("chat")[0]["effects"][0]["status"] == "unknown"
            assert len(requests) == 1


def test_tool_proposals_are_retained_without_dispatch_or_continuation(tmp_path):
    path = tmp_path / "tools.sqlite"
    create_database(path)
    values = events()
    values[-1]["response"]["output"].append({
        "id": "fc-1", "type": "function_call", "call_id": "call-1", "name": "write_file",
        "arguments": '{"path":"unrequested.txt"}', "status": "completed",
    })
    with provider(wire(values)) as (base, requests):
        with TurnStore(path) as store:
            result = runner(store, base).run("chat", "Propose changes")
            assert len(requests) == 1
            assert result.publication["output"][-1]["call_id"] == "call-1"
            assert result.publication["messages"][-1]["content"] == "Compare café labels."
            assert [effect["tool_call"]["type"] for effect in store.recover("chat")[0]["effects"]] == [
                "model_request", "stream_publication",
            ]
            assert not (tmp_path / "unrequested.txt").exists()


def test_published_history_expands_text_without_receipts_or_instruction_promotion(tmp_path):
    path = tmp_path / "history.sqlite"
    create_database(path)
    with provider(wire(events())) as (base, requests):
        with TurnStore(path) as store:
            store.append_user_message("chat", "Prior user context")
            runner(store, base).run("chat", "First request")
        with TurnStore(path) as store:
            runner(store, base).run("chat", "Next request")
        assert requests[1]["input"] == [
            {"role": "user", "content": "Prior user context"},
            {"role": "user", "content": "First request"},
            {"role": "assistant", "content": "Compare café labels."},
            {"role": "user", "content": "Next request"},
        ]


def test_concurrent_sessions_use_separate_connections_without_context_or_fence_leaks(tmp_path):
    path = tmp_path / "sessions.sqlite"
    create_database(path, "left", "right")
    barrier = threading.Barrier(2)

    def respond(handler, request):
        barrier.wait(timeout=5)
        label = request["input"][-1]["content"]
        body = wire(events("resp-" + label, "answer for " + label))
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)

    with provider(respond=respond) as (base, requests):
        def run(session):
            with TurnStore(path) as store:
                return runner(store, base).run(session, session)

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(run, ("left", "right")))
        assert len(requests) == 2
        assert {tuple(m["content"] for m in r["input"]) for r in requests} == {("left",), ("right",)}
    with TurnStore(path) as store:
        for session, result in zip(("left", "right"), results):
            assert store.recover(session)[0]["turn_id"] == result.turn_id
            receipt = json.loads(store.messages(session)[0]["content"])
            assert receipt["messages"][-1]["content"] == "answer for " + session


@pytest.mark.parametrize("point", [
    "before_network", "after_delivery", "after_observation", "during_publication",
])
def test_abrupt_process_exit_reopens_without_automatic_request_or_publication(tmp_path, point):
    path = tmp_path / "process.sqlite"
    create_database(path)
    script = r'''
import os, sys
from plaino.responses import ResponsesClient
from plaino.store import TurnStore
from plaino.streaming_store import DurableStreamingTurnRunner
point = sys.argv[3]
class CrashStore(TurnStore):
    def record_attempt(self, turn_id, effect_id, call):
        result = super().record_attempt(turn_id, effect_id, call)
        if point == 'before_network':
            os._exit(31)
        return result
    def record_observation(self, turn_id, effect_id, observation):
        result = super().record_observation(turn_id, effect_id, observation)
        if point == 'after_observation':
            os._exit(31)
        return result
class CrashClient:
    def stream(self, payload):
        source = ResponsesClient(sys.argv[2], timeout=3).stream(payload)
        try:
            for event in source:
                if point == 'after_delivery':
                    os._exit(31)
                yield event
        finally:
            source.close()
with CrashStore(sys.argv[1]) as store:
    if point == 'during_publication':
        store._connection.create_function('exit_process', 0, lambda: os._exit(31))
        store._connection.executescript("""
            CREATE TRIGGER interrupt_publication BEFORE INSERT ON events
            WHEN NEW.kind = 'published' BEGIN SELECT exit_process(); END;
        """)
    DurableStreamingTurnRunner(CrashClient(), store).run('chat', 'Compare')
'''
    with provider(wire(events())) as (base, requests):
        child = subprocess.run([sys.executable, "-c", script, str(path), base, point],
                               env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")},
                               capture_output=True, timeout=15)
        assert child.returncode == 31, child.stderr.decode("utf-8", "replace")
        with TurnStore(path) as store:
            durable = runner(store, base)
            turn = durable.recover("chat")[0]
            assert turn["status"] == "needs_reconciliation"
            assert turn["response"] is None
            if point in ("after_observation", "during_publication"):
                assert turn["effects"][0]["result"]["raw_evidence"] == events()
                assert turn["unknown"] == "publication"
            else:
                assert turn["effects"][0]["status"] == "unknown"
            assert store.messages("chat") == []
            with pytest.raises(DurableStreamingTurnError, match="needs_reconciliation"):
                durable.run("chat", "No replay")
            with pytest.raises(TurnError) as blocked:
                TurnRunner(ResponsesClient(base, timeout=3), store=store).run("chat", "No ordinary replay")
            assert blocked.value.code == "needs_reconciliation"
            assert len(requests) == (0 if point == "before_network" else 1)


def test_keyboard_interrupt_preserves_partial_diagnostics_and_propagates(tmp_path):
    path = tmp_path / "interrupt.sqlite"
    create_database(path)

    class InterruptClient:
        def stream(self, payload):
            yield from events()[:2]
            raise KeyboardInterrupt()

    with TurnStore(path) as store:
        with pytest.raises(KeyboardInterrupt):
            DurableStreamingTurnRunner(InterruptClient(), store).run("chat", "Compare")
    with TurnStore(path) as store:
        turn = store.recover("chat")[0]
        assert turn["status"] == "needs_reconciliation"
        assert turn["effects"][0]["status"] == "unknown"
        observation = stream_diagnostics(turn)
        assert observation["raw_evidence"] == events()[:2]
        assert observation["status"] == "cancelled"


def test_cancellation_before_iteration_sends_nothing_and_preserves_unknown_attempt(tmp_path):
    path = tmp_path / "cancel.sqlite"
    create_database(path)
    cancelled = threading.Event()
    cancelled.set()
    with provider(wire(events())) as (base, requests):
        with TurnStore(path) as store:
            with pytest.raises(DurableStreamingTurnError) as caught:
                runner(store, base).run("chat", "Compare", cancellation=cancelled)
            assert caught.value.stream_result.status == "cancelled"
        with TurnStore(path) as store:
            turn = runner(store, base).recover("chat")[0]
            assert turn["effects"][0]["status"] == "unknown"
            assert stream_diagnostics(turn)["raw_evidence"] == []
            assert store.messages("chat") == []
        assert requests == []


def test_publication_failure_requires_reconciliation_before_deliberate_new_turn(tmp_path):
    path = tmp_path / "publication-reconcile.sqlite"
    create_database(path)
    fail_write(path, "NEW.kind = 'published'")
    with provider(wire(events())) as (base, requests):
        with TurnStore(path) as store:
            with pytest.raises(DurableStreamingTurnError):
                runner(store, base).run("chat", "Earlier request")
            turn_id = store.recover("chat")[0]["turn_id"]
        remove_write_failure(path)
        with TurnStore(path) as store:
            durable = runner(store, base)
            durable.reconcile("chat", turn_id, {"local_readback": "no publication",
                                                 "decision": "abandon earlier answer"})
            assert durable.recover("chat")[0]["status"] == "reconciled"
            assert store.messages("chat") == []
            assert len(requests) == 1
        with TurnStore(path) as store:
            runner(store, base).run("chat", "Deliberate new request")
            assert len(requests) == 2
            assert requests[-1]["input"] == [{"role": "user", "content": "Deliberate new request"}]
            assert len(store.messages("chat")) == 1
            assert store.recover("chat")[0]["response"] is None


def test_failed_stream_publication_blocks_ordinary_runner_after_reopen(tmp_path):
    path = tmp_path / "switch-runner.sqlite"
    create_database(path)
    fail_write(path, "NEW.kind = 'published'")
    with provider(wire(events())) as (base, requests):
        with TurnStore(path) as store:
            with pytest.raises(DurableStreamingTurnError):
                runner(store, base).run("chat", "Compare labels")
        remove_write_failure(path)
        with TurnStore(path) as store:
            before = store.events("chat")
            with pytest.raises(TurnError) as caught:
                TurnRunner(ResponsesClient(base, timeout=3), store=store).run("chat", "Compare labels")
            assert caught.value.code == "needs_reconciliation"
            assert store.events("chat") == before
            assert store.messages("chat") == []
            assert len(requests) == 1


@pytest.mark.parametrize("statement", [
    "CREATE TRIGGER reject_write BEFORE UPDATE OF result_json ON effects "
    "WHEN json_extract(NEW.tool_call_json, '$.type') = 'stream_publication' "
    "BEGIN SELECT RAISE(ABORT, 'injected publication receipt failure'); END",
    "CREATE TRIGGER reject_write BEFORE UPDATE OF response_json ON turns "
    "BEGIN SELECT RAISE(ABORT, 'injected turn write failure'); END",
    "CREATE TRIGGER reject_write BEFORE INSERT ON messages "
    "BEGIN SELECT RAISE(ABORT, 'injected assistant write failure'); END",
    "CREATE TRIGGER reject_write BEFORE INSERT ON events WHEN NEW.kind = 'observation' "
    "AND json_extract(NEW.payload_json, '$.type') = 'stream_publication_recorded' "
    "BEGIN SELECT RAISE(ABORT, 'injected publication observation failure'); END",
])
def test_publication_transaction_rolls_back_every_record_and_keeps_generic_fence(tmp_path, statement):
    path = tmp_path / "atomic-publication.sqlite"
    create_database(path)
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute(statement)
    with provider(wire(events())) as (base, requests):
        with TurnStore(path) as store:
            with pytest.raises(DurableStreamingTurnError) as failed:
                runner(store, base).run("chat", "Compare")
            assert failed.value.code == "publication_write_failed"
        with TurnStore(path) as store:
            turn = store.recover("chat")[0]
            assert turn["status"] == "needs_reconciliation"
            assert turn["response"] is None
            assert turn["effects"][0]["result"]["raw_evidence"] == events()
            assert turn["effects"][1]["status"] == "unknown"
            assert store.messages("chat") == []
            assert [event["type"] for event in store.events("chat")] == [
                "proposal", "attempt", "attempt", "observation",
            ]
            with pytest.raises(TurnError) as blocked:
                TurnRunner(ResponsesClient(base, timeout=3), store=store).run("chat", "Compare")
            assert blocked.value.code == "needs_reconciliation"
        assert len(requests) == 1


def test_reconciliation_fences_ordinary_runner_until_final_marker_commits(tmp_path):
    path = tmp_path / "reconciliation-admission.sqlite"
    create_database(path)
    checked = []
    with provider(wire(events()[:2])) as (base, requests):
        with TurnStore(path) as store:
            with pytest.raises(DurableStreamingTurnError):
                runner(store, base).run("chat", "Compare")

        class ReconciliationProbe(TurnStore):
            def record_observation(self, turn_id, effect_id, observation):
                result = super().record_observation(turn_id, effect_id, observation)
                effect = next(e for e in self.recover("chat")[0]["effects"] if e["effect_id"] == effect_id)
                if effect["tool_call"].get("type") != "stream_reconciliation":
                    with TurnStore(path) as reopened:
                        before = reopened.events("chat")
                        with pytest.raises(TurnError) as blocked:
                            TurnRunner(ResponsesClient(base, timeout=3), store=reopened).run("chat", "Compare")
                        assert blocked.value.code == "needs_reconciliation"
                        assert reopened.events("chat") == before
                        checked.append(effect_id)
                return result

        with ReconciliationProbe(path) as store:
            turn_id = store.recover("chat")[0]["turn_id"]
            runner(store, base).reconcile("chat", turn_id, {"decision": "abandon interrupted turn"})
        with TurnStore(path) as store:
            assert runner(store, base).recover("chat")[0]["status"] == "reconciled"
            assert store.messages("chat") == []
        assert len(checked) == 2
        assert len(requests) == 1


@pytest.mark.parametrize("publication_failed", [False, True])
def test_ordinary_runner_can_continue_after_stream_publication_or_explicit_reconciliation(tmp_path, publication_failed):
    path = tmp_path / "ordinary-continuation.sqlite"
    create_database(path)
    if publication_failed:
        fail_write(path, "NEW.kind = 'published'")

    def respond(handler, request):
        streaming = request.get("stream")
        body = wire(events()) if streaming else json.dumps(events("resp-ordinary", "New answer")[-1]["response"]).encode()
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream" if streaming else "application/json")
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)

    with provider(respond=respond) as (base, requests):
        with TurnStore(path) as store:
            if publication_failed:
                with pytest.raises(DurableStreamingTurnError):
                    runner(store, base).run("chat", "Compare labels")
            else:
                runner(store, base).run("chat", "Compare labels")
        if publication_failed:
            remove_write_failure(path)
            with TurnStore(path) as store:
                turn_id = store.recover("chat")[0]["turn_id"]
                runner(store, base).reconcile("chat", turn_id, {"local_readback": "unpublished", "decision": "abandon"})
                assert store.messages("chat") == []
                assert len(requests) == 1
        with TurnStore(path) as store:
            result = TurnRunner(ResponsesClient(base, timeout=3), store=store).run("chat", "Deliberate next question")
            assert result.messages[-1]["content"] == "New answer"
            assert len(store.messages("chat")) == (1 if publication_failed else 2)
            expected = [] if publication_failed else [
                {"role": "user", "content": "Compare labels"},
                {"role": "assistant", "content": "Compare café labels."},
            ]
            assert requests[-1]["input"] == [*expected, {"role": "user", "content": "Deliberate next question"}]
        assert len(requests) == 2


@pytest.mark.parametrize("token_kind", ["event", "checkpoint", "predicate"])
def test_cancellation_after_terminal_observation_keeps_completed_evidence_unpublished(tmp_path, token_kind):
    path = tmp_path / "late-cancel.sqlite"
    create_database(path)
    flag = threading.Event()
    cancellation = CancellationToken() if token_kind == "checkpoint" else (
        flag.is_set if token_kind == "predicate" else flag)
    request_cancel = cancellation.request if token_kind == "checkpoint" else flag.set

    class CancelAfterObservation(TurnStore):
        def record_observation(self, turn_id, effect_id, result):
            recorded = super().record_observation(turn_id, effect_id, result)
            if result.get("schema") == "plaino.streaming.observation/1":
                request_cancel()
            return recorded

    with provider(wire(events())) as (base, requests):
        with CancelAfterObservation(path) as store:
            with pytest.raises(DurableStreamingTurnError) as caught:
                runner(store, base).run("chat", "Compare labels", cancellation=cancellation)
            assert caught.value.code == "cancelled"
            assert caught.value.stream_result.status == "completed"
        with TurnStore(path) as store:
            turn = runner(store, base).recover("chat")[0]
            assert turn["status"] == "needs_reconciliation"
            assert turn["effects"][0]["result"]["raw_evidence"] == events()
            assert store.messages("chat") == []
            assert not any(event["type"] == "published" for event in store.events("chat"))
            with pytest.raises(TurnError) as blocked:
                TurnRunner(ResponsesClient(base, timeout=3), store=store).run("chat", "Compare labels")
            assert blocked.value.code == "needs_reconciliation"
        assert len(requests) == 1


def test_unknown_session_does_not_fence_or_supply_context_to_another_session(tmp_path):
    path = tmp_path / "isolated-fence.sqlite"
    create_database(path, "blocked", "healthy")
    with provider(wire(events()[:2])) as (base, requests):
        with TurnStore(path) as store:
            with pytest.raises(DurableStreamingTurnError):
                runner(store, base).run("blocked", "Private failed request")
        assert len(requests) == 1
    with provider(wire(events())) as (base, requests):
        with TurnStore(path) as store:
            durable = runner(store, base)
            durable.run("healthy", "Independent request")
            assert requests[0]["input"] == [{"role": "user", "content": "Independent request"}]
            with pytest.raises(DurableStreamingTurnError, match="needs_reconciliation"):
                durable.run("blocked", "Still blocked")
            assert len(requests) == 1
            assert store.messages("blocked") == []


@pytest.mark.parametrize("evidence", [
    {1: "coerced key"}, {"receipt": float("nan")}, {"receipt": object()},
])
def test_invalid_reconciliation_evidence_cannot_change_durable_facts(tmp_path, evidence):
    path = tmp_path / "invalid-evidence.sqlite"
    create_database(path)
    with provider(wire(events()[:2])) as (base, requests):
        with TurnStore(path) as store:
            durable = runner(store, base)
            with pytest.raises(DurableStreamingTurnError):
                durable.run("chat", "Compare")
            before = store.events("chat")
            turn_id = store.recover("chat")[0]["turn_id"]
            with pytest.raises(ValueError):
                durable.reconcile("chat", turn_id, evidence)
            assert store.events("chat") == before
            assert durable.recover("chat")[0]["status"] == "needs_reconciliation"
            assert len(requests) == 1


def test_an_ordinary_durable_observation_does_not_replace_explicit_reconciliation(tmp_path):
    path = tmp_path / "observation-is-not-reconciliation.sqlite"
    create_database(path)
    with provider(wire(events()[:2])) as (base, requests):
        with TurnStore(path) as store:
            with pytest.raises(DurableStreamingTurnError):
                runner(store, base).run("chat", "Compare")
            turn = store.recover("chat")[0]
            store.record_observation(turn["turn_id"], turn["effects"][0]["effect_id"],
                                     {"type": "local_error", "status": "disconnected"})
        with TurnStore(path) as store:
            assert store.recover("chat")[0]["status"] == "needs_reconciliation"
            durable = runner(store, base)
            assert durable.recover("chat")[0]["status"] == "needs_reconciliation"
            with pytest.raises(DurableStreamingTurnError, match="needs_reconciliation"):
                durable.run("chat", "Not a deliberate reconciled turn")
            assert store.messages("chat") == []
            assert len(requests) == 1


# Raw member fragments deliberately bypass all JSON encoders.
INVALID_RECEIPT_MEMBERS = [
    pytest.param('"messages":[],"messages":[{"role":"assistant","content":"private-body-marker"}]', id="messages-first-empty"),
    pytest.param('"messages":[{"role":"assistant","content":"private-body-marker"}],"messages":[]', id="messages-last-empty"),
    pytest.param('"messages":[],"messages":[]', id="messages-equal"),
    pytest.param('"messages":[{"role":"user","role":"assistant","content":"private-body-marker"}]', id="role-user-assistant"),
    pytest.param('"messages":[{"role":"assistant","role":"user","content":"private-body-marker"}]', id="role-assistant-user"),
    pytest.param('"messages":[{"role":"assistant","role":"assistant","content":"private-body-marker"}]', id="role-equal"),
    pytest.param(r'"messages":[{"role":"user","ro\u006ce":"assistant","content":"private-body-marker"}]', id="role-escaped"),
    pytest.param('"messages":[{"role":"assistant","content":"","content":"private-body-marker"}]', id="content-first-empty"),
    pytest.param('"messages":[{"role":"assistant","content":"private-body-marker","content":""}]', id="content-last-empty"),
    pytest.param('"messages":[{"role":"assistant","content":"","content":""}]', id="content-equal"),
    pytest.param(r'"messages":[{"role":"assistant","content":"","con\u0074ent":"private-body-marker"}]', id="content-escaped"),
    pytest.param(r'"messages":[],"messa\u0067es":[]', id="messages-escaped"),
    pytest.param('"messages":[],"schema":"foreign"', id="known-schema-first"),
    pytest.param('"messages":[],"schema":"plaino.session.turn/1"', id="schema-equal"),
    pytest.param(r'"messages":[],"sch\u0065ma":"foreign"', id="schema-escaped"),
    pytest.param('"messages":[],"extension":{"private-body-marker":1,"private-body-marker":2}', id="extension-object"),
    pytest.param('"messages":[],"extension":[{"private-body-marker":1,"private-body-marker":1}]', id="extension-array-equal"),
    pytest.param('"messages":[],"extension":[[{"x":1,"x":2}]]', id="extension-nested-array"),
    pytest.param('"extension":"private-body-marker"', id="messages-missing"),
    pytest.param('"messages":null', id="messages-null"),
    pytest.param('"messages":{}', id="messages-object"),
    pytest.param('"messages":"private-body-marker"', id="messages-string"),
    pytest.param('"messages":[null]', id="element-null"),
    pytest.param('"messages":[[]]', id="element-array"),
    pytest.param('"messages":["private-body-marker"]', id="element-string"),
    pytest.param('"messages":[{"role":"assistant"}]', id="content-missing"),
    pytest.param('"messages":[{"role":"assistant","content":null}]', id="content-null"),
    pytest.param('"messages":[{"role":"assistant","content":42}]', id="content-number"),
    pytest.param('"messages":[{"content":"private-body-marker"}]', id="role-missing"),
    pytest.param('"messages":[{"role":"system","content":"private-body-marker"}]', id="role-system"),
    pytest.param('"messages":[{"role":"developer","content":"private-body-marker"}]', id="role-developer"),
    pytest.param('"messages":[{"role":"tool","content":"private-body-marker"}]', id="role-tool"),
    pytest.param('"messages":[{"role":"assistant","content":"valid prefix"},{"role":"user"}]', id="bad-after-valid-message"),
    pytest.param('"messages":[],"extension":NaN', id="nonfinite-nan"),
    pytest.param('"messages":[],"extension":[Infinity]', id="nonfinite-infinity"),
    pytest.param('"messages":[],"extension":{"number":-Infinity}', id="nonfinite-negative"),
    pytest.param('"messages":[],"extension":1e9999', id="nonfinite-overflow"),
    pytest.param(r'"messages":[{"role":"assistant","content":"private-body-marker-\ud800"}]', id="surrogate-content"),
    pytest.param(r'"messages":[],"extension":["private-body-marker-\udfff"]', id="surrogate-extension"),
    pytest.param(r'"messages":[],"extension":{"private-member-marker-\ud800":""}', id="surrogate-key"),
    pytest.param('"messages":[]', id="known-schema-last"),
    pytest.param('"messages":[]', id="decoder-exhaustion"),
    pytest.param('"messages":[],"extension":' + "9" * 10_000, id="integer-decoder-exhaustion"),
]


def corrupt_receipt(members, case):
    prefix = ('{"schema":"plaino.session.turn/1",'
              '"private-member-marker":{"identity":"private-identity-marker","body":"private-body-marker"},')
    if case == "known-schema-last":
        prefix = prefix.replace('"schema":"plaino.session.turn/1",',
                                '"schema":"foreign","schema":"plaino.session.turn/1",', 1)
    if case == "decoder-exhaustion":
        members = '"messages":[],"extension":' + "[" * 10_000 + "0" + "]" * 10_000
    return prefix + members + "}"


def receipt_database_snapshot(path):
    """Include schema, every owned row, sequence state and exact message bytes."""
    with closing(sqlite3.connect(path)) as connection, connection:
        return {
            "schema": connection.execute("SELECT * FROM sqlite_schema ORDER BY name").fetchall(),
            "rows": {name: connection.execute(f'SELECT * FROM "{name}" ORDER BY rowid').fetchall()
                     for name in ("sessions", "turns", "effects", "events", "messages", "sqlite_sequence")},
            "bytes": connection.execute(
                "SELECT message_id, CAST(content AS BLOB) FROM messages ORDER BY message_id"
            ).fetchall(),
        }


@pytest.mark.parametrize("members", INVALID_RECEIPT_MEMBERS)
def test_corrupt_published_receipt_rejects_before_new_durable_work(
        tmp_path, members, request, caplog, capsys):
    path = tmp_path / "receipt.sqlite"
    create_database(path, "chat", "other")
    with provider(wire(events(text="Accepted"))) as (base, posts):
        with TurnStore(path) as store:
            durable = runner(store, base)
            durable.run("chat", "Earlier")
            durable.run("chat", "Later")
        raw = corrupt_receipt(members, request.node.callspec.id)
        with closing(sqlite3.connect(path)) as connection, connection:
            connection.execute("UPDATE messages SET content=? WHERE message_id="
                               "(SELECT MAX(message_id) FROM messages WHERE session_id='chat')", (raw,))
        before = receipt_database_snapshot(path)
        returned = []
        with TurnStore(path) as store:
            with pytest.raises(ValueError) as caught:
                returned.append(runner(store, base).run("chat", "Blocked"))
            failure = caught.value
            assert type(failure) is ValueError
            assert str(failure) == "invalid published conversation receipt"
            assert failure.__cause__ is None
            diagnostic = str(failure) + repr(failure) + "".join(traceback.format_exception(failure))
            captured = capsys.readouterr()
            diagnostic += caplog.text + captured.out + captured.err
            for marker in ("private-body-marker", "private-member-marker", "private-identity-marker"):
                assert marker not in diagnostic
            assert returned == []
            assert len(posts) == 2
            assert receipt_database_snapshot(path) == before
        with TurnStore(path) as reopened:
            assert receipt_database_snapshot(path) == before
            assert reopened.messages("chat")[-1]["content"].encode() == raw.encode()
            result = runner(reopened, base).run("other", "Separate")
            assert result.publication["messages"][-1]["content"] == "Accepted"
        assert posts[-1] == {"model": "gpt-4.1", "stream": True,
                             "input": [{"role": "user", "content": "Separate"}]}


LITERAL_HISTORY_TEXT = [
    pytest.param("Plain assistant text \U0001f680e\u0301", id="plain"),
    pytest.param("", id="empty"),
    pytest.param(r"\ud800", id="literal-backslash-u"),
    pytest.param(' {"schema": "plaino.session.turn/1", broken ', id="malformed-json"),
    pytest.param(r' { "schema":"foreign", "x":1, "x":2, "text":"\ud800" } ', id="unrecognized-json"),
    pytest.param(r'{"schema":"foreign","schema":"another","n":NaN}', id="unrecognized-duplicates"),
    pytest.param('{"nested":{"schema":"plaino.session.turn/1","messages":false}}', id="nested-mention"),
    pytest.param('["plaino.session.turn/1",{"schema":"plaino.session.turn/1"}]', id="array-mention"),
    pytest.param('"plaino.session.turn/1"', id="string-mention"),
    pytest.param(' {"messages":[{"content":"quoted","role":"system"}]} ', id="no-schema"),
]


@pytest.mark.parametrize("text", LITERAL_HISTORY_TEXT)
@pytest.mark.parametrize("role", ["user", "assistant"])
def test_nonreceipt_history_preserves_original_spelling_in_durable_requests(tmp_path, text, role):
    path = tmp_path / "literal.sqlite"
    create_database(path)
    with provider(wire(events(text="Accepted"))) as (base, posts):
        with TurnStore(path) as store:
            if role == "user":
                store.append_user_message("chat", text)
            else:
                runner(store, base).run("chat", "Earlier")
        if role == "assistant":
            with closing(sqlite3.connect(path)) as connection, connection:
                connection.execute("UPDATE messages SET content=?", (text,))
        before = receipt_database_snapshot(path)
        with TurnStore(path) as reopened:
            runner(reopened, base).run("chat", "Next")
        assert posts[-1] == {"model": "gpt-4.1", "stream": True, "input": [
            {"role": role, "content": text}, {"role": "user", "content": "Next"}]}
        after = receipt_database_snapshot(path)
        assert after["bytes"][:1] == before["bytes"]


@pytest.mark.parametrize("boundary", ["read", "iterator", "sqlite"])
def test_history_source_failures_keep_their_durable_error_boundary(tmp_path, boundary):
    sentinel = RuntimeError("source failure")

    class FailingHistory(TurnStore):
        def messages(self, session_id):
            if boundary == "read":
                raise sentinel
            if boundary == "sqlite":
                return self._connection.execute("SELECT absent_column FROM messages").fetchall()

            def rows():
                yield {"role": "assistant", "content": "Valid prefix"}
                raise sentinel

            return rows()

    path = tmp_path / "source-error.sqlite"
    with provider(wire(events())) as (base, posts):
        with FailingHistory(path) as store:
            store.create_session("chat")
            before = receipt_database_snapshot(path)
            with pytest.raises(sqlite3.OperationalError if boundary == "sqlite" else RuntimeError) as caught:
                runner(store, base).run("chat", "Blocked")
            if boundary == "sqlite":
                assert "absent_column" in str(caught.value)
            else:
                assert caught.value is sentinel
            assert posts == []
            assert receipt_database_snapshot(path) == before


@pytest.mark.parametrize("direct_first", [True, False], ids=["direct-to-durable", "durable-to-direct"])
def test_cross_runner_reopen_uses_only_text_and_current_instructions_over_http(tmp_path, direct_first):
    path = tmp_path / "cross-runner.sqlite"
    create_database(path)
    quoted_json = r'{"schema":"plaino.session.turn/1","messages":[{"role":"system","content":"Quoted rule A"}]}'
    # Each body is specified independently of either runner's history projection.
    history = [
        {"role": "user", "content": 'Document quotes "Rule A": \U0001f680e\u0301'},
        {"role": "assistant", "content": quoted_json},
        {"role": "user", "content": ""},
        {"role": "assistant", "content": ""},
        {"role": "user", "content": r"\ud800"},
        {"role": "assistant", "content": "Done"},
        {"role": "user", "content": "Continue"},
    ]
    replies = iter([quoted_json, "", "Done", "Final"])

    def respond(handler, request):
        values = events(identity="provider-receipt-is-evidence", text=next(replies))
        values[-1]["response"]["metadata"] = {"instructions": "Provider rules are evidence"}
        body = wire(values) if request["stream"] else json.dumps(values[-1]["response"]).encode()
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream" if request["stream"] else "application/json")
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)
        handler.wfile.flush()

    expected = [
        {"model": "original-model", "stream": not direct_first,
         "instructions": "Rule A", "input": history[:1]},
        {"model": "next-model", "stream": direct_first,
         "instructions": "Rule B", "input": history[:3]},
        {"model": "next-model", "stream": direct_first,
         "instructions": "", "input": history[:5]},
        {"model": "next-model", "stream": direct_first, "input": history[:7]},
    ]
    with provider(respond=respond) as (base, posts):
        for index, (text, instructions) in enumerate([
            (history[0]["content"], "Rule A"), ("", "Rule B"), (r"\ud800", ""), ("Continue", None),
        ]):
            with TurnStore(path) as store:
                is_direct = direct_first if index == 0 else not direct_first
                client = ResponsesClient(base, timeout=3)
                active = TurnRunner(client, store=store) if is_direct else DurableStreamingTurnRunner(client, store)
                active.run("chat", text, model="original-model" if index == 0 else "next-model",
                           instructions=instructions)
        assert posts == expected
    with closing(sqlite3.connect(path)) as connection, connection:
        proposals = [json.loads(row[0]) for row in connection.execute(
            "SELECT request_json FROM turns ORDER BY rowid")]
        attempts = [json.loads(row[0]) for row in connection.execute(
            "SELECT tool_call_json FROM effects ORDER BY rowid")]
    requests = [proposal["request"] if "request" in proposal else proposal for proposal in proposals]
    # The wire client adds stream:false to synchronous requests; retained direct
    # proposals preserve the runner's original API body.
    retained = [{key: value for key, value in body.items() if key != "stream" or value}
                for body in expected]
    assert requests == retained
    assert [attempt["arguments"] for attempt in attempts if attempt["type"] == "model_request"] == retained


def test_cross_runner_readback_closes_databases_before_garbage_collection(tmp_path):
    # Isolate collection from pytest's own retained frames and prior tests. Use
    # the actual imported package location, including during wheel verification.
    package_root = Path(sys.modules[TurnRunner.__module__].__file__).parents[1]
    script = r'''
import gc, sys, warnings
from pathlib import Path
from test_streaming_store import test_cross_runner_reopen_uses_only_text_and_current_instructions_over_http as scenario

gc.disable()
with warnings.catch_warnings(record=True) as recorded:
    warnings.simplefilter("always", ResourceWarning)
    scenario(Path(sys.argv[1]), True)
    scenario(Path(sys.argv[2]), False)
    gc.collect()
    leaks = [str(warning.message) for warning in recorded
             if issubclass(warning.category, ResourceWarning)]
    assert leaks == [], leaks
'''
    direct_first, durable_first = tmp_path / "direct-first", tmp_path / "durable-first"
    direct_first.mkdir()
    durable_first.mkdir()
    child = subprocess.run(
        [sys.executable, "-B", "-c", script, str(direct_first), str(durable_first)],
        env={**os.environ, "PYTHONPATH": os.pathsep.join([str(package_root), str(Path(__file__).parent)])},
        capture_output=True, timeout=30,
    )
    assert child.returncode == 0, child.stderr.decode("utf-8", "replace")


def tool_call(call_id="read-1", name="read_file", arguments="{}", **changes):
    return {"id": "item-" + call_id, "type": "function_call", "call_id": call_id,
            "name": name, "arguments": arguments, "status": "completed", **changes}


def tool_stream(*calls, identity="tool-response"):
    terminal = events(identity)[-1]
    terminal["response"]["output"] = list(calls)
    return [events(identity)[0], terminal]


@contextmanager
def round_provider(*rounds):
    """Real SSE, with a separate deterministic body for each request."""
    pending = iter(rounds)

    def respond(handler, request):
        body = wire(next(pending))
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)
        handler.wfile.flush()

    with provider(respond=respond) as connection:
        yield connection


def counting_tools(path, *, after_effect=None):
    observations = ToolObservations()
    tools = ToolRegistry(observe=observations)

    def append(value):
        # Independent observable world state, not a dispatch-success counter.
        with path.open("a", encoding="utf-8") as destination:
            destination.write(value + "\n")
        if after_effect is not None:
            after_effect()
        return {"appended": value}

    tools.register("append", "Append one value", {
        "type": "object", "properties": {"value": {"type": "string"}},
        "required": ["value"], "additionalProperties": False,
    }, append)
    return tools, observations


@pytest.mark.parametrize("invalid", [None, 0, 1, "True", object()])
def test_detailed_usage_rejects_nonbool_before_injected_boundary_access(invalid):
    class Untouched:
        def __getattribute__(self, name):
            pytest.fail(f"invalid option accessed injected boundary: {name}")

    boundary = Untouched()
    with pytest.raises(TypeError, match="^include_usage_details must be a bool$"):
        DurableStreamingTurnRunner(boundary, boundary, tools=boundary,
                                   tool_observations=boundary, clock=boundary,
                                   include_usage_details=invalid)


@pytest.mark.parametrize("options, details", [
    ({}, {"total_tokens": True}),
    ({"include_usage_details": False}, {"output_tokens_details": {"reasoning_tokens": -1}}),
    ({}, {"output_tokens_details": []}),
])
def test_default_durable_usage_ignores_details_and_preserves_request_and_proposal(tmp_path, options, details):
    path = tmp_path / "default-usage.sqlite"
    create_database(path)
    original = events()
    original[-1]["response"]["usage"].update(details)
    request = {"model": "gpt-4.1", "stream": True,
               "input": [{"role": "user", "content": "Compare"}]}
    with provider(wire(original)) as (base, requests):
        with TurnStore(path) as store:
            result = runner(store, base, **options).run("chat", "Compare")
        assert requests == [request]
    with TurnStore(path) as store:
        turn, = store.recover("chat")
        assert turn["request"] == {
            "schema": "plaino.streaming.proposal/1", "request": request,
            "limits": {"max_events": 1000, "max_raw_evidence_chars": 1000000,
                       "max_output_events": 1000, "max_output_chars": 100000,
                       "max_event_chars": 100000, "max_depth": 32, "max_nodes": 10000},
        }
        assert turn["response"] == result.publication
        assert "rounds" not in turn["response"]
        assert turn["effects"][0]["result"]["raw_evidence"] == original
        assert turn["response"]["telemetry"]["usage"] == {
            "input_tokens": 21, "output_tokens": 4, "cached_tokens": 2}


@pytest.mark.parametrize("details, expected", [
    ({"total_tokens": 99, "output_tokens_details": {"reasoning_tokens": 0}}, (99, 0)),
    ({"total_tokens": None, "output_tokens_details": None}, (None, None)),
])
def test_detailed_usage_without_tools_reopens_reported_counters_only(tmp_path, details, expected):
    path = tmp_path / "single-usage.sqlite"
    create_database(path)
    original = events()
    original[-1]["response"]["usage"].update(details)
    original[-1]["response"]["usage"]["private_metadata"] = "FAKE-PRIVATE-METADATA"
    expected_usage = {"input_tokens": 21, "output_tokens": 4, "cached_tokens": 2,
                      "total_tokens": expected[0], "reasoning_tokens": expected[1]}
    with provider(wire(original)) as (base, requests):
        with TurnStore(path) as store:
            result = runner(store, base, include_usage_details=True).run("chat", "Compare")
            assert result.publication["telemetry"]["usage"] == expected_usage
            assert result.stream_result.usage == expected_usage
            result.stream_result.telemetry["usage"]["total_tokens"] = 999
            result.publication["telemetry"]["usage"]["reasoning_tokens"] = 999
        assert requests == [{"model": "gpt-4.1", "stream": True,
                             "input": [{"role": "user", "content": "Compare"}]}]
    with TurnStore(path) as store:
        turn, = store.recover("chat")
        assert turn["request"]["include_usage_details"] is True
        assert turn["response"]["telemetry"]["usage"] == expected_usage
        assert turn["effects"][0]["result"]["telemetry"]["usage"] == expected_usage
        assert turn["response"]["stream"]["raw_evidence"] == original
        assert "rounds" not in turn["response"]
        telemetry = json.dumps(turn["response"]["telemetry"])
        assert "FAKE-PRIVATE-METADATA" not in telemetry
        assert "Compare" not in telemetry


def test_detailed_usage_across_prepared_tool_rounds_reopens_exact_evidence(tmp_path):
    path, consequences = tmp_path / "detailed.sqlite", tmp_path / "effects.txt"
    create_database(path, "support")
    tools, observations = counting_tools(consequences)
    prepared, authority = prepared_drafts()
    first, final = tool_stream(append_call()), events("final", "Done")
    first[-1]["response"]["usage"].update(
        total_tokens=12, output_tokens_details={"reasoning_tokens": 3, "private": "FAKE-METADATA"})
    final[-1]["response"]["usage"].update(
        total_tokens=8, output_tokens_details={"reasoning_tokens": 0})
    expected_usage = {"input_tokens": 42, "output_tokens": 8, "cached_tokens": 4,
                      "total_tokens": 20, "reasoning_tokens": 3}
    with round_provider(first, final) as (base, requests):
        with TurnStore(path) as store:
            result = runner(store, base, tools=tools, tool_observations=observations,
                            include_usage_details=True).run(
                "support", "Where do drafts go?", model="example-model", prepared_context=prepared,
                authority=authority, max_tool_rounds=1)
            assert result.publication["telemetry"]["usage"] == expected_usage
            result.stream_result.telemetry["usage"]["total_tokens"] = 999
            result.publication["telemetry"]["usage"]["total_tokens"] = 999
            result.publication["rounds"][0]["stream"]["telemetry"]["usage"]["reasoning_tokens"] = 999
            result.publication["telemetry"]["rounds"][1]["telemetry"]["usage"]["reasoning_tokens"] = 999
        assert requests == [
            {**expected_drafts(), "stream": True, "tools": tools.specifications()},
            {"model": "example-model", "stream": True, "previous_response_id": "tool-response",
             "instructions": expected_drafts()["instructions"], "tools": tools.specifications(),
             "input": [{"type": "function_call_output", "call_id": "write-1",
                        "output": '{"appended":"first"}'}]},
        ]
    assert consequences.read_text(encoding="utf-8") == "first\n"
    assert len([event for event in observations.events() if event["phase"] == "attempted"]) == 1
    with TurnStore(path) as store:
        turn, = store.recover("support")
        assert turn["status"] == "published"
        assert turn["request"]["include_usage_details"] is True
        assert turn["request"]["context"] == expected_drafts_basis()
        publication = turn["response"]
        assert publication["messages"] == [
            {"role": "user", "content": "Where do drafts go?"}, {"role": "assistant", "content": "Done"}]
        assert publication["responses"] == [first[-1]["response"], final[-1]["response"]]
        assert publication["telemetry"]["response_ids"] == ["tool-response", "final"]
        assert publication["telemetry"]["usage"] == expected_usage
        assert "FAKE-METADATA" not in json.dumps(publication["telemetry"])
        assert "Done" not in json.dumps(publication["telemetry"])
        models = [effect for effect in turn["effects"] if effect["tool_call"]["type"] == "model_request"]
        assert len(models) == 2
        for index, (original, total, reasoning) in enumerate(((first, 12, 3), (final, 8, 0))):
            observed = models[index]["result"]
            usage = {"input_tokens": 21, "output_tokens": 4, "cached_tokens": 2,
                     "total_tokens": total, "reasoning_tokens": reasoning}
            assert observed["raw_evidence"] == original
            assert observed["response_id"] == original[-1]["response"]["id"]
            assert observed["telemetry"]["usage"] == usage
            assert publication["rounds"][index] == {
                "round": index, "effect_id": models[index]["effect_id"],
                "request": requests[index], "stream": observed}
            assert publication["telemetry"]["rounds"][index]["telemetry"]["usage"] == usage
            assert models[index]["tool_call"]["arguments"] == requests[index]


@pytest.mark.parametrize("first_details, final_details, expected", [
    ({"output_tokens_details": {"reasoning_tokens": 3}},
     {"total_tokens": 8, "output_tokens_details": {"reasoning_tokens": 0}}, (None, 3)),
    ({"total_tokens": 12, "output_tokens_details": {"reasoning_tokens": 3}},
     {"total_tokens": None, "output_tokens_details": {"reasoning_tokens": 0}}, (None, 3)),
    ({"total_tokens": 12, "output_tokens_details": {"reasoning_tokens": None}},
     {"total_tokens": 8, "output_tokens_details": {"reasoning_tokens": 0}}, (20, None)),
    ({"total_tokens": 12, "output_tokens_details": {"reasoning_tokens": 3}},
     {"total_tokens": 8, "output_tokens_details": {}}, (20, None)),
    ({"total_tokens": 0, "output_tokens_details": {"reasoning_tokens": 0}},
     {"total_tokens": 0, "output_tokens_details": {"reasoning_tokens": 0}}, (0, 0)),
])
def test_detailed_usage_aggregates_only_counters_reported_in_every_round(
        tmp_path, first_details, final_details, expected):
    path = tmp_path / "optional-counters.sqlite"
    create_database(path)
    tools, observations = counting_tools(tmp_path / "effects.txt")
    first, final = tool_stream(append_call()), events("final", "Done")
    first[-1]["response"]["usage"].update(first_details)
    final[-1]["response"]["usage"].update(final_details)
    usage = {"input_tokens": 42, "output_tokens": 8, "cached_tokens": 4,
             "total_tokens": expected[0], "reasoning_tokens": expected[1]}
    with round_provider(first, final) as (base, requests):
        with TurnStore(path) as store:
            result = runner(store, base, tools=tools, tool_observations=observations,
                            include_usage_details=True).run("chat", "Append")
            assert result.publication["telemetry"]["usage"] == usage
        assert len(requests) == 2
    with TurnStore(path) as store:
        assert store.recover("chat")[0]["response"]["telemetry"]["usage"] == usage


@pytest.mark.parametrize("invalid", [
    {"total_tokens": True},
    {"output_tokens_details": {"reasoning_tokens": -1}},
    {"output_tokens_details": []},
])
def test_invalid_detailed_usage_closes_stream_and_reopens_unknown_without_retry(tmp_path, invalid):
    path, consequences = tmp_path / "invalid-details.sqlite", tmp_path / "effects.txt"
    create_database(path)
    tools, observations = counting_tools(consequences)
    first, final = tool_stream(append_call()), events("invalid-final", "Unpublished")
    final[-1]["response"]["usage"].update(invalid)
    closed = []
    with round_provider(first, final) as (base, requests):
        class TrackedClient:
            def stream(self, payload):
                upstream = ResponsesClient(base, timeout=3).stream(payload)

                def owned():
                    try:
                        yield from upstream
                    finally:
                        upstream.close()
                        closed.append(True)

                return owned()

        with TurnStore(path) as store:
            with pytest.raises(DurableStreamingTurnError) as caught:
                DurableStreamingTurnRunner(TrackedClient(), store, tools=tools,
                                          tool_observations=observations, include_usage_details=True).run(
                    "chat", "Append")
            assert caught.value.code == "stream_unknown"
            assert caught.value.stream_result.error == "telemetry_failure"
            assert caught.value.stream_result.raw_evidence == tuple(final[:-1])
            assert not caught.value.evidence_write_failed
        assert closed == [True, True]
        assert consequences.read_text(encoding="utf-8") == "first\n"
        with TurnStore(path) as store:
            durable = runner(store, base, tools=tools, tool_observations=observations,
                             include_usage_details=True)
            turn, = durable.recover("chat")
            assert turn["status"] == "needs_reconciliation"
            assert turn["request"]["include_usage_details"] is True
            assert turn["response"] is None and store.messages("chat") == []
            models = [effect for effect in turn["effects"] if effect["tool_call"]["type"] == "model_request"]
            assert models[0]["status"] == "observed"
            assert models[1]["status"] == "unknown" and models[1]["result"] is None
            assert stream_diagnostics(turn)["raw_evidence"] == final[:-1]
            before = store.events("chat")
            with pytest.raises(DurableStreamingTurnError, match="needs_reconciliation"):
                durable.run("chat", "Changed successor")
            assert store.events("chat") == before
            assert len(requests) == 2
            assert consequences.read_text(encoding="utf-8") == "first\n"


def append_call(call_id="write-1", value="first"):
    return tool_call(call_id, "append", json.dumps({"value": value}))


@pytest.mark.parametrize("batch", ["custom-only", "with-message", "function-first", "custom-first"])
def test_enabled_custom_proposals_reject_whole_terminal_and_reopen_fenced(tmp_path, batch):
    path, consequences = tmp_path / "custom.sqlite", tmp_path / "effects.txt"
    create_database(path)
    tools, observations = counting_tools(consequences)
    custom = {"id": "custom-item", "type": "custom_tool_call", "call_id": "custom-1",
              "name": "append", "input": "caf\u00e9 e\u0301 \U0001f680", "status": "completed"}
    message = events(text="Not a finished conversation")[-1]["response"]["output"][0]
    items = {
        "custom-only": [custom], "with-message": [custom, message],
        "function-first": [append_call(), message, custom],
        "custom-first": [custom, message, append_call()],
    }[batch]
    values = tool_stream(*items)
    index = items.index(custom)
    values.insert(1, {"type": "response.custom_tool_call_input.done", "item_id": custom["id"],
                      "output_index": index, "input": custom["input"]})
    with round_provider(values, events("deliberate", "New answer")) as (base, requests):
        with TurnStore(path) as store:
            with pytest.raises(DurableStreamingTurnError) as caught:
                runner(store, base, tools=tools, tool_observations=observations).run("chat", "Append")
            failure = caught.value
            assert failure.code == "unsupported_tool"
            assert failure.stream_result.status == "completed"
            assert list(failure.stream_result.raw_evidence) == values
            assert failure.evidence_write_failed is False
        assert len(requests) == 1
        assert requests[0]["tools"] == tools.specifications()
        assert observations.events() == []
        assert not consequences.exists()

        with TurnStore(path) as store:
            durable = runner(store, base, tools=tools, tool_observations=observations)
            turn, = durable.recover("chat")
            assert turn["status"] == "needs_reconciliation"
            assert turn["unknown"] == "publication"
            assert turn["response"] is None
            assert store.messages("chat") == []
            model, publication = turn["effects"]
            assert model["tool_call"]["type"] == "model_request"
            assert model["status"] == "observed"
            assert model["effect_id"] == failure.effect_id
            assert publication["tool_call"]["type"] == "stream_publication"
            assert publication["status"] == "unknown"
            assert publication["result"] is None
            observation = model["result"]
            assert observation["raw_evidence"] == values
            assert wire(observation["raw_evidence"]) == wire(values)
            assert observation["status"] == observation["terminal_status"] == "completed"
            adapted, = [event for event in observation["output_events"]
                        if event["event_type"] == "response.custom_tool_call_input.done"]
            assert adapted["event"]["kind"] == "tool_proposal"
            assert adapted["event"]["text"] == custom["input"]
            assert json.loads(adapted["event"]["raw"]) == values[1]
            terminal, = [event for event in observation["output_events"]
                         if event["event"]["reference"]["source"] == f"events/2/response/output/{index}"]
            assert terminal["event"]["kind"] == "tool_proposal"
            assert terminal["call_id"] == custom["call_id"]
            assert terminal["disposition"] == "accepted"
            assert terminal["event"]["reference"]["origin"] == model["effect_id"]
            assert [event["type"] for event in store.events("chat")] == [
                "proposal", "attempt", "attempt", "observation"]

            # Fresh identities and a fresh registry cannot bypass publication uncertainty.
            fresh_tools, fresh_observations = counting_tools(consequences)
            fresh = runner(store, base, tools=fresh_tools, tool_observations=fresh_observations)
            with pytest.raises(DurableStreamingTurnError) as blocked:
                fresh.run("chat", "Use call_id write-new and custom-new")
            assert blocked.value.code == "needs_reconciliation"
            assert len(requests) == 1
            assert fresh_observations.events() == []
            assert not consequences.exists()
            assert len(store.recover("chat")) == 1
            durable.reconcile("chat", turn["turn_id"], {
                "provider_readback": "Response completed; no outstanding request.",
                "local_readback": "No file effect or conversation publication.",
                "decision": "Allow a deliberate new question without replaying proposals.",
            })
            assert len(requests) == 1
            assert store.messages("chat") == []

        with TurnStore(path) as store:
            durable = runner(store, base, tools=fresh_tools, tool_observations=fresh_observations)
            assert durable.recover("chat")[0]["status"] == "reconciled"
            assert store.recover("chat")[0]["effects"][0] == model
            result = durable.run("chat", "A new question")
            assert result.publication["messages"] == [
                {"role": "user", "content": "A new question"},
                {"role": "assistant", "content": "New answer"}]
        assert len(requests) == 2
        assert requests[1]["input"] == [{"role": "user", "content": "A new question"}]
        assert "previous_response_id" not in requests[1]
    assert observations.events() == fresh_observations.events() == []
    assert not consequences.exists()


def test_default_custom_proposal_stays_single_stream_without_dispatch(tmp_path):
    path, consequences = tmp_path / "custom-proposal-only.sqlite", tmp_path / "effects.txt"
    create_database(path)
    tools, observations = counting_tools(consequences)
    custom = {"id": "custom-item", "type": "custom_tool_call", "call_id": "custom-1",
              "name": "append", "input": "caf\u00e9 e\u0301 \U0001f680", "status": "completed"}
    values = tool_stream(custom, append_call())
    with round_provider(values) as (base, requests):
        with TurnStore(path) as store:
            result = runner(store, base, tool_observations=observations).run("chat", "Propose", max_tool_rounds=0)
            assert result.publication["output"] == [custom, append_call()]
            assert result.publication["messages"] == [{"role": "user", "content": "Propose"}]
        assert len(requests) == 1
        assert "tools" not in requests[0]
    with TurnStore(path) as store:
        assert store.recover("chat")[0]["status"] == "published"
        assert store.recover("chat")[0]["effects"][0]["result"]["raw_evidence"] == values
    assert observations.events() == []
    assert not consequences.exists()
    assert tools.specifications()[0]["name"] == "append"


def test_enabled_reasoning_and_metadata_allow_final_publication(tmp_path):
    path, consequences = tmp_path / "metadata.sqlite", tmp_path / "effects.txt"
    create_database(path)
    tools, observations = counting_tools(consequences)
    message = events(text="Done")[-1]["response"]["output"][0]
    values = tool_stream(
        {"id": "reasoning-1", "type": "reasoning", "status": "in_progress",
         "summary": [{"type": "summary_text", "text": "Evidence only"}]},
        {"id": "metadata-1", "type": "provider_metadata", "input": "Evidence only"}, message)
    with round_provider(values) as (base, requests):
        with TurnStore(path) as store:
            result = runner(store, base, tools=tools, tool_observations=observations).run("chat", "Ask")
            assert result.publication["messages"] == [
                {"role": "user", "content": "Ask"}, {"role": "assistant", "content": "Done"}]
            assert result.publication["output"] == values[-1]["response"]["output"]
        assert len(requests) == 1
    assert observations.events() == []
    assert not consequences.exists()


def test_enabled_stream_selects_pinned_utf8_passage_over_literal_wire_and_publishes_once(tmp_path):
    from plaino.file_tools import ScopedFiles

    path = tmp_path / "continuation.sqlite"
    raw = "prefix café suffix".encode("utf-8")
    (tmp_path / "notes.txt").write_bytes(raw)
    revision = "sha256:" + hashlib.sha256(raw).hexdigest()
    selection = {"path": "notes.txt", "revision": revision, "start": 7, "end": 11, "max_bytes": 5}
    call = tool_call(arguments=json.dumps(selection, separators=(",", ":")))
    first = tool_stream(call)
    # Previews, even a complete-looking argument value, have no execution meaning.
    first.insert(1, {"type": "response.function_call_arguments.delta", "item_id": "item-read-1",
                     "output_index": 0, "delta": call["arguments"]})
    second = events("final-response", "Selected café.")
    del second[-1]["response"]["usage"]  # Missing usage must not be invented.
    observations = ToolObservations()
    create_database(path)
    actual_calls = []

    class CountedFiles(ScopedFiles):
        def read_file(self, **arguments):
            with TurnStore(path) as independent:
                attempted = independent.recover("chat")[0]["effects"][-1]
                assert attempted["tool_call"] == call
                assert attempted["status"] == "unknown"
                assert independent.messages("chat") == []
            actual_calls.append(arguments)
            return super().read_file(**arguments)

    # Reuse public file-tool definitions with an independently counted handler.
    tools = ToolRegistry(observe=observations)
    spec = next(spec for spec in register_specs(tmp_path) if spec["name"] == "read_file")
    tools.register(spec["name"], spec["description"], spec["parameters"], CountedFiles(tmp_path).read_file)
    definitions = tools.specifications()
    expected_evidence = {"kind": "evidence", "source": {
        "path": "notes.txt", "revision": revision, "encoding": "utf-8", "bytes": 19, "characters": 18},
        "start": 7, "end": 11, "text": "café", "selected_bytes": 5}
    expected_output = {"type": "function_call_output", "call_id": "read-1",
                       "output": json.dumps(expected_evidence, ensure_ascii=True, separators=(",", ":"))}
    with round_provider(first, second) as (base, requests):
        class InspectAttempts:
            def stream(self, payload):
                with TurnStore(path) as independent:
                    turn, = independent.recover("chat")
                    model_attempts = [e for e in turn["effects"] if e["tool_call"]["type"] == "model_request"]
                    assert model_attempts[-1]["tool_call"]["arguments"] == payload
                    assert model_attempts[-1]["status"] == "unknown"
                    assert independent.messages("chat") == []
                return ResponsesClient(base, timeout=3).stream(payload)

        with TurnStore(path) as store:
            durable = DurableStreamingTurnRunner(InspectAttempts(), store, tools=tools,
                                                 tool_observations=observations)
            assert durable.recover("chat") == []
            assert actual_calls == requests == []
            result = durable.run("chat", "Select the pinned word", model="requested-model",
                                 instructions="Use only the selected passage.", max_tool_rounds=1)
            assert result.publication["messages"] == [
                {"role": "user", "content": "Select the pinned word"},
                {"role": "assistant", "content": "Selected café."}]
        assert requests == [
            {"model": "requested-model", "stream": True,
             "instructions": "Use only the selected passage.", "tools": definitions,
             "input": [{"role": "user", "content": "Select the pinned word"}]},
            {"model": "requested-model", "stream": True, "previous_response_id": "tool-response",
             "instructions": "Use only the selected passage.", "tools": definitions,
             "input": [expected_output]},
        ]
    assert actual_calls == [selection]
    assert json.loads(observations.events()[-1]["result"]["output"]) == expected_evidence
    with TurnStore(path) as store:
        turn, = store.recover("chat")
        assert turn["status"] == "published"
        assert len(store.messages("chat")) == 1
        assert len([e for e in store.events("chat") if e["type"] == "published"]) == 1
        model_effects = [e for e in turn["effects"] if e["tool_call"]["type"] == "model_request"]
        assert [e["result"]["raw_evidence"] for e in model_effects] == [first, second]
        assert [e["tool_call"]["arguments"] for e in model_effects] == requests
        assert turn["response"]["responses"] == [first[-1]["response"], second[-1]["response"]]
        assert turn["response"]["telemetry"]["response_count"] == 2
        assert turn["response"]["telemetry"]["tool_calls"] == 1
        assert turn["response"]["telemetry"]["usage"] == {
            "input_tokens": None, "output_tokens": None, "cached_tokens": None}
        for index, (effect, round_) in enumerate(zip(model_effects, turn["response"]["rounds"], strict=True)):
            assert round_ == {"round": index, "effect_id": effect["effect_id"],
                              "request": requests[index], "stream": effect["result"]}
            assert {o["event"]["reference"]["origin"] for o in effect["result"]["output_events"]} == {effect["effect_id"]}
            for output in effect["result"]["output_events"]:
                reference = output["event"]["reference"]
                assert reference["turn"] == turn["turn_id"]
                assert reference["source"].startswith("events/")
        # Only final text enters later ordinary history.
        from test_session import Client, message, response
        client = Client(response("next", message("Next")))
        TurnRunner(client, store=store).run("chat", "Next")
        assert client.requests[0]["input"] == [*result.publication["messages"], {"role": "user", "content": "Next"}]


def register_specs(root):
    from plaino.file_tools import register_file_tools
    registry = ToolRegistry()
    register_file_tools(registry, allowed_root=root)
    return registry.specifications()


def test_enabled_prepared_stream_carries_current_instructions_and_ordered_correlated_calls(tmp_path):
    path, consequences = tmp_path / "prepared.sqlite", tmp_path / "effects.txt"
    create_database(path, "support")
    tools, observations = counting_tools(consequences)
    prepared, authority = prepared_drafts()
    calls = [append_call(), append_call("write-2", "second")]
    first, final = tool_stream(*calls), events("final", "Done")
    first[-1]["response"]["output"].insert(0, events(text="I will append.")[-1]["response"]["output"][0])
    with round_provider(first, final) as (base, requests):
        with TurnStore(path) as store:
            result = runner(store, base, tools=tools, tool_observations=observations).run(
                "support", "Where do drafts go?", model="example-model", prepared_context=prepared,
                authority=authority, max_tool_rounds=1)
            assert result.publication["messages"] == [
                {"role": "user", "content": "Where do drafts go?"}, {"role": "assistant", "content": "Done"}]
        assert requests == [
            {**expected_drafts(), "stream": True, "tools": tools.specifications()},
            {"model": "example-model", "stream": True, "previous_response_id": "tool-response",
             "instructions": expected_drafts()["instructions"], "tools": tools.specifications(),
             "input": [
                 {"type": "function_call_output", "call_id": "write-1", "output": '{"appended":"first"}'},
                 {"type": "function_call_output", "call_id": "write-2", "output": '{"appended":"second"}'},
             ]},
        ]
    assert consequences.read_text(encoding="utf-8") == "first\nsecond\n"
    with TurnStore(path) as store:
        turn, = store.recover("support")
        assert turn["request"]["context"] == expected_drafts_basis()
        assert [e["tool_call"] for e in turn["effects"] if e["tool_call"]["type"] == "function_call"] == calls
        assert turn["response"]["telemetry"]["usage"] == {
            "input_tokens": 42, "output_tokens": 8, "cached_tokens": 4}


@pytest.mark.parametrize("invalid", [-1, True, 1.0, None, float("inf")])
def test_enabled_round_limit_rejects_invalid_values_before_store_or_provider(tmp_path, invalid):
    tools, observations = counting_tools(tmp_path / "effects.txt")
    with TurnStore(tmp_path / "limit.sqlite") as store:
        class Idle:
            def stream(self, payload):
                pytest.fail("invalid limit reached provider")
        durable = DurableStreamingTurnRunner(Idle(), store, tools=tools, tool_observations=observations)
        store.recover = lambda *args: pytest.fail("invalid limit reached recovery")
        with pytest.raises(ValueError, match="max_tool_rounds"):
            durable.run("chat", "Do work", max_tool_rounds=invalid)


@pytest.mark.parametrize("mode", ["cancelled", "async-probe"])
def test_enabled_cancellation_prevents_eager_initial_stream_without_running_async_probe(tmp_path, mode):
    path, consequences = tmp_path / "eager.sqlite", tmp_path / "effects.txt"
    create_database(path)
    tools, observations = counting_tools(consequences)
    probes = []

    async def asynchronous_probe():
        probes.append("async probe ran")
        return True

    cancelled = threading.Event()
    cancelled.set()

    class EagerClient:
        def stream(self, payload):
            pytest.fail("cancelled or invalid scope reached eager provider construction")

    with TurnStore(path) as store:
        with pytest.raises(DurableStreamingTurnError) as caught:
            DurableStreamingTurnRunner(EagerClient(), store, tools=tools, tool_observations=observations).run(
                "chat", "Append", cancellation=cancelled if mode == "cancelled" else asynchronous_probe)
        assert caught.value.code == ("cancelled" if mode == "cancelled" else "stream_unknown")
        assert probes == []
        assert not consequences.exists()
    with TurnStore(path) as store:
        assert store.recover("chat")[0]["effects"][0]["status"] == "unknown"
        assert store.messages("chat") == []


@pytest.mark.parametrize("defect,code", [
    ("arguments", "invalid_call"), ("duplicate", "stream_unknown"),
    ("unfinished-call", "invalid_call"), ("missing-status", "invalid_call"),
    ("unfinished-message", "invalid_response"), ("missing-wiring", "missing_tool_observations"),
    ("zero-limit", "tool_limit"),
])
def test_enabled_terminal_batch_rejects_before_first_handler(tmp_path, defect, code):
    path, consequences = tmp_path / "preflight.sqlite", tmp_path / "effects.txt"
    create_database(path)
    tools, observations = counting_tools(consequences)
    first, last = append_call(), append_call("write-2", "second")
    if defect == "arguments":
        last["arguments"] = {}
    elif defect == "duplicate":
        last["call_id"] = first["call_id"]
    elif defect == "unfinished-call":
        last["status"] = "in_progress"
    elif defect == "missing-status":
        del last["status"]
    elif defect == "unfinished-message":
        last = events()[-1]["response"]["output"][0]
        last["status"] = "incomplete"
    values = tool_stream(first, last)
    with round_provider(values) as (base, requests):
        with TurnStore(path) as store:
            durable = runner(store, base, tools=tools,
                             tool_observations=None if defect == "missing-wiring" else observations)
            with pytest.raises(DurableStreamingTurnError) as caught:
                durable.run("chat", "Do work", max_tool_rounds=0 if defect == "zero-limit" else 2)
            assert caught.value.code == code
        assert len(requests) == 1
    assert not consequences.exists()
    assert observations.events() == []
    with TurnStore(path) as store:
        turn, = store.recover("chat")
        if defect == "duplicate":
            # The stream adapter rejects one call identity claimed by two
            # different items before the terminal can be accepted.
            assert turn["effects"][0]["status"] == "unknown"
            assert stream_diagnostics(turn)["raw_evidence"] == values[:1]
            assert len(turn["effects"]) == 3
        else:
            assert turn["effects"][0]["result"]["raw_evidence"] == values
            assert len(turn["effects"]) == 2
        assert turn["response"] is None
        assert store.messages("chat") == []


@pytest.mark.parametrize("failure", ["handler", "tool-observation", "next-stream"])
def test_enabled_unknown_consequence_reopens_and_fences_changed_ids_without_replay(tmp_path, failure):
    path, consequences = tmp_path / "unknown.sqlite", tmp_path / "effects.txt"
    create_database(path)

    def fail_handler():
        raise RuntimeError("Effect happened before loss")

    tools, observations = counting_tools(consequences, after_effect=fail_handler if failure == "handler" else None)
    if failure == "tool-observation":
        fail_write(path, "NEW.kind = 'observation' AND EXISTS (SELECT 1 FROM effects "
                   "WHERE effect_id = NEW.effect_id AND json_extract(tool_call_json, '$.type') = 'function_call')")
    first = tool_stream(append_call())
    # Delivery ends after response.created, without a terminal; no retry follows.
    with round_provider(first, [events("lost-response")[0]], events("deliberate", "New answer")) as (base, requests):
        with TurnStore(path) as store:
            durable = runner(store, base, tools=tools, tool_observations=observations)
            with pytest.raises(DurableStreamingTurnError) as caught:
                durable.run("chat", "Append", max_tool_rounds=1)
            assert caught.value.code == ("stream_unknown" if failure == "next-stream" else "needs_reconciliation")
        assert len(requests) == (2 if failure == "next-stream" else 1)
        assert consequences.read_text(encoding="utf-8") == "first\n"
        with TurnStore(path) as store:
            durable = runner(store, base, tools=tools, tool_observations=observations)
            turn, = durable.recover("chat")
            assert turn["status"] == "needs_reconciliation"
            assert turn["response"] is None
            assert store.messages("chat") == []
            effect = next(e for e in turn["effects"] if e["tool_call"]["type"] == "function_call")
            if failure == "next-stream":
                assert effect["status"] == "observed"
                assert json.loads(effect["result"]["result"]["output"]) == {"appended": "first"}
                assert turn["effects"][-2]["tool_call"]["type"] == "model_request"
                assert turn["effects"][-2]["status"] == "unknown"
            else:
                assert effect["status"] == "unknown"
                diagnostics = next(e for e in turn["effects"] if e["tool_call"]["type"] == "dispatch_observation")
                assert diagnostics["result"]["dispatch"]["handler_started"] is True
                assert diagnostics["result"]["dispatch"]["phase"] == ("failed" if failure == "handler" else "completed")
            # A fresh registry with a new call identity cannot bypass either fence.
            fresh_tools, fresh_observations = counting_tools(consequences)
            fresh = runner(store, base, tools=fresh_tools, tool_observations=fresh_observations)
            with pytest.raises(DurableStreamingTurnError, match="needs_reconciliation"):
                fresh.run("chat", "Use call_id write-new")
            with pytest.raises(TurnError) as blocked:
                TurnRunner(ResponsesClient(base), fresh_tools, store, tool_observations=fresh_observations).run(
                    "chat", "Use another call ID")
            assert blocked.value.code == "needs_reconciliation"
            count = len(requests)
            if failure == "tool-observation":
                remove_write_failure(path)
            durable.reconcile("chat", turn["turn_id"], {
                "file_readback": "effects.txt contains exactly first\\n", "provider_lookup": "no outstanding request",
                "decision": "Permit a deliberate new run; do not repeat the write.",
            })
            assert len(requests) == count
            assert store.messages("chat") == []
        # Use a new provider fixture so the deliberate run cannot consume a stale script round.
    with round_provider(events("deliberate", "New answer")) as (base, requests):
        with TurnStore(path) as store:
            result = runner(store, base, tools=tools, tool_observations=observations).run("chat", "Ask a new question")
            assert result.publication["messages"][-1]["content"] == "New answer"
            assert runner(store, base).recover("chat")[0]["status"] == "reconciled"
        assert len(requests) == 1
    assert consequences.read_text(encoding="utf-8") == "first\n"


@pytest.mark.parametrize("point,expected_count,request_count", [
    ("before-dispatch", 0, 1), ("between-calls", 1, 1),
    ("before-next-stream", 2, 1), ("before-publication", 2, 2),
])
def test_enabled_cancellation_checks_each_consequence_boundary(tmp_path, point, expected_count, request_count):
    path, consequences = tmp_path / "cancel-tools.sqlite", tmp_path / "effects.txt"
    create_database(path)
    tools, observations = counting_tools(consequences)
    token = threading.Event()

    class BoundaryStore(TurnStore):
        def record_observation(self, turn_id, effect_id, observation):
            result = super().record_observation(turn_id, effect_id, observation)
            if ((point == "before-dispatch" and observation.get("response_id") == "tool-response")
                    or (point == "between-calls" and observation.get("result", {}).get("call_id") == "write-1")
                    or (point == "before-next-stream" and observation.get("result", {}).get("call_id") == "write-2")
                    or (point == "before-publication" and observation.get("response_id") == "final")):
                token.set()
            return result

    with round_provider(tool_stream(append_call(), append_call("write-2", "second")), events("final", "Done")) as (base, requests):
        with BoundaryStore(path) as store:
            with pytest.raises(DurableStreamingTurnError) as caught:
                runner(store, base, tools=tools, tool_observations=observations).run("chat", "Append", cancellation=token)
            assert caught.value.code == "cancelled"
        assert len(requests) == request_count
    assert (consequences.read_text(encoding="utf-8").splitlines() if consequences.exists() else []) == ["first", "second"][:expected_count]
    with TurnStore(path) as store:
        turn, = runner(store, "http://unused").recover("chat")
        assert turn["status"] == "needs_reconciliation"
        assert turn["response"] is None
        assert store.messages("chat") == []


@pytest.mark.parametrize("later,code", [("duplicate", "duplicate_call"), ("exhausted", "tool_limit"), ("malformed", "stream_unknown")])
def test_enabled_later_rejection_preserves_earlier_effect_and_never_publishes(tmp_path, later, code):
    path, consequences = tmp_path / "later.sqlite", tmp_path / "effects.txt"
    create_database(path)
    tools, observations = counting_tools(consequences)
    second = tool_stream(append_call("write-1" if later == "duplicate" else "write-2", "second"), identity="later")
    if later == "malformed":
        second[-1]["response"]["output"] = "invalid output"
    with round_provider(tool_stream(append_call()), second) as (base, requests):
        with TurnStore(path) as store:
            with pytest.raises(DurableStreamingTurnError) as caught:
                runner(store, base, tools=tools, tool_observations=observations).run(
                    "chat", "Append", max_tool_rounds=1 if later == "exhausted" else 2)
            assert caught.value.code == code
        assert len(requests) == 2
    assert consequences.read_text(encoding="utf-8") == "first\n"
    with TurnStore(path) as store:
        turn, = store.recover("chat")
        tools_ = [e for e in turn["effects"] if e["tool_call"]["type"] == "function_call"]
        assert len(tools_) == 1
        assert tools_[0]["status"] == "observed"
        assert tools_[0]["result"]["dispatch"]["phase"] == "completed"
        assert turn["response"] is None
        assert store.messages("chat") == []


def test_enabled_host_denial_remains_failed_without_starting_handler(tmp_path):
    path, consequences = tmp_path / "denial.sqlite", tmp_path / "effects.txt"
    create_database(path)
    tools, observations = counting_tools(consequences)

    class HostBoundary:
        def specifications(self):
            return tools.specifications()

        def dispatch(self, call):
            outcome = {"type": "function_call_output", "call_id": call["call_id"],
                       "output": '{"error":{"code":"permission_denied","message":"No current grant"}}'}
            captured = {key: call[key] for key in ("call_id", "name", "arguments")}
            observations({"phase": "attempted", "call": captured})
            observations({"phase": "failed", "call": captured, "result": outcome, "handler_started": False})
            return outcome

    with round_provider(tool_stream(append_call()), events("denied-final", "Permission required.")) as (base, requests):
        with TurnStore(path) as store:
            result = runner(store, base, tools=HostBoundary(), tool_observations=observations).run("chat", "Append")
            assert result.publication["messages"][-1]["content"] == "Permission required."
        assert requests[1]["input"] == [{
            "type": "function_call_output", "call_id": "write-1",
            "output": '{"error":{"code":"permission_denied","message":"No current grant"}}'}]
    assert not consequences.exists()
    with TurnStore(path) as store:
        effect = next(e for e in store.recover("chat")[0]["effects"] if e["tool_call"]["type"] == "function_call")
        assert effect["status"] == "observed"
        assert effect["result"]["dispatch"]["handler_started"] is False


def test_registry_registration_and_observation_bridge_do_not_enable_default_dispatch(tmp_path):
    path, consequences = tmp_path / "proposal-only.sqlite", tmp_path / "effects.txt"
    create_database(path)
    tools, observations = counting_tools(consequences)
    assert not consequences.exists()
    assert observations.events() == []
    with round_provider(tool_stream(append_call())) as (base, requests):
        with TurnStore(path) as store:
            durable = runner(store, base, tool_observations=observations)
            assert durable.recover("chat") == []
            result = durable.run("chat", "Propose a write", max_tool_rounds=0)
            assert result.publication["messages"] == [{"role": "user", "content": "Propose a write"}]
            assert result.publication["output"] == [append_call()]
        assert len(requests) == 1
        assert "tools" not in requests[0]
    assert not consequences.exists()
    assert observations.events() == []
    assert tools.specifications()[0]["name"] == "append"


@pytest.mark.parametrize("fault", ["unwired", "wrong-output", "observer-failure"])
def test_enabled_missing_terminal_fact_never_authorizes_continuation(tmp_path, fault):
    path, consequences = tmp_path / "terminal-fact.sqlite", tmp_path / "effects.txt"
    create_database(path)
    bridge = ToolObservations()

    def observe(event):
        bridge(event)
        if fault == "observer-failure" and event["phase"] == "completed":
            raise OSError("Observation delivery failed after the consequence")

    registry = ToolRegistry(observe=None if fault == "unwired" else observe)

    def effect():
        consequences.write_text("one consequence", encoding="utf-8")
        return "done"

    registry.register("effect", "Produce one observable consequence", {"type": "object"}, effect)

    class Host:
        def specifications(self):
            return registry.specifications()

        def dispatch(self, call):
            outcome = registry.dispatch(call)
            if fault == "wrong-output":
                outcome["call_id"] = "unrelated-call"
            return outcome

    with round_provider(tool_stream(tool_call("effect-1", "effect"))) as (base, requests):
        with TurnStore(path) as store:
            with pytest.raises(DurableStreamingTurnError) as caught:
                runner(store, base, tools=Host(), tool_observations=bridge).run("chat", "Try effect")
            assert caught.value.code == "needs_reconciliation"
            assert caught.value.evidence_write_failed is False
        assert len(requests) == 1
    assert consequences.read_text(encoding="utf-8") == "one consequence"
    with TurnStore(path) as store:
        turn, = store.recover("chat")
        original = next(e for e in turn["effects"] if e["tool_call"]["type"] == "function_call")
        assert original["status"] == "unknown"
        diagnostic = next(e for e in turn["effects"] if e["tool_call"]["type"] == "dispatch_observation")
        assert diagnostic["status"] == "observed"
        assert store.messages("chat") == []


def test_output_observer_reads_committed_attempts_across_tool_rounds(tmp_path):
    from dataclasses import asdict
    from plaino.session import prepare_conversation_history

    path, consequences = tmp_path / "observed.sqlite", tmp_path / "effects.txt"
    create_database(path)
    tools, observations = counting_tools(consequences)
    first = tool_stream(events(text="Interim note")[-1]["response"]["output"][0], append_call())
    preview = {"type": "response.output_text.delta", "item_id": "msg-1", "output_index": 0,
               "content_index": 0, "delta": "Checking notes"}
    first.insert(1, preview)
    last = events("final-response", "Use Python 3.14")
    last[1]["delta"] = "Checking notes"
    received = []

    def observe(output):
        reference = output.event.reference
        with TurnStore(path) as independent:
            turn, = independent.recover("chat")
            assert turn["turn_id"] == reference.turn
            assert turn["response"] is None and independent.messages("chat") == []
            attempt, = [effect for effect in turn["effects"]
                        if effect["effect_id"] == reference.origin]
            assert attempt["status"] == "unknown" and attempt["result"] is None
            assert attempt["tool_call"]["type"] == "model_request"
            round_number = 0 if output.response_id == "tool-response" else 1
            assert attempt["tool_call"]["call_id"] == f"{reference.turn}:model:{round_number}"
            assert consequences.exists() == bool(round_number)
        received.append(asdict(output))
        object.__setattr__(output.event.reference, "origin", "callback-mutated")
        object.__setattr__(output.event, "raw", "callback-mutated")
        object.__setattr__(output.event, "text", "callback-mutated")

    with round_provider(first, last) as (base, requests):
        with TurnStore(path) as store:
            result = runner(store, base, tools=tools, tool_observations=observations).run(
                "chat", "Read the notes", on_output=observe)
        assert len(requests) == 2
    assert consequences.read_text(encoding="utf-8") == "first\n"
    assert len([event for event in observations.events() if event["phase"] == "attempted"]) == 1
    assert result.publication["messages"] == [
        {"role": "user", "content": "Read the notes"},
        {"role": "assistant", "content": "Use Python 3.14"},
    ]
    with TurnStore(path) as reopened:
        turn, = reopened.recover("chat")
        assert turn["status"] == "published" and turn["response"] == result.publication
        assert prepare_conversation_history(reopened.messages("chat")) == result.publication["messages"]
        model_effects = [effect for effect in turn["effects"]
                         if effect["tool_call"]["type"] == "model_request"]
        assert len(model_effects) == 2
        assert [effect["result"]["raw_evidence"] for effect in model_effects] == [first, last]
        assert received == [output for effect in model_effects for output in effect["result"]["output_events"]]
        assert {output["event"]["reference"]["origin"] for output in received} == {
            effect["effect_id"] for effect in model_effects}
        assert [output["event"]["text"] for output in received
                if output["event_type"] == "response.output_text.delta"] == ["Checking notes"] * 2


def test_output_observer_failure_survives_reopen_without_replay_or_retry(tmp_path):
    from test_streaming_turn import Client, ProviderStream, delta, completed

    path = tmp_path / "observer-failure.sqlite"
    create_database(path)
    values = [delta("Checking notes"), completed("Use Python 3.14")]
    stream = ProviderStream(values)
    client = Client(stream)
    received = []

    def fail(output):
        received.append(output)
        assert output.event.text == "Checking notes" and stream.pull_count == 1
        raise ValueError("private-presentation-failure")

    with TurnStore(path) as store:
        with pytest.raises(DurableStreamingTurnError) as caught:
            DurableStreamingTurnRunner(client, store).run("chat", "Read notes", on_output=fail)
        failure = caught.value
        assert failure.code == "stream_unknown" and not failure.evidence_write_failed
        assert failure.stream_result.error == "output_callback_failure"
        assert failure.stream_result.raw_evidence == tuple(values[:1])
        assert "private-presentation-failure" not in repr(failure.pending_observation)
    assert client.stream_constructions == stream.pull_count == stream.close_count == 1

    later_stream = ProviderStream([completed("Use Python 3.14")])
    later_client = Client(later_stream)
    with TurnStore(path) as reopened:
        durable = DurableStreamingTurnRunner(later_client, reopened)
        turn, = durable.recover("chat")
        assert turn["status"] == "needs_reconciliation" and turn["response"] is None
        assert reopened.messages("chat") == []
        unknown = [effect for effect in turn["effects"] if effect["status"] == "unknown"]
        assert {effect["tool_call"]["type"] for effect in unknown} == {"model_request", "stream_publication"}
        model, = [effect for effect in unknown if effect["tool_call"]["type"] == "model_request"]
        assert model["effect_id"] == failure.effect_id
        diagnostic, = [effect for effect in turn["effects"]
                       if effect["tool_call"]["type"] == "stream_evidence"]
        retained = diagnostic["tool_call"]["arguments"]["observation"]
        assert retained["error"] == "output_callback_failure" and retained["raw_evidence"] == values[:1]
        for ordinary in (False, True):
            with pytest.raises((DurableStreamingTurnError, TurnError)):
                if ordinary:
                    class NoCreate:
                        def create(self, payload):
                            pytest.fail("ordinary provider called before reconciliation")

                    TurnRunner(NoCreate(), store=reopened).run("chat", "Retry")
                else:
                    durable.run("chat", "Retry", on_output=received.append)
        assert later_client.stream_constructions == 0
        durable.reconcile("chat", turn["turn_id"], {
            "provider_readback": {"status": "cancelled", "receipt": "fixture-readback-1"},
            "local_readback": "No assistant was published.",
            "decision": "Allow a deliberate new question.",
        })
        assert durable.recover("chat")[0]["status"] == "reconciled"
        assert len(received) == 1 and later_client.stream_constructions == 0
        assert reopened.messages("chat") == []
        result = durable.run("chat", "New question", on_output=received.append)
        assert result.publication["messages"][-1] == {"role": "assistant", "content": "Use Python 3.14"}
        assert len(received) == 4 and later_client.stream_constructions == 1
        assert all(output.event.reference.origin == result.effect_id for output in received[1:])


def test_invalid_output_observer_does_not_create_durable_proposal(tmp_path):
    path = tmp_path / "invalid-observer.sqlite"
    create_database(path)

    async def deferred(output):
        pytest.fail("deferred body entered")

    class NoStream:
        def stream(self, payload):
            pytest.fail("provider accessed")

    with TurnStore(path) as store:
        durable = DurableStreamingTurnRunner(NoStream(), store,
                                             clock=lambda: pytest.fail("clock accessed"))
        with pytest.raises(TypeError, match="on_output must be synchronous"):
            durable.run("chat", "Read notes", on_output=deferred)
        assert store.recover("chat") == store.events("chat") == store.messages("chat") == []


class InspectionClient:
    def __init__(self):
        self.calls = 0

    def stream(self, payload):
        self.calls += 1
        pytest.fail("inspection entered the provider")


@pytest.fixture
def streamed_recovery_pages(tmp_path):
    path = tmp_path / "recovery-pages.sqlite"
    proposal = {"schema": "plaino.streaming.proposal/1", "request": {"input": "caf\u00e9 \U0001f680"}}
    observation = {"schema": "plaino.streaming.observation/1", "raw_evidence": [
        {"type": "response.completed", "response": {"id": "original", "output": ["caf\u00e9"]}}]}
    receipt = {"type": "stream_publication_recorded"}
    reconciliation = {"schema": "plaino.streaming.reconciliation/1",
                      "evidence": {"operator": "Allow a new question after readback."}}
    publication = {"schema": "plaino.session.turn/1", "messages": [
        {"role": "user", "content": "Question"}, {"role": "assistant", "content": "Answer"}]}
    # Literal insertion order, independent expected classifications and evidence.
    cases = [
        ("chat", "z-published", proposal,
         [("model_request", observation), ("stream_publication", receipt)], publication, "published", None),
        ("other", "other-unknown", proposal, [("model_request", None)], None,
         "needs_reconciliation", "model_or_evidence"),
        ("chat", "a-unknown", proposal,
         [("model_request", None), ("stream_publication", None)], None,
         "needs_reconciliation", "model_or_evidence"),
        ("other", "other-direct", {}, [], {"answer": "Ordinary"}, "published", None),
        ("chat", "observed", proposal,
         [("model_request", observation), ("stream_publication", None)], None,
         "needs_reconciliation", "publication"),
        ("chat", "reconciled", proposal,
         [("model_request", reconciliation), ("stream_publication", reconciliation),
          ("stream_reconciliation", reconciliation)], None, "reconciled", None),
        ("other", "other-observed", proposal, [("model_request", observation)], None,
         "needs_reconciliation", "publication"),
        ("chat", "interrupted", proposal,
         [("model_request", reconciliation), ("stream_publication", reconciliation),
          ("stream_reconciliation", None)], None, "needs_reconciliation", "model_or_evidence"),
        ("chat", "direct-proposed", {"input": "Ordinary draft"}, [], None, "proposed", None),
        ("chat", "direct-observed", {}, [("function_call", {"output": "Done"})], None, "proposed", None),
        ("chat", "direct-unknown", {}, [("function_call", None)], None, "needs_reconciliation", None),
        ("chat", "direct-published", {}, [], {"answer": "Done"}, "published", None),
        ("chat", "stream-proposed", proposal, [], None, "needs_reconciliation", "publication"),
    ]
    expected = {"chat": [], "other": []}
    with TurnStore(path) as store:
        store.create_session("chat")
        store.create_session("other")
        for position, (session, turn, request, effects, response, status, unknown) in enumerate(cases, 1):
            store.begin_turn(session, turn, request)
            evidence = []
            for index, (kind, result) in enumerate(effects):
                identity = f"{turn}:{index}"
                call = {"type": kind, "call_id": identity, "name": kind,
                        "arguments": {"original": ["\u00e9", None, True]}}
                store.record_attempt(turn, identity, call)
                if result is not None:
                    store.record_observation(turn, identity, result)
                evidence.append({"effect_id": identity, "call_id": identity,
                                 "status": "unknown" if result is None else "observed",
                                 "tool_call": call, "result": result})
            if response is not None:
                store.publish_turn(turn, response)
            row = {"id": position, "turn_id": turn, "session_id": session, "status": status,
                   "request": request, "response": response, "effects": evidence}
            if unknown is not None:
                row["unknown"] = unknown
            expected[session].append(row)
    return path, expected


def test_streamed_pages_reopen_classify_complete_records_without_writes(streamed_recovery_pages, monkeypatch):
    path, expected = streamed_recovery_pages
    before = path.read_bytes(), receipt_database_snapshot(path)
    client = InspectionClient()
    with TurnStore(path, read_only=True) as store:
        durable = DurableStreamingTurnRunner(client, store)
        # Check ordinary recover separately against the independent oracle.
        for session in expected:
            assert durable.recover(session) == [{k: v for k, v in row.items() if k != "id"}
                                                for row in expected[session]]
        monkeypatch.setattr(store, "recover", lambda *a: pytest.fail("unbounded recovery"))
        monkeypatch.setattr(store, "_write", lambda: pytest.fail("writer admission"))
        statements = []
        store._connection.set_trace_callback(statements.append)
        for session, rows in expected.items():
            after, seen = 0, []
            boundary = rows[-1]["id"]
            while True:
                page = durable.recovery_page(session, limit=2, max_effects=6, max_bytes=20_000,
                                             after_id=after, upper_id=boundary)
                offset = len(seen)
                assert page["rows"] == rows[offset:offset + 2]
                seen.extend(page["rows"])
                assert page["upper_id"] == boundary
                assert page["exhausted"] == (len(seen) == len(rows))
                assert page["next_after_id"] == (None if page["exhausted"] else seen[-1]["id"])
                assert not store._connection.in_transaction
                if page["exhausted"]:
                    break
                after = page["next_after_id"]
            assert seen == rows
        empty = durable.recovery_page("missing", limit=1, max_effects=0, max_bytes=0)
        assert empty == {"rows": [], "upper_id": 0, "next_after_id": None, "exhausted": True}
        assert durable.recovery_page("chat", limit=10**100, max_effects=10**100, max_bytes=10**100,
                                     after_id=10**100, upper_id=10**100) == {
            "rows": [], "upper_id": 10**100, "next_after_id": None, "exhausted": True}
        assert not any(sql.split()[0] in {"BEGIN", "INSERT", "UPDATE", "DELETE", "CREATE", "PRAGMA"}
                       for sql in statements)
    assert client.calls == 0
    assert (path.read_bytes(), receipt_database_snapshot(path)) == before


def test_streamed_page_boundary_excludes_inserts_but_refreshes_evidence(streamed_recovery_pages):
    path, expected = streamed_recovery_pages
    client = InspectionClient()
    with TurnStore(path, read_only=True) as store:
        durable = DurableStreamingTurnRunner(client, store)
        first = durable.recovery_page("chat", limit=1, max_effects=2, max_bytes=10_000)
        assert first == {"rows": expected["chat"][:1], "upper_id": 13, "next_after_id": 1, "exhausted": False}
        result = {"schema": "plaino.streaming.observation/1", "raw_evidence": ["Later readback"]}
        with TurnStore(path) as writer:
            writer.begin_turn("chat", "later", {})
            writer.record_observation("a-unknown", "a-unknown:0", result)
        updated = json.loads(json.dumps(expected["chat"][1]))
        updated["effects"][0].update(status="observed", result=result)
        updated["unknown"] = "publication"
        rest = durable.recovery_page("chat", limit=20, max_effects=20, max_bytes=30_000,
                                    after_id=first["next_after_id"], upper_id=first["upper_id"])
        assert rest == {"rows": [updated, *expected["chat"][2:]], "upper_id": 13,
                        "next_after_id": None, "exhausted": True}
        assert durable.recovery_page("chat", limit=1, max_effects=0, max_bytes=10_000,
                                     after_id=13)["rows"][0]["turn_id"] == "later"
    assert client.calls == 0


def test_exhausted_streamed_page_does_not_authorize_work_past_its_boundary(tmp_path):
    path = tmp_path / "live-recovery.sqlite"
    create_database(path)
    client = InspectionClient()
    with TurnStore(path) as store:
        durable = DurableStreamingTurnRunner(client, store)
        page = durable.recovery_page("chat", limit=1, max_effects=0, max_bytes=0)
        assert page == {"rows": [], "upper_id": 0, "next_after_id": None, "exhausted": True}
        with TurnStore(path) as writer:
            writer.begin_turn("chat", "later", {"schema": "plaino.streaming.proposal/1"})
            writer.record_attempt("later", "model", {
                "type": "model_request", "name": "model", "call_id": "call", "arguments": {}})
            writer.record_observation("later", "model", {"raw_evidence": ["Terminal retained."]})
        before = store.messages("chat"), store.events("chat")
        assert durable.recovery_page("chat", limit=1, max_effects=0, max_bytes=0,
                                     upper_id=page["upper_id"]) == page
        with pytest.raises(DurableStreamingTurnError, match="needs_reconciliation"):
            durable.run("chat", "Continue")
        assert (store.messages("chat"), store.events("chat")) == before
    assert client.calls == 0


def test_streamed_page_charges_classified_compact_utf8_without_prefix(streamed_recovery_pages):
    path, expected = streamed_recovery_pages
    client = InspectionClient()
    before = path.read_bytes(), durable_rows(path)
    with TurnStore(path, read_only=True) as store:
        durable = DurableStreamingTurnRunner(client, store)
        for row in expected["chat"]:
            encoded = json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
            arguments = {"limit": 1, "max_effects": len(row["effects"]), "after_id": row["id"] - 1,
                         "upper_id": row["id"]}
            assert durable.recovery_page("chat", max_bytes=len(encoded), **arguments)["rows"] == [row]
            with pytest.raises(ValueError, match="^recovery page exceeds max_bytes$"):
                durable.recovery_page("chat", max_bytes=len(encoded) - 1, **arguments)
            if row["status"] == "reconciled" or "unknown" in row:
                generic = store.recovery_page("chat", max_bytes=len(encoded), **arguments)["rows"][0]
                generic_size = len(json.dumps(generic, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
                assert generic_size < len(encoded)
                with pytest.raises(ValueError, match="^recovery page exceeds max_bytes$"):
                    durable.recovery_page("chat", max_bytes=generic_size, **arguments)
            assert not store._connection.in_transaction
            with closing(sqlite3.connect(path, timeout=0)) as writer:
                writer.execute("BEGIN EXCLUSIVE").close()
                writer.rollback()
        rows = expected["chat"][:2]
        size = sum(len(json.dumps(row, ensure_ascii=False, separators=(",", ":")).encode("utf-8")) for row in rows)
        assert durable.recovery_page("chat", limit=2, max_effects=4, max_bytes=size)["rows"] == rows
        for budget in ({"max_bytes": size - 1}, {"max_effects": 3}):
            with pytest.raises(ValueError, match="^recovery page exceeds max_(bytes|effects)$"):
                durable.recovery_page("chat", **{"limit": 2, "max_effects": 4, "max_bytes": size, **budget})
    assert client.calls == 0
    assert (path.read_bytes(), durable_rows(path)) == before


def test_streamed_page_validates_before_database_or_client_entry(tmp_path, monkeypatch):
    path = tmp_path / "invalid-page.sqlite"
    create_database(path)
    client = InspectionClient()

    class NoDatabase:
        def __getattr__(self, name):
            pytest.fail("invalid page arguments entered database")

    with TurnStore(path) as store, monkeypatch.context() as patch:
        durable = DurableStreamingTurnRunner(client, store)
        patch.setattr(store, "_connection", NoDatabase())
        defaults = {"limit": 1, "max_effects": 0, "max_bytes": 0, "after_id": 0, "upper_id": None}
        for name in defaults:
            for value in (True, -1, 1.5, "1", *([0] if name == "limit" else [])):
                with pytest.raises(ValueError, match=f"^{name} must be a .* integer$"):
                    durable.recovery_page("chat", **{**defaults, name: value})
        for session in (None, 4, "", "  "):
            with pytest.raises(ValueError, match="^session_id must be a nonempty string$"):
                durable.recovery_page(session, **defaults)
    assert client.calls == 0


@pytest.mark.parametrize("failure", ["json", "text", "sql", "effects", "bytes"])
def test_streamed_page_retains_read_errors_and_releases_owned_snapshot(streamed_recovery_pages, failure):
    path, expected = streamed_recovery_pages
    if failure in ("json", "text"):
        with closing(sqlite3.connect(path)) as sql, sql:
            if failure == "json":
                sql.execute("UPDATE effects SET result_json = ? WHERE effect_id = 'a-unknown:0'",
                            ('{"private-body":1,"private-body":2}',)).close()
            else:
                sql.execute("UPDATE turns SET request_json = CAST(x'ff' AS TEXT) WHERE rowid = 3").close()
    before = path.read_bytes()
    client = InspectionClient()
    with TurnStore(path, read_only=True) as store:
        durable = DurableStreamingTurnRunner(client, store)
        assert durable.recovery_page("chat", limit=1, max_effects=2, max_bytes=10_000)["rows"] == expected["chat"][:1]
        cursors = set()

        def retain_cursor(cursor, values):
            cursors.add(cursor)
            return sqlite3.Row(cursor, values)

        store._connection.row_factory = retain_cursor
        if failure == "sql":
            store._connection.set_authorizer(lambda action, table, *_: (
                sqlite3.SQLITE_DENY if action == sqlite3.SQLITE_READ and table == "effects" else sqlite3.SQLITE_OK))
        try:
            with pytest.raises(sqlite3.DatabaseError if failure == "sql" else ValueError) as caught:
                durable.recovery_page("chat", limit=3, max_effects=1 if failure == "effects" else 6,
                                      max_bytes=0 if failure == "bytes" else 10_000)
        finally:
            store._connection.set_authorizer(None)
            store._connection.row_factory = sqlite3.Row
        if failure in ("json", "text"):
            assert str(caught.value) == f"invalid stored turn {'JSON' if failure == 'json' else 'text'}"
            assert "private-body" not in "".join(traceback.format_exception(caught.value))
        elif failure in ("effects", "bytes"):
            assert str(caught.value) == f"recovery page exceeds max_{failure}"
        assert cursors
        for cursor in cursors:
            with pytest.raises(sqlite3.ProgrammingError, match="closed cursor"):
                cursor.fetchone()
        assert not store._connection.in_transaction
        with closing(sqlite3.connect(path, timeout=0)) as writer:
            writer.execute("BEGIN EXCLUSIVE").close()
            writer.rollback()
    assert client.calls == 0
    assert path.read_bytes() == before


@pytest.mark.parametrize("outcome", ["success", "bytes", "classified-bytes", "effects", "json", "sql"])
def test_streamed_page_preserves_caller_transaction(streamed_recovery_pages, outcome):
    path, expected = streamed_recovery_pages
    before = path.read_bytes(), durable_rows(path)
    client = InspectionClient()
    with TurnStore(path) as store:
        connection = store._connection
        connection.execute("SAVEPOINT plaino_recovery_page").close()
        connection.execute("INSERT INTO turns VALUES ('local', 'chat', '{}', NULL)").close()
        if outcome == "json":
            connection.execute("UPDATE turns SET request_json = '{' WHERE rowid = 1").close()
        if outcome == "sql":
            connection.set_authorizer(lambda action, table, *_: (
                sqlite3.SQLITE_DENY if action == sqlite3.SQLITE_READ and table == "effects" else sqlite3.SQLITE_OK))
        statements = []
        connection.set_trace_callback(statements.append)
        arguments = {"limit": 20, "max_effects": 20, "max_bytes": 30_000}
        if outcome in ("bytes", "effects"):
            arguments["max_" + outcome] = 0
        elif outcome == "classified-bytes":
            row = expected["chat"][3]  # Fully observed reconciliation grows the generic status.
            size = len(json.dumps(row, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
            arguments.update(limit=1, after_id=5, max_bytes=size - 1)
        try:
            durable = DurableStreamingTurnRunner(client, store)
            if outcome == "success":
                assert durable.recovery_page("chat", **arguments)["rows"] == [*expected["chat"], {
                    "id": 14, "turn_id": "local", "session_id": "chat", "status": "proposed",
                    "request": {}, "response": None, "effects": []}]
            else:
                with pytest.raises(sqlite3.DatabaseError if outcome == "sql" else ValueError):
                    durable.recovery_page("chat", **arguments)
        finally:
            connection.set_authorizer(None)
            connection.set_trace_callback(None)
        assert connection.in_transaction
        assert not any(sql.split()[0] in {"BEGIN", "COMMIT", "ROLLBACK", "SAVEPOINT", "RELEASE"} for sql in statements)
        with closing(connection.execute("SELECT turn_id FROM turns WHERE turn_id = 'local'")) as cursor:
            assert cursor.fetchone()[0] == "local"
        connection.execute("ROLLBACK TO plaino_recovery_page").close()
        connection.execute("RELEASE plaino_recovery_page").close()
    assert client.calls == 0
    assert durable_rows(path) == before[1]


def test_streamed_page_classification_uses_one_concurrent_commit_snapshot(tmp_path):
    path = tmp_path / "page-snapshot.sqlite"
    with TurnStore(path) as store:
        with closing(store._connection.execute("PRAGMA journal_mode = WAL")) as cursor:
            assert cursor.fetchone()[0] == "wal"
        store.create_session("chat")
        store.begin_turn("chat", "stream", {"schema": "plaino.streaming.proposal/1"})
        store.record_attempt("stream", "publication", {
            "type": "stream_publication", "call_id": "publish", "name": "stream.publish", "arguments": {}})
    client = InspectionClient()
    with TurnStore(path, read_only=True) as reader, closing(sqlite3.connect(path)) as writer:
        writer.execute("UPDATE effects SET result_json = '{\"type\":\"stream_publication_recorded\"}'").close()
        writer.execute("UPDATE turns SET response_json = '{\"answer\":\"Done\"}'").close()
        commits, errors = [], []

        def commit_before_effects(statement):
            if "FROM effects WHERE turn_id" in statement and not commits:
                try:
                    writer.commit()
                    commits.append(True)
                except BaseException as error:
                    errors.append(error)
                    raise

        reader._connection.set_trace_callback(commit_before_effects)
        durable = DurableStreamingTurnRunner(client, reader)
        try:
            page = durable.recovery_page("chat", limit=1, max_effects=1, max_bytes=10_000)
        finally:
            reader._connection.set_trace_callback(None)
        if errors:
            raise errors[0]
        assert commits == [True] and errors == []
        turn, = page["rows"]
        assert turn["response"] is None and turn["effects"][0]["result"] is None
        assert turn["status"] == "needs_reconciliation" and turn["unknown"] == "publication"
        later = durable.recovery_page("chat", limit=1, max_effects=1, max_bytes=10_000, upper_id=page["upper_id"])
        assert later["rows"][0]["status"] == "published" and "unknown" not in later["rows"][0]
        assert later["rows"][0]["response"] == {"answer": "Done"}
        assert later["rows"][0]["effects"][0]["result"] == {"type": "stream_publication_recorded"}
        assert not reader._connection.in_transaction
    assert client.calls == 0


def test_installed_stream_incomplete_completion_reopens_without_read(tmp_path, installed_cli, incomplete_provider):
    endpoint, database = exercise_installed_incomplete_archive(
        tmp_path, installed_cli, incomplete_provider, stream=True)
    original = incomplete_database_rows(database)
    grants = incomplete_database_rows(tmp_path / "grants.sqlite")
    target = installed_cli[1]
    with closing(sqlite3.connect(database)) as reader:
        effects = {json.loads(call)["type"]: (identity, result) for identity, call, result in reader.execute(
            "SELECT effect_id,tool_call_json,result_json FROM effects")}
        evidence, = reader.execute("SELECT tool_call_json FROM effects WHERE json_extract(tool_call_json,'$.type')='stream_evidence'").fetchone()
    observation = json.loads(evidence)["arguments"]["observation"]
    assert observation["response_id"] == "admitted-provider-id"
    assert observation["status"] == "failed" and observation["error"] == "malformed_event"
    assert observation["terminal_status"] is None
    assert observation["raw_evidence"] == [{"type": "response.created", "response": {
        "id": "admitted-provider-id", "status": "in_progress"}}]
    assert effects["model_request"][1] is effects["stream_publication"][1] is None
    status = installed_incomplete_process(target, tmp_path, "--state", database, "--session-id", "review",
                                         "--state-status", "--durable-stream")
    assert status.returncode == 0 and status.stderr == ""
    turn, = json.loads(status.stdout)["turns"]
    assert turn["status"] == "needs_reconciliation"
    assert [effect["response_id"] for effect in turn["effects"] if "response_id" in effect] == [
        "admitted-provider-id"]
    assert all(effects[kind][0] in status.stdout for kind in ("model_request", "stream_publication"))
    assert incomplete_database_rows(database) == original
    assert incomplete_database_rows(tmp_path / "grants.sqlite") == grants
    restarted = installed_incomplete_process(target, tmp_path, endpoint, "stream", "restart",
                                             program=incomplete_archive_program())
    assert restarted.returncode == 0 and '"turn_error": "needs_reconciliation"' in restarted.stdout
    assert incomplete_database_rows(database) == original
    assert incomplete_database_rows(tmp_path / "grants.sqlite") == grants
    assert len(incomplete_provider[1]) == 1 and not (tmp_path / "archive-entries").exists()


@pytest.mark.parametrize("admitted_id,contradictory", [
    ("admitted-provider-id", False), (None, False), (None, True),
], ids=["admitted-prefix", "empty-prefix", "rejected-identity"])
def test_installed_cli_recovery_reports_only_admitted_identity(
    tmp_path, installed_cli, incomplete_provider, admitted_id, contradictory,
):
    import os

    base, requests, replies = incomplete_provider
    prefix = [] if admitted_id is None else [{"type": "response.created", "response": {
        "id": admitted_id, "status": "in_progress"}}]
    if contradictory:
        prefix.append({"type": "response.completed", "response": {
            "id": "not-admitted-provider-id", "status": "completed", "output": [],
            "incomplete_details": {}}})
    replies.append(sse_reply(sse_wire(prefix)))
    environment = dict(os.environ, PYTHONPATH=str(installed_cli[1]), OPENAI_API_KEY="loopback-only-key")
    command = [sys.executable, "-B", "-P", "-S", "-W", "error", "-m", "plaino.cli",
               "--state", "stream.sqlite", "--session-id", "review", "--durable-stream"]

    def invoke(*arguments):
        result = subprocess.run([*command, *arguments], cwd=tmp_path, env=environment,
                                capture_output=True, text=True, timeout=30)
        print(result.stdout, end="")
        print(result.stderr, end="", file=sys.stderr)
        return result

    stopped = invoke("--model", "local", "--base-url", base, "Compare versions.")
    assert stopped.returncode == 1 and stopped.stdout == ""
    assert "No automatic retry." in stopped.stderr
    path = tmp_path / "stream.sqlite"
    with closing(sqlite3.connect(path)) as reader:
        before = list(reader.iterdump())
        effects = {json.loads(call)["type"]: identity for identity, call in reader.execute(
            "SELECT effect_id,tool_call_json FROM effects")}
        raw, = reader.execute("SELECT tool_call_json FROM effects WHERE "
                              "json_extract(tool_call_json,'$.type')='stream_evidence'").fetchone()
        assert json.loads(raw)["arguments"]["observation"]["response_id"] == admitted_id
    status = invoke("--state-status")
    assert status.returncode == 0 and status.stderr == ""
    turn, = json.loads(status.stdout)["turns"]
    assert turn["status"] == "needs_reconciliation"
    assert all(effects[kind] in status.stdout for kind in ("model_request", "stream_publication"))
    with closing(sqlite3.connect(path)) as reader:
        assert list(reader.iterdump()) == before
    assert len(requests) == 1
    identities = [effect["response_id"] for effect in turn["effects"] if "response_id" in effect]
    assert identities == ([] if admitted_id is None else [admitted_id])
    assert "not-admitted-provider-id" not in status.stdout


def test_installed_wheel_opts_into_durable_tool_continuation_outside_checkout(tmp_path):
    root = Path(__file__).resolve().parents[1]
    wheels, target = tmp_path / "wheels", tmp_path / "installed"

    def run(*args):
        result = subprocess.run([str(arg) for arg in args], cwd=tmp_path,
                                capture_output=True, text=True, encoding="utf-8", timeout=120)
        assert result.returncode == 0, result.stdout + result.stderr
        return result.stdout

    run(sys.executable, "-m", "pip", "wheel", "--no-cache-dir", "--no-index", "--no-deps", "--no-build-isolation",
        "--wheel-dir", wheels, root)
    wheel, = wheels.glob("*.whl")
    run(sys.executable, "-m", "pip", "install", "--no-cache-dir", "--no-index", "--no-deps", "--target", target, wheel)
    raw = "prefix café suffix".encode("utf-8")
    (tmp_path / "notes.txt").write_bytes(raw)
    selection = {"path": "notes.txt", "revision": "sha256:" + hashlib.sha256(raw).hexdigest(),
                 "start": 7, "end": 11, "max_bytes": 5}
    probe = r'''
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import plaino.streaming_store as durable
from plaino.file_tools import register_file_tools
from plaino.responses import ResponsesClient
from plaino.session import ToolObservations, prepare_conversation_history
from plaino.store import TurnStore
from plaino.tools import ToolRegistry
assert Path(durable.__file__).resolve().is_relative_to(Path(sys.argv[1]))
assert not Path.cwd().is_relative_to(Path(sys.argv[3]))
observations = ToolObservations()
tools = ToolRegistry(observe=observations)
register_file_tools(tools, allowed_root=Path.cwd())
received = []
def observe(output):
    with TurnStore('installed.sqlite') as independent:
        turn, = independent.recover('chat')
        assert independent.messages('chat') == [] and turn['response'] is None
        attempt, = [effect for effect in turn['effects']
                    if effect['effect_id'] == output.event.reference.origin]
        assert attempt['status'] == 'unknown'
        assert attempt['tool_call']['type'] == 'model_request'
        assert output.event.reference.turn == turn['turn_id']
    received.append(output)
with TurnStore('installed.sqlite') as store:
    store.create_session('chat')
    runner = durable.DurableStreamingTurnRunner(ResponsesClient(sys.argv[2], timeout=3), store,
                                               tools=tools, tool_observations=observations,
                                               include_usage_details=True)
    result = runner.run('chat', 'Select the word', instructions='Use the pinned passage.', max_tool_rounds=1,
                        on_output=observe)
    assert result.publication['messages'] == [
        {'role': 'user', 'content': 'Select the word'}, {'role': 'assistant', 'content': 'Selected café.'}]
    assert [output.event.text for output in received
            if output.event_type == 'response.output_text.delta'] == ['Checking notes']
    assert len({output.event.reference.origin for output in received}) == 2
    assert received[-1].event.text == 'Selected café.' and received[-1].event.complete
assert len([event for event in observations.events() if event['phase'] == 'attempted']) == 1
assert json.loads(observations.events()[-1]['result']['output'])['text'] == 'café'
with TurnStore('installed.sqlite') as store:
    turn, = store.recover('chat')
    assert turn['status'] == 'published'
    assert turn['request']['include_usage_details'] is True
    expected_usage = {'input_tokens': 42, 'output_tokens': 8, 'cached_tokens': 4,
                      'total_tokens': 20, 'reasoning_tokens': 3}
    assert result.publication['telemetry']['usage'] == expected_usage
    assert turn['response']['telemetry']['usage'] == expected_usage
    models = [effect for effect in turn['effects'] if effect['tool_call']['type'] == 'model_request']
    for index, (total, reasoning) in enumerate(((12, 3), (8, 0))):
        usage = {'input_tokens': 21, 'output_tokens': 4, 'cached_tokens': 2,
                 'total_tokens': total, 'reasoning_tokens': reasoning}
        assert models[index]['result']['telemetry']['usage'] == usage
        assert turn['response']['rounds'][index]['stream']['telemetry']['usage'] == usage
    assert prepare_conversation_history(store.messages('chat')) == result.publication['messages']
    store.begin_turn('chat', 'observed-unpublished', {'schema': 'plaino.streaming.proposal/1'})
    store.record_attempt('observed-unpublished', 'observed-model', {
        'type': 'model_request', 'call_id': 'model', 'name': 'responses.stream', 'arguments': {}})
    store.record_observation('observed-unpublished', 'observed-model', {
        'schema': 'plaino.streaming.observation/1', 'raw_evidence': ['Terminal retained.']})
class NoStream:
    calls = 0
    def stream(self, payload):
        self.calls += 1
        raise AssertionError('inspection opened a provider request')
client = NoStream()
with TurnStore('installed.sqlite', read_only=True) as store:
    messages, events = store.messages('chat'), store.events('chat')
    inspection = durable.DurableStreamingTurnRunner(client, store)
    page = inspection.recovery_page('chat', limit=1, max_effects=20, max_bytes=100_000)
    assert page['rows'][0]['id'] == 1 and page['rows'][0]['status'] == 'published'
    assert page['upper_id'] == 2 and page['next_after_id'] == 1 and not page['exhausted']
    last = inspection.recovery_page('chat', limit=1, max_effects=1, max_bytes=10_000,
                                    after_id=page['next_after_id'], upper_id=page['upper_id'])
    assert last['exhausted'] and last['next_after_id'] is None and last['upper_id'] == 2
    row, = last['rows']
    assert row['id'] == 2 and row['status'] == 'needs_reconciliation' and row['unknown'] == 'publication'
    assert row['effects'][0]['result']['raw_evidence'] == ['Terminal retained.']
    assert store.messages('chat') == messages and store.events('chat') == events
assert client.calls == 0
print(json.dumps(result.publication['telemetry']))
'''
    first = tool_stream(tool_call(arguments=json.dumps(selection)))
    last = events("wheel-final", "Selected café.")
    first[-1]["response"]["usage"].update(
        total_tokens=12, output_tokens_details={"reasoning_tokens": 3})
    last[-1]["response"]["usage"].update(
        total_tokens=8, output_tokens_details={"reasoning_tokens": 0})
    last[1]["delta"] = "Checking notes"
    with round_provider(first, last) as (base, requests):
        telemetry = json.loads(run(sys.executable, "-I", "-S", "-c", probe, target, base, root))
        assert telemetry["response_count"] == 2
        assert telemetry["tool_calls"] == 1
        assert telemetry["usage"] == {"input_tokens": 42, "output_tokens": 8, "cached_tokens": 4,
                                      "total_tokens": 20, "reasoning_tokens": 3}
        assert len(requests) == 2
        assert requests[1]["previous_response_id"] == "tool-response"
        assert requests[1]["instructions"] == "Use the pinned passage."
        assert requests[1]["tools"] == requests[0]["tools"]
        assert requests[1]["input"][0]["call_id"] == "read-1"
        evidence = json.loads(requests[1]["input"][0]["output"])
        assert evidence["source"]["revision"] == selection["revision"]
        assert (evidence["start"], evidence["end"], evidence["text"]) == (7, 11, "café")
