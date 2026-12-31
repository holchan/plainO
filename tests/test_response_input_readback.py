"""Installed CLI and host, scripted Responses service over real loopback HTTP."""

from contextlib import closing, contextmanager
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys

import pytest

from plaino.event_output import adapt_response_events
from plaino.providers import ProviderCapabilities
from plaino.response_input_readback import compare_response_inputs
from plaino.responses import ResponsesClient
from plaino.session import TurnError, TurnRunner
from plaino.store import TurnStore
from plaino.stream_readback import StreamReadback, inspect_stream_attempt, prepare_stream_reconciliation
from plaino.streaming_store import DurableStreamingTurnError, DurableStreamingTurnRunner
from plaino.streaming_turn import NumberedStreamingTurnLimits
from test_cli import (
    adopt_cli_rule, installed_cli, installed_quote_host, saved_state_snapshot, sse_reply, sse_wire, stream_events,
)
from test_responses import json_reply, provider
from test_session import expected_drafts, prepared_drafts


WINDOW = dict(limit=1, max_effects=3, max_bytes=100_000)
BOUNDS = dict(**WINDOW, max_pages=3, max_items=3, max_input_bytes=4096)
QUESTION = "Which version?"


def message(*parts, role="user"):
    return {"role": role, "content": [{"type": "input_text", "text": text} for text in parts]}


def page(identity, item, more=False):
    return {"object": "list", "first_id": identity, "last_id": identity, "has_more": more,
            "data": [{"id": identity, "type": "message", "status": "completed", **item}]}


def dropped(response_id="r7", first_sequence=None):
    partial = stream_events("Part")[:-1]
    partial[0]["response"]["id"] = response_id
    if first_sequence is not None:
        for number, event in enumerate(partial, first_sequence):
            event["sequence_number"] = number
    return partial


READBACK = """
from dataclasses import asdict
import json
from urllib.parse import quote, urlencode
from urllib.request import ProxyHandler, build_opener
from plaino.providers import ProviderCapabilities, ResponsesProvider
from plaino.response_input_readback import compare_response_inputs
from plaino.responses import ResponsesClient
from plaino.store import TurnStore
from plaino.stream_readback import inspect_stream_attempt

path, endpoint, session, expected_id = sys.argv[1:]
client = ResponsesClient(endpoint, timeout=3)
adapter = ResponsesProvider(client, capabilities=ProviderCapabilities(outcome_inspection=True),
                            inspect=client.retrieve)
window = dict(limit=1, max_effects=3, max_bytes=100_000)

def read_page(response_id, *, after, limit, order):
    assert response_id == expected_id
    url = endpoint + '/responses/' + quote(response_id, safe='') + '/input_items'
    query = dict(limit=limit, order=order)
    if after is not None:
        query['after'] = after
    with build_opener(ProxyHandler({})).open(url + '?' + urlencode(query), timeout=3) as response:
        body = response.read(8193)
        assert len(body) <= 8192 and response.length == 0
        return json.loads(body.decode('utf-8'))

with TurnStore(path, read_only=True) as store:
    turn, = store.recovery_page(session, **window)['rows']
    model, publication, evidence = turn['effects']
    receipt = inspect_stream_attempt(store, adapter, session_id=session, turn_id=turn['turn_id'],
                                     effect_id=model['effect_id'], **window)
    assert receipt.observation == {'id': expected_id, 'status': 'completed', 'output': []}
    report = compare_response_inputs(store, receipt, read_page=read_page, **window,
                                     max_pages=2, max_items=2, max_input_bytes=4096)
    assert (report.effect_id, report.publication_effect_id, report.evidence_effect_id) == tuple(
        effect['effect_id'] for effect in turn['effects'])
"""

HOST = READBACK + """
print(f'Matched {report.item_count} input items for {report.response_id}' if report.matched
      else f'Input mismatch at item {report.first_difference}')
print(json.dumps(asdict(receipt)))
"""

NUMBERED_HOST = READBACK + """
assert report.matched and report.first_difference is None
print(f"{report.response_id}: {report.item_count} input items matched; {turn['status']}")
"""


@contextmanager
def interrupted_chat(installed_cli, tmp_path, lane, pages, expected, rules=None):
    destination, target = installed_cli
    state = tmp_path / (lane + ".sqlite")
    prefix = f"/{lane}/v1/responses"
    replies = iter([sse_reply(sse_wire(dropped())),
                    json_reply({"id": "r7", "status": "completed", "output": []}),
                    *map(json_reply, pages), sse_reply(sse_wire(stream_events("New question only.")))])

    def installed(script, *args):
        bootstrap = f"import sys, runpy; sys.path.insert(0, {str(target)!r})\n"
        return subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-W", "error", "-c", bootstrap + script, *args],
            cwd=destination, env={**os.environ, "CHAT_KEY": "loopback-test-key"}, input=b"",
            capture_output=True, timeout=15, check=False,
        )

    def cli(*args):
        return installed("runpy.run_module('plaino.cli', run_name='__main__')", "--state", state, *args)

    with provider(lambda handler: next(replies)(handler)) as (base, requests):
        endpoint = base + f"/{lane}/v1"
        chat = ["--model", "fixture", "--base-url", endpoint, "--durable-stream", "--api-key-env", "CHAT_KEY"]
        evidence = []
        if rules:
            chat += ["--governing-state", rules, "--project-scope", "catalogue"]
            evidence = ["--evidence-root", tmp_path, "--evidence", "notes.txt:1:5"]
        stopped = cli(*chat, *evidence, QUESTION)
        assert (stopped.returncode, stopped.stdout) == (1, b"Part"), stopped.stderr
        assert b"displayed text is partial" in stopped.stderr
        assert json.loads(requests[0]["body"])["input"] == expected
        before = saved_state_snapshot(state)
        original = state.read_bytes()
        with TurnStore(state, read_only=True) as store:
            turn, = store.recovery_page("chat", **WINDOW)["rows"]
            assert turn["effects"][2]["tool_call"]["arguments"]["observation"]["raw_evidence"] == dropped()
            assert turn["response"] is None and not store.messages("chat")
        result = installed(HOST, state, endpoint, "chat", "r7")
        assert result.returncode == 0 and not result.stderr, result.stderr
        summary, receipt = result.stdout.decode().splitlines()
        print(summary)
        assert state.read_bytes() == original
        client = ResponsesClient(endpoint, timeout=3)
        with TurnStore(state) as store:
            with pytest.raises(TurnError, match="reconciliation"):
                TurnRunner(client, store=store).run("chat", "Blocked")
            with pytest.raises(DurableStreamingTurnError, match="needs_reconciliation"):
                DurableStreamingTurnRunner(client, store).run("chat", "Blocked")
        assert saved_state_snapshot(state) == before
        target_path = prefix + "/r7/input_items?limit=1&order=asc"
        traffic = [("POST", prefix), ("GET", prefix + "/r7"), ("GET", target_path)]
        if rules:
            traffic.append(("GET", target_path + "&after=quote%2F%2B"))
        assert [(request["method"], request["path"]) for request in requests] == traffic
        yield state, StreamReadback(**json.loads(receipt)), summary, cli, chat, requests
        expected_traffic = traffic + ([("POST", prefix)] if rules else [])
        assert [(request["method"], request["path"]) for request in requests] == expected_traffic


NUMBERED_RUN = '''
from plaino.context import Passage, Source
from plaino.context_budget import OptionalEvidence
from plaino.conversation_context import ConversationBinding, prepare_conversation_context
from plaino.governing_state import GoverningStore
from plaino.responses import ResponsesClient
from plaino.store import TurnStore
from plaino.streaming_store import DurableStreamingTurnError, DurableStreamingTurnRunner
from plaino.streaming_turn import NumberedStreamingTurnLimits

path, endpoint, rules, action = sys.argv[1:]
governing = GoverningStore(rules, read_only=True)
authority = governing.load('catalogue')
original = governing.proposal('catalogue', '1').proposal.passage
question = Passage(Source('notes', 'question', '1', 'user'), 0, 8, 'Version?')
prepared = prepare_conversation_context(
    ConversationBinding('catalogue', 'notes', authority.revision), authority=authority,
    current_input=question, selected=(OptionalEvidence(original),), model='fixture',
    max_items=3, max_bytes=512, max_request_bytes=4096,
)
with TurnStore(path) as store:
    if action == 'send':
        store.create_session('notes')
    runner = DurableStreamingTurnRunner(ResponsesClient(endpoint, timeout=3), store,
                                        limits=NumberedStreamingTurnLimits(first_sequence=7))
    try:
        runner.run('notes', question.text, model='fixture', prepared_context=prepared, authority=authority)
    except DurableStreamingTurnError as error:
        if action == 'send':
            assert error.code == 'stream_unknown' and not error.evidence_write_failed
            print(error.turn_id, error.effect_id)
        else:
            assert error.code == 'needs_reconciliation'
    else:
        raise AssertionError('Unexpected publication')
'''


def test_installed_compare_numbered_governed_input_after_reopen(installed_quote_host, tmp_path):
    state, rules = tmp_path / "numbered-input.sqlite", tmp_path / "rules.sqlite"
    adopt_cli_rule(rules, "Use Python 3.13.", source_key="version")
    adopt_cli_rule(rules, "Use Python 3.14.", source_key="version")
    original_rules = rules.read_bytes()
    quote = message('{"kind":"evidence","source":{"scope":"catalogue","key":"version",'
                    '"revision":"1","role":"user"},"start":0,"end":16,"text":"Use Python 3.13."}')
    question = message("Version?")
    prefix = dropped("resp_14", first_sequence=7)
    replies = iter([sse_reply(sse_wire(prefix)), json_reply({"id": "resp_14", "status": "completed", "output": []}),
                    json_reply(page("quote", quote, True)), json_reply(page("question", question))])
    with provider(lambda handler: next(replies)(handler)) as (base, requests):
        endpoint = base + "/v1"
        turn_id, model_id = installed_quote_host(NUMBERED_RUN, state, endpoint, rules, "send").split()
        assert json.loads(requests[0]["body"]) == {
            "model": "fixture", "stream": True, "instructions": "Use Python 3.14.", "input": [quote, question]}
        before = saved_state_snapshot(state)
        with TurnStore(state, read_only=True) as store:
            turn, = store.recovery_page("notes", **WINDOW)["rows"]
            assert turn["turn_id"] == turn_id and turn["response"] is None
            assert turn["request"]["limits"]["first_sequence"] == 7
            assert turn["request"]["context"]["binding"] == {
                "project_scope": "catalogue", "session_scope": "notes", "authority_revision": 2}
            model, publication, diagnostic = turn["effects"]
            assert model["effect_id"] == model_id
            retained = diagnostic["tool_call"]["arguments"]["observation"]["raw_evidence"]
            assert retained == prefix and [event["sequence_number"] for event in retained] == [7, 8]
        summary = installed_quote_host(NUMBERED_HOST, state, endpoint, "notes", "resp_14")
        assert summary == "resp_14: 2 input items matched; needs_reconciliation\n"
        assert saved_state_snapshot(state) == before
        installed_quote_host(NUMBERED_RUN, state, endpoint, rules, "reenter")
        status = installed_quote_host("import runpy; runpy.run_module('plaino.cli', run_name='__main__')",
                                      "--state", state, "--session-id", "notes", "--state-status")
        pending_turn, = json.loads(status)["turns"]
        assert pending_turn["status"] == "needs_reconciliation"
        assert [(row["effect_id"], row["status"]) for row in pending_turn["effects"]] == [
            (model_id, "unknown"), (publication["effect_id"], "unknown"), (diagnostic["effect_id"], "observed")]
        assert saved_state_snapshot(state) == before and rules.read_bytes() == original_rules
        with closing(sqlite3.connect(state)) as database:
            assert database.execute("SELECT count(*) FROM effects WHERE result_json IS NULL").fetchone() == (2,)
            assert database.execute("SELECT json_extract(request_json, '$.context.binding.authority_revision') "
                                    "FROM turns WHERE session_id='notes'").fetchall() == [(2,)]
            assert database.execute("SELECT count(*) FROM messages").fetchone() == (0,)
        assert [(request["method"], request["path"]) for request in requests] == [
            ("POST", "/v1/responses"), ("GET", "/v1/responses/resp_14"),
            ("GET", "/v1/responses/resp_14/input_items?limit=1&order=asc"),
            ("GET", "/v1/responses/resp_14/input_items?limit=1&order=asc&after=quote")]
        print(summary, end="")


def test_read_input_pages_before_cli_reconciliation(installed_cli, tmp_path):
    rules = tmp_path / "rules.sqlite"
    adopt_cli_rule(rules, "Prefer released versions.")
    original = "[v2.\u03b2]"
    (tmp_path / "notes.txt").write_text(original, encoding="utf-8")
    source = {"scope": tmp_path.resolve().as_uri(), "key": "notes.txt",
              "revision": "sha256:" + hashlib.sha256(original.encode()).hexdigest(), "role": "tool"}
    envelope = json.dumps({"kind": "evidence", "source": source, "start": 1, "end": 5, "text": "v2.\u03b2"},
                          ensure_ascii=False, separators=(",", ":"))
    expected = [message(envelope), message(QUESTION)]
    pages = [page("quote/+", expected[0], True), page("prompt", expected[1])]
    with interrupted_chat(installed_cli, tmp_path, "input", pages, expected, rules) as chat_case:
        state, receipt, summary, cli, chat, requests = chat_case
        assert summary == "Matched 2 input items for r7"
        before = saved_state_snapshot(state)
        with TurnStore(state, read_only=True) as store:
            turn, = store.recovery_page("chat", **WINDOW)["rows"]
            draft = prepare_stream_reconciliation(store, receipt, readback_id="lookup-7", actor="operator",
                                                  decision="allow_new_turn", **WINDOW)
        assert saved_state_snapshot(state) == before
        assert draft == {"session_id": "chat", "turn_id": receipt.turn_id,
                         "effect_ids": [receipt.effect_id, turn["effects"][1]["effect_id"]],
                         "provider": {"response_id": "r7", "status": "completed", "readback_id": "lookup-7"},
                         "publication": {"status": "not_published"},
                         "authority": {"actor": "operator", "decision": "allow_new_turn"}}
        path = tmp_path / "reviewed.json"
        path.write_text(json.dumps(draft), encoding="utf-8")
        settled = cli("--reconcile-turn", receipt.turn_id, "--reconciliation", path)
        assert settled.returncode == 0 and not settled.stderr, settled.stderr
        assert json.loads(settled.stdout)["turns"][0]["status"] == "reconciled"
        assert len(requests) == 4 and not saved_state_snapshot(state)[1]["messages"]
        fresh = cli(*chat, "What changed?")
        assert fresh.returncode == 0 and not fresh.stderr, fresh.stderr
        assert fresh.stdout.decode().splitlines() == ["New question only."]
        print(fresh.stdout.decode().strip())
        assert json.loads(requests[-1]["body"])["input"] == [message("What changed?")]
        with closing(sqlite3.connect(state)) as database:
            assert database.execute("SELECT count(*) FROM turns WHERE response_json IS NOT NULL").fetchone() == (1,)
            assert database.execute("SELECT response_json FROM turns WHERE turn_id=?", (receipt.turn_id,)).fetchone() == (None,)


def test_same_id_wrong_input_stays_fenced(installed_cli, tmp_path):
    pages = [page("question", message("Another question"))]
    expected = [{"role": "user", "content": QUESTION}]
    with interrupted_chat(installed_cli, tmp_path, "mismatch", pages, expected) as chat_case:
        state, receipt, summary, *_ = chat_case
        assert receipt.response_id == "r7" and summary == "Input mismatch at item 0"
        with closing(sqlite3.connect(state)) as database:
            assert database.execute("SELECT count(*) FROM effects WHERE result_json IS NULL").fetchone() == (2,)


def test_isolated_first_turn_input_comparison_control(installed_cli, tmp_path):
    with interrupted_chat(installed_cli, tmp_path, "control", [page("question", message(QUESTION))],
                          [{"role": "user", "content": QUESTION}]) as chat_case:
        assert chat_case[2] == "Matched 1 input items for r7"


SELECTED_HOST = r'''
import json
from urllib.parse import urlencode
from urllib.request import ProxyHandler, build_opener
from plaino.providers import ProviderCapabilities, ResponsesProvider
from plaino.response_input_readback import compare_response_inputs
from plaino.responses import ResponsesClient
from plaino.session import TurnError, TurnRunner
from plaino.store import TurnStore
from plaino.stream_readback import inspect_stream_attempt
from plaino.streaming_store import DurableStreamingTurnError, DurableStreamingTurnRunner

path, endpoint, conflict = sys.argv[1:]
client = ResponsesClient(endpoint, timeout=3)
adapter = ResponsesProvider(client, capabilities=ProviderCapabilities(streaming=True, outcome_inspection=True),
                            inspect=client.retrieve)
window = dict(limit=1, max_effects=3, max_bytes=100_000, after_id=1)

def read_page(response_id, *, after, limit, order):
    assert (response_id, after, limit, order) == ('current', None, 1, 'asc')
    url = endpoint + '/responses/current/input_items?' + urlencode(dict(limit=limit, order=order))
    with build_opener(ProxyHandler({})).open(url, timeout=3) as response:
        body = response.read(4097)
        assert len(body) <= 4096 and response.length == 0
        return json.loads(body.decode('utf-8'))

with TurnStore(path, read_only=True) as store:
    turn, = store.recovery_page('chat', **window)['rows']
    assert turn['status'] == 'needs_reconciliation'
    model, publication, evidence = turn['effects']
    assert [effect['status'] for effect in turn['effects']] == ['unknown', 'unknown', 'observed']
    assert turn['request']['request']['input'] == [
        {'role': 'user', 'content': [{'type': 'input_text', 'text': 'Which version?'}]}]
    assert turn['request']['context']['binding'] == {
        'project_scope': 'catalogue', 'session_scope': 'chat', 'authority_revision': 2}
    receipt = inspect_stream_attempt(store, adapter, session_id='chat', turn_id=turn['turn_id'],
                                     effect_id=model['effect_id'], **window)
    assert receipt.observation == {'id': 'current', 'status': 'completed', 'output': []}
    try:
        report = compare_response_inputs(store, receipt, read_page=read_page, **window,
                                         max_pages=2, max_items=2, max_input_bytes=4096)
    except ValueError as error:
        assert conflict == 'True' and str(error) == 'Missing or conflicting stream proposal event', error
        print('Selected proposal mismatch; current remains needs_reconciliation')
    else:
        assert conflict == 'False' and report.matched and report.item_count == 1
        assert (report.effect_id, report.publication_effect_id, report.evidence_effect_id) == tuple(
            effect['effect_id'] for effect in turn['effects'])
        print('Matched 1 input item for current within 100000 bytes; needs_reconciliation')
    print(json.dumps([[effect['effect_id'], effect['call_id']] for effect in turn['effects']]))

with TurnStore(path) as store:
    for selected in (client, adapter):
        try:
            TurnRunner(selected, store=store).run('chat', 'Blocked')
        except TurnError as error:
            assert 'reconciliation' in str(error)
        else:
            raise AssertionError('Direct runner bypassed pending effects')
        try:
            DurableStreamingTurnRunner(selected, store).run('chat', 'Blocked')
        except DurableStreamingTurnError as error:
            assert 'needs_reconciliation' in str(error)
        else:
            raise AssertionError('Stream runner bypassed pending effects')
'''


def selected_chat_after_settled_prefix(installed_cli, tmp_path, *, conflict):
    destination, target = installed_cli
    root = Path(__file__).resolve().parents[1]
    assert not destination.resolve().is_relative_to(root) and not tmp_path.resolve().is_relative_to(root)
    lane = "conflict" if conflict else "late"
    state, rules = tmp_path / (lane + ".sqlite"), tmp_path / "rules.sqlite"
    prefix = f"/{lane}/v1/responses"
    large = stream_events("x" * 20_000, status="incomplete")
    partial = stream_events("Part")[:-1]
    partial[0]["response"]["id"] = "current"
    replies = iter([sse_reply(sse_wire(large)), sse_reply(sse_wire(partial)),
                    json_reply({"id": "current", "status": "completed", "output": []}),
                    json_reply(page("question", message(QUESTION)))])

    def installed(script, *args):
        bootstrap = (f"import sys, runpy; from pathlib import Path; sys.path.insert(0, {str(target)!r})\n"
                     f"import plaino; assert Path(plaino.__file__).resolve().parent == Path({str(target / 'plaino')!r})\n")
        return subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-W", "error", "-c", bootstrap + script, *map(str, args)],
            cwd=tmp_path, env={**os.environ, "PYTHONIOENCODING": "utf-8"}, input=b"",
            capture_output=True, timeout=20, check=False,
        )

    def cli(*args):
        return installed("runpy.run_module('plaino.cli', run_name='__main__')", "--state", state, *args)

    adopt_cli_rule(rules, "Use Python 3.13.")
    with provider(lambda handler: next(replies)(handler)) as (base, requests):
        endpoint = base + f"/{lane}/v1"
        options = ["--anonymous", "--model", "fixture", "--base-url", endpoint, "--timeout", "3",
                   "--durable-stream", "--governing-state", rules, "--project-scope", "catalogue"]
        first = cli(*options, QUESTION)
        assert (first.returncode, first.stdout) == (1, b"x" * 20_000), first.stderr
        assert b"displayed text is partial" in first.stderr
        with TurnStore(state, read_only=True) as store:
            earlier, = store.recover("chat")
            terminal = earlier["effects"][2]["tool_call"]["arguments"]["observation"]["raw_evidence"][-1]
            assert terminal == large[-1] and terminal["response"]["status"] == "incomplete"
        decision = dict(session_id="chat", turn_id=earlier["turn_id"],
                        effect_ids=[effect["effect_id"] for effect in earlier["effects"][:2]],
                        provider=dict(response_id=terminal["response"]["id"], status="incomplete",
                                      readback_id="retained-terminal-1"),
                        publication=dict(status="not_published"),
                        authority=dict(actor="operator", decision="allow_new_turn"))
        reconciliation = tmp_path / "reviewed.json"
        reconciliation.write_text(json.dumps(decision), encoding="utf-8")
        settled = cli("--reconcile-turn", earlier["turn_id"], "--reconciliation", reconciliation)
        assert settled.returncode == 0 and not settled.stderr, settled.stderr
        assert json.loads(settled.stdout)["turns"][0]["status"] == "reconciled"
        adopt_cli_rule(rules, "Use Python 3.14.")
        stopped = cli(*options, QUESTION)
        assert (stopped.returncode, stopped.stdout) == (1, b"Part"), stopped.stderr
        assert b"displayed text is partial" in stopped.stderr
        payloads = [json.loads(request["body"]) for request in requests]
        assert [payload["instructions"] for payload in payloads] == ["Use Python 3.13.", "Use Python 3.14."]
        assert payloads[1]["input"] == [message(QUESTION)]
        with TurnStore(state, read_only=True) as store:
            turn, = store.recovery_page("chat", **WINDOW, after_id=1)["rows"]
        with closing(sqlite3.connect(state)) as database, database:
            retained = database.execute("SELECT request_json FROM turns WHERE turn_id=?", (turn["turn_id"],)).fetchone()[0]
            assert json.loads(retained)["context"]["binding"]["authority_revision"] == 2
            envelopes = [{"id": identity, "turn_id": tid, "effect_id": eid, "type": kind, "data": json.loads(data)}
                         for identity, tid, eid, kind, data in database.execute(
                             "SELECT event_id,turn_id,effect_id,kind,payload_json FROM events WHERE session_id='chat'")]
            compact_size = lambda value: len(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode())
            assert sum(compact_size(event) for event in envelopes if event["turn_id"] != turn["turn_id"]) > 100_000
            assert compact_size(turn) < 100_000
            assert sum(compact_size(event) for event in envelopes if event["turn_id"] == turn["turn_id"]) < 100_000
            if conflict:
                database.execute("UPDATE events SET payload_json=json_set(payload_json,'$.request.input[0].content[0].text',?) "
                                 "WHERE turn_id=? AND kind='proposal'", ("Another question", turn["turn_id"]))
                assert database.execute("SELECT request_json FROM turns WHERE turn_id=?", (turn["turn_id"],)).fetchone()[0] == retained
        original = state.read_bytes(), saved_state_snapshot(state)
        compared = installed(SELECTED_HOST, state, endpoint, conflict)
        assert compared.returncode == 0 and not compared.stderr, compared.stderr
        summary, identities = compared.stdout.decode().splitlines()
        assert json.loads(identities) == [[effect["effect_id"], effect["call_id"]] for effect in turn["effects"]]
        print(summary)
        assert (state.read_bytes(), saved_state_snapshot(state)) == original
        refused = cli(*options, "Blocked after comparison")
        assert refused.returncode == 1 and refused.stdout == b""
        assert b"retained outcomes require inspection" in refused.stderr
        assert (state.read_bytes(), saved_state_snapshot(state)) == original
        with closing(sqlite3.connect(state)) as database:
            assert database.execute("SELECT count(*) FROM effects WHERE result_json IS NULL").fetchone() == (2,)
            assert database.execute("SELECT count(*) FROM messages").fetchone() == (0,)
            assert database.execute("SELECT count(*) FROM turns WHERE response_json IS NOT NULL").fetchone() == (0,)
        expected = [("POST", prefix), ("POST", prefix), ("GET", prefix + "/current")]
        if not conflict:
            expected += [("GET", prefix + "/current/input_items?limit=1&order=asc")]
        assert [(request["method"], request["path"]) for request in requests] == expected


def test_installed_compare_selected_turn_after_large_settled_prefix(installed_cli, tmp_path):
    selected_chat_after_settled_prefix(installed_cli, tmp_path, conflict=False)


def test_installed_selected_proposal_conflict_refuses_input_lookup(installed_cli, tmp_path):
    selected_chat_after_settled_prefix(installed_cli, tmp_path, conflict=True)


class InterruptedProvider:
    capabilities = ProviderCapabilities(outcome_inspection=True)

    def __init__(self, first_sequence=None):
        self.first_sequence = first_sequence

    def stream(self, payload):
        yield from dropped(first_sequence=self.first_sequence)

    def inspect_response(self, response_id):
        return {"id": response_id, "status": "completed", "output": []}


@pytest.fixture
def pending(tmp_path, request):
    path = tmp_path / "pending.sqlite"
    first_sequence = getattr(request, "param", None)
    service = InterruptedProvider(first_sequence)
    limits = None if first_sequence is None else NumberedStreamingTurnLimits(first_sequence)
    with TurnStore(path) as store:
        store.create_session("support")
        prepared, authority = prepared_drafts()
        with pytest.raises(DurableStreamingTurnError, match="stream_unknown") as caught:
            DurableStreamingTurnRunner(service, store, limits=limits).run(
                "support", "Where do drafts go?", model="example-model",
                prepared_context=prepared, authority=authority,
            )
        receipt = inspect_stream_attempt(store, service, session_id="support", turn_id=caught.value.turn_id,
                                         effect_id=caught.value.effect_id, **WINDOW)
        yield store, receipt, path


def inputs():
    items = expected_drafts()["input"]
    return [page(str(index), item, index + 1 < len(items)) for index, item in enumerate(items)]


def test_plain_history_on_one_page_preserves_unicode_and_order(tmp_path):
    service = InterruptedProvider()
    with TurnStore(tmp_path / "history.sqlite") as store:
        store.create_session("chat")
        store.append_user_message("chat", "Caf\u00e9")
        with pytest.raises(DurableStreamingTurnError) as caught:
            DurableStreamingTurnRunner(service, store).run("chat", QUESTION)
        receipt = inspect_stream_attempt(store, service, session_id="chat", turn_id=caught.value.turn_id,
                                         effect_id=caught.value.effect_id, **WINDOW)
        items = [{"id": "z", **message("Caf\u00e9")}, {"id": "a", **message(QUESTION)}]
        history = {"object": "list", "first_id": "z", "last_id": "a", "data": items, "has_more": False}

        def check():
            return compare_response_inputs(store, receipt, read_page=lambda *args, **kwargs: history,
                                           **{**BOUNDS, "limit": 2})

        assert check().matched
        items[0].update(message("Cafe\u0301"))
        assert check().first_difference == 0
        items.reverse()
        with pytest.raises(ValueError, match="cursors"):
            check()


def compare(pending, pages, **overrides):
    store, receipt, _ = pending
    unread = iter(pages)
    bounds = {**BOUNDS, "max_items": 6, "max_pages": 6, **overrides}
    return compare_response_inputs(store, receipt, read_page=lambda *args, **kwargs: next(unread), **bounds)


@pytest.mark.parametrize("pending", [None, 0], indirect=True)
def test_literal_quote_history_parts_and_missing_or_extra_items(pending):
    pages = inputs()
    pages[3]["data"][0]["content"] = "Private."
    report = compare(pending, pages)
    assert report.matched and report.item_count == 5 and report.first_difference is None
    pages[0]["data"][0]["content"][0]["text"] = pages[0]["data"][0]["content"][0]["text"].replace(
        "Publish drafts.", "Publish drafts!")
    assert report.matched and "Publish" not in repr(report)
    changed = compare(pending, pages)
    assert changed.response_id == report.response_id == "r7"
    assert not changed.matched and changed.first_difference == 0 and "Publish" not in repr(changed)
    pages[3]["data"][0]["role"] = "user"
    assert compare(pending, pages).first_difference == 0
    pages[0] = inputs()[0]
    assert compare(pending, pages).first_difference == 3
    pages[3] = page("3", message("Pri", "vate.", role="assistant"), True)
    assert compare(pending, pages).first_difference == 3
    pages = inputs()
    pages[-2]["has_more"] = False
    assert compare(pending, pages[:-1]).first_difference == 4
    pages = inputs()
    pages[-1]["has_more"] = True
    assert compare(pending, pages + [page("extra", message("extra"))]).first_difference == 5
    empty = {"object": "list", "first_id": None, "last_id": None, "data": [], "has_more": False}
    assert compare(pending, [empty]).first_difference == 0


@pytest.mark.parametrize("pending", [None, 0], indirect=True)
def test_complete_aggregate_utf8_budget_even_after_difference(pending):
    pages = inputs()
    pages[0] = page("0", message("\u03b2\n"), True)
    size = sum(len(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()) for value in pages)
    assert compare(pending, pages, max_input_bytes=size).first_difference == 0
    with pytest.raises(ValueError, match="max_input_bytes"):
        compare(pending, pages, max_input_bytes=size - 1)
    with pytest.raises(ValueError, match="budget"):
        compare(pending, pages[:1], max_pages=1)
    with pytest.raises(ValueError, match="max_items"):
        compare(pending, [], max_items=4)
    pages[-1]["has_more"] = True
    with pytest.raises(ValueError, match="budget"):
        compare(pending, pages, max_items=5)
    with pytest.raises(ValueError, match="Repeated"):
        compare(pending, [pages[0], pages[0]])


def change_numbered_prefix(pending, sequence):
    store, receipt, path = pending
    turn, = store.recovery_page("support", **WINDOW)["rows"]
    call = turn["effects"][2]["tool_call"]
    observation = call["arguments"]["observation"]
    raw = observation["raw_evidence"]
    if sequence is None:
        del raw[1]["sequence_number"]
    else:
        raw[1]["sequence_number"] = sequence
    outputs = adapt_response_events(raw, response_id=receipt.response_id, turn=receipt.turn_id, origin=receipt.effect_id)
    observation["output_events"] = [asdict(output) for output in outputs]
    with closing(sqlite3.connect(path)) as database, database:
        values = (json.dumps(call), receipt.evidence_effect_id)
        database.execute("UPDATE effects SET tool_call_json=? WHERE effect_id=?", values)
        database.execute("UPDATE events SET payload_json=? WHERE effect_id=? AND kind='attempt'", values)


@pytest.mark.parametrize("pending", [7], indirect=True)
@pytest.mark.parametrize("sequence", [9, 7, None], ids=["gap", "duplicate", "missing"])
def test_reject_inconsistent_numbering_before_input_read(pending, sequence):
    change_numbered_prefix(pending, sequence)
    with pytest.raises(ValueError, match="Invalid retained stream evidence"):
        compare(pending, [])


@pytest.mark.parametrize("pending", [0], indirect=True)
@pytest.mark.parametrize("first_sequence", [False, -1, 1])
def test_reject_invalid_or_misaligned_saved_sequence_policy(pending, first_sequence):
    store, receipt, path = pending
    turn, = store.recovery_page("support", **WINDOW)["rows"]
    proposal = turn["request"]
    proposal["limits"]["first_sequence"] = first_sequence
    with closing(sqlite3.connect(path)) as database, database:
        values = (json.dumps(proposal), receipt.turn_id)
        database.execute("UPDATE turns SET request_json=? WHERE turn_id=?", values)
        database.execute("UPDATE events SET payload_json=? WHERE turn_id=? AND kind='proposal'", values)
    with pytest.raises(ValueError, match="Invalid retained stream evidence"):
        compare(pending, [])


@pytest.mark.parametrize("pending", [7], indirect=True)
def test_revalidate_numbering_after_last_input_page(pending):
    read = []

    def pages():
        for item_page in inputs():
            read.append(item_page["last_id"])
            if not item_page["has_more"]:
                change_numbered_prefix(pending, 9)
            yield item_page

    with pytest.raises(ValueError, match="Invalid retained stream evidence"):
        compare(pending, pages())
    assert read == ["0", "1", "2", "3", "4"]


def test_reject_inconsistent_envelopes_and_deferred_returns(pending):
    first = inputs()[0]
    for change in ({"first_id": "wrong"}, {"last_id": "wrong"}, {"has_more": 1}, {"order": "desc"},
                   {"data": [], "first_id": None, "last_id": None}, {"response_id": "other"},
                   {"data": first["data"] * 2}):
        with pytest.raises(ValueError):
            compare(pending, [{**first, **change}])
    for change in ({"type": "function_call"}, {"status": "incomplete"}, {"role": "tool"},
                   {"content": [{"type": "input_image", "text": "private"}]},
                   {"content": "private\ud800"}, {"name": "other"}):
        with pytest.raises(ValueError) as error:
            compare(pending, [page("0", {**message("private"), **change})])
        assert "private" not in str(error.value)

    async def deferred():
        pytest.fail("deferred result was executed")

    with pytest.raises(TypeError, match="synchronous"):
        compare(pending, [deferred()])


def test_recheck_pending_state_and_reject_stale_readback_before_reader(pending):
    store, receipt, _ = pending
    reads = []

    def settle_during_read(response_id, **options):
        reads.append(response_id)
        store.record_observation(receipt.turn_id, receipt.effect_id, {"settled": True})
        return page("1", message("different"))

    for change in ({"call_id": "other"}, {"evidence_call_id": "other"}, {"evidence_effect_id": "other"},
                   {"response_id": "other"}, {"observation": {"id": "other"}}, {"local_status": "observed"}):
        with pytest.raises(ValueError):
            compare_response_inputs(store, replace(receipt, **change), read_page=settle_during_read,
                                    **{**BOUNDS, "max_items": 5})
    assert not reads
    with pytest.raises(ValueError, match="unknown model_request"):
        compare_response_inputs(store, receipt, read_page=settle_during_read, **{**BOUNDS, "max_items": 5})
    assert reads == ["r7"]
    with pytest.raises(ValueError, match="unknown model_request"):
        compare(pending, [])


@pytest.mark.parametrize("damage", ["missing", "duplicate", "conflicting", "over_budget", "attempt_budget"])
def test_selected_proposal_or_attempt_rejects_before_input_reader(pending, damage):
    store, receipt, path = pending
    with closing(sqlite3.connect(path)) as database, database:
        if damage == "missing":
            database.execute("DELETE FROM events WHERE turn_id=? AND kind='proposal'", (receipt.turn_id,))
        elif damage == "duplicate":
            database.execute("INSERT INTO events(session_id,turn_id,kind,payload_json) "
                             "SELECT session_id,turn_id,kind,payload_json FROM events WHERE turn_id=? AND kind='proposal'",
                             (receipt.turn_id,))
        elif damage != "attempt_budget":
            value = "x" * 100_000 if damage == "over_budget" else "different"
            database.execute("UPDATE events SET payload_json=json_set(payload_json,'$.context.binding.project_scope',?) "
                             "WHERE turn_id=? AND kind='proposal'", (value, receipt.turn_id))
    with pytest.raises(ValueError):
        compare_response_inputs(store, receipt, read_page=lambda *args, **kwargs: pytest.fail("unexpected read"),
                                **{**BOUNDS, "max_items": 5, **({"max_bytes": 1} if damage == "attempt_budget" else {})})


def test_selected_proposal_mutation_during_input_read_rejects_return(pending):
    store, receipt, path = pending
    reads = []

    def mutate_during_read(response_id, **options):
        reads.append(response_id)
        with closing(sqlite3.connect(path)) as database, database:
            database.execute("UPDATE events SET payload_json=json_set(payload_json,'$.context.binding.project_scope',?) "
                             "WHERE turn_id=? AND kind='proposal'", ("different", receipt.turn_id))
        return page("question", message("different"))

    with pytest.raises(ValueError, match="Missing or conflicting stream proposal event"):
        compare_response_inputs(store, receipt, read_page=mutate_during_read, **{**BOUNDS, "max_items": 5})
    assert reads == ["r7"]
    assert [effect["status"] for effect in store.recover("support")[0]["effects"]] == ["unknown", "unknown", "observed"]


@pytest.mark.parametrize("field,value", [
    ("request.input", [message("different")]), ("context.request.input", [message("different")]),
    ("publication", "foreign"), ("request.tools", []), ("shifted_range", 99),
    ("limits.max_events", -1), ("context.binding.authority_revision", False),
    ("context.origins[#-1]", "recent"), ("context.provenance[#-1].source.scope", "foreign"),
    ("context.provenance[1]", None), ("context.provenance[1].source.role", "user"),
    ("context.provenance[2].request_path[1]", 0), ("context.provenance[4].source.role", "user"),
    ("context.provenance[0].source.scope", "foreign"), ("output_events[0].response_id", "other"),
    ("output_events[1].event.reference.origin", "foreign"), ("output_events[0].event.reference.turn", "other"),
    ("raw_evidence[1].response", "bad"), ("output_events[1].event", []),
])
def test_contradictory_stream_or_provenance_rejected_before_read(pending, field, value):
    store, receipt, path = pending
    with closing(sqlite3.connect(path)) as database, database:
        if field.startswith(("output_events", "raw_evidence")):
            database.execute("UPDATE effects SET tool_call_json=json_set(tool_call_json,?,json(?)) WHERE effect_id=?",
                             ("$.arguments.observation." + field, json.dumps(value), receipt.evidence_effect_id))
        elif field == "publication":
            database.execute("UPDATE effects SET tool_call_json=json_set(tool_call_json,'$.arguments.model_effect_id',?) "
                             "WHERE call_id=?", (value, receipt.turn_id + ":publication"))
        elif field == "shifted_range":
            database.execute("UPDATE turns SET request_json=json_set(request_json,"
                             "'$.context.provenance[0].start',?,'$.context.provenance[0].end',?)", (value, value + 20))
        elif value is None:
            database.execute("UPDATE turns SET request_json=json_remove(request_json,?)", ("$." + field,))
        else:
            if field == "request.tools":
                database.execute("UPDATE effects SET tool_call_json=json_set(tool_call_json,'$.arguments.tools',json('[]')) "
                                 "WHERE effect_id=?", (receipt.effect_id,))
            database.execute("UPDATE turns SET request_json=json_set(request_json,?,json(?))",
                             ("$." + field, json.dumps(value)))
    with pytest.raises(ValueError):
        compare_response_inputs(store, receipt, read_page=lambda *args, **kwargs: pytest.fail("unexpected read"),
                                **{**BOUNDS, "max_items": 5})
