"""Host-side quote fitting through installed CLI, HTTP and reopened journals."""

from contextlib import closing
from dataclasses import asdict, dataclass, replace
import json
import os
import sqlite3
import subprocess
import sys

import pytest

from plaino.context import Passage, Source
from plaino.context_budget import OptionalEvidence
from plaino.conversation_context import ConversationBinding, prepare_conversation_context
from plaino.governing_state import GoverningStore
from plaino.submission_budget import (
    DirectSubmissionBudget, StreamingSubmissionBudget, fit_conversation_context,
)
from plaino.streaming_turn import StreamingTurnLimits
from test_cli import (
    KEY, adopt_cli_rule, completed, installed_cli, installed_quote_host, provider, saved_state_snapshot,
    sse_reply, sse_wire, stream_events,
)
from test_cli_reentry import terminal


def passage(scope, key, text, role="document"):
    return Passage(Source(scope, key, "r1", role), 0, len(text), text)


@pytest.fixture
def inputs(tmp_path):
    rules = tmp_path / "rules.sqlite"
    adopt_cli_rule(rules, "Use Python 3.13.")
    adopt_cli_rule(rules, "Use Python 3.14.")
    authority = GoverningStore(rules).load("catalogue")
    return dict(
        binding=ConversationBinding("catalogue", "chat", 2), authority=authority,
        model="fixture-model", current_input=passage("chat", "ask", "Which version?", "user"),
        recent=(passage("chat", "0", "First?", "user"), passage("chat", "1", "Saved.", "assistant")),
        selected=(OptionalEvidence(passage("archive", "long", "\u754c" * 400), 10),
                  OptionalEvidence(passage("archive", "ci", "3.13"), 1)),
        max_items=8, max_bytes=4096, max_request_bytes=4096,
    )


def keys(result):
    return [item.passage.source.key for item, origin in
            zip(result.prepared.plan.items, result.prepared.origins) if origin == "selected"]


def test_priority_fit_reserves_required_and_reports_occurrences(inputs):
    direct = fit_conversation_context(**inputs, budget=DirectSubmissionBudget(2288))
    stream = fit_conversation_context(**inputs, budget=StreamingSubmissionBudget(4571))
    assert keys(direct) == ["ci"] and keys(stream) == ["long"]
    assert asdict(direct.charges) == dict(submission_chars=1733, request_chars=495, proposal_chars=2288)
    assert (direct.omitted[0].index, direct.omitted[0].reason) == (0, "submission_char_limit")
    assert (stream.omitted[0].index, stream.omitted[0].reason) == (1, "submission_char_limit")
    assert direct.omitted[0].charges.proposal_chars > 2288
    assert stream.omitted[0].charges.submission_chars == 4572
    for result in (direct, stream):
        assert result.prepared.origins == ("governing", "selected", "recent", "recent", "current_input")
        assert result.prepared.plan.items[0].passage.source.scope == "catalogue"
        assert result.prepared.request.payload["instructions"] == "Use Python 3.14."


def test_exact_proposal_and_stream_submission_boundaries(inputs):
    short = {**inputs, "selected": inputs["selected"][1:]}
    assert keys(fit_conversation_context(**short, budget=DirectSubmissionBudget(2288))) == ["ci"]
    assert keys(fit_conversation_context(**short, budget=DirectSubmissionBudget(2287))) == []
    full = fit_conversation_context(**inputs, budget=StreamingSubmissionBudget())
    exact = fit_conversation_context(**inputs, budget=StreamingSubmissionBudget(4572))
    assert keys(exact) == ["long", "ci"]
    assert exact.charges == full.charges
    for details in (False, True):
        budget = StreamingSubmissionBudget(limits=StreamingTurnLimits(max_events=23),
                                           include_usage_details=details)
        measured = fit_conversation_context(**short, budget=budget)
        exact = replace(budget, max_stored_chars=measured.charges.proposal_chars)
        assert keys(fit_conversation_context(**short, budget=exact)) == ["ci"]
        less = fit_conversation_context(**short, budget=replace(exact, max_stored_chars=exact.max_stored_chars - 1))
        assert keys(less) == [] and less.omitted[0].reason == "proposal_char_limit"


def test_stable_order_duplicates_groups_and_preparation_bounds(inputs):
    low, high = inputs["selected"][1], inputs["selected"][0]
    options = {**inputs, "selected": (low, high, low), "max_items": 6}
    result = fit_conversation_context(**options, budget=DirectSubmissionBudget())
    assert keys(result) == ["ci", "long"]
    assert [(item.index, item.reason) for item in result.omitted] == [(2, "item_limit")]
    grouped = (replace(low, group="pair"), replace(low, group="pair"), high)
    result = fit_conversation_context(**{**options, "selected": grouped}, budget=DirectSubmissionBudget())
    assert keys(result) == ["long"]
    assert [(item.index, item.reason) for item in result.omitted] == [(0, "item_limit"), (1, "item_limit")]
    for bounds, reason in (({"max_bytes": 60}, "byte_limit"),
                           ({"max_request_bytes": 600}, "request_byte_limit"),
                           ({"max_tokens": 60, "tokenizer": len}, "token_limit")):
        result = fit_conversation_context(**{**inputs, **bounds}, budget=DirectSubmissionBudget())
        assert keys(result) == ["ci"] and result.omitted[0].reason == reason
    effects = (passage("catalogue", "effect", "Already applied."),)
    result = fit_conversation_context(**inputs, required_effects=iter(effects), budget=DirectSubmissionBudget())
    assert [item.passage for item, origin in zip(result.prepared.plan.items, result.prepared.origins)
            if origin == "required_effect"] == list(effects)


def test_capture_literal_source_once_across_choices_and_keep_required_effect(inputs):
    class DisplayText(str):
        def __str__(self):
            raise AssertionError("display text is not provenance")

    class Panel:
        def __deepcopy__(self, memo):
            raise AssertionError("host state is not evidence")

    reads = []

    @dataclass(frozen=True)
    class Annotated(Source):
        panel: Panel

        def __getattribute__(self, name):
            if name in ("scope", "key", "revision", "role"):
                reads.append(name)
            return super().__getattribute__(name)

    labels = ("Archive", "CI", "R1", "User")
    source = Annotated(*map(DisplayText, labels), Panel())
    first = OptionalEvidence(Passage(source, 11, 15, "3.13"), 7, group="pair")
    other = OptionalEvidence(passage("archive", "next", "Next"), 1)
    last = OptionalEvidence(passage("archive", "last", "Last"), 7, group="pair")
    effect = passage("catalogue", "effect", "Already applied.")
    options = {**inputs, "selected": (first, other, last), "required_effects": (effect,)}
    reads.clear()
    result = fit_conversation_context(**options, budget=DirectSubmissionBudget())
    assert sorted(reads) == ["key", "revision", "role", "scope"]
    assert keys(result) == ["CI", "next", "last"]
    quote = result.prepared.plan.items[1].passage
    assert quote == Passage(Source(*labels), 11, 15, "3.13")
    assert all(type(value) is str for value in asdict(quote.source).values())
    limited = fit_conversation_context(**{**options, "max_items": 7}, budget=DirectSubmissionBudget())
    assert keys(limited) == ["CI", "last"] and limited.omitted[0].evidence is other
    short = fit_conversation_context(**options, budget=DirectSubmissionBudget(limited.charges.proposal_chars - 1))
    assert [(item.index, item.reason) for item in short.omitted] == [
        (0, "proposal_char_limit"), (2, "proposal_char_limit")]
    assert short.omitted[0].evidence is first
    assert short.prepared.request.payload["instructions"] == "Use Python 3.14."
    assert short.prepared.plan.items[short.prepared.origins.index("required_effect")].passage == effect


def test_malformed_host_source_is_not_an_omission(inputs):
    class Unchecked(Source):
        def __post_init__(self):
            pass

    for role in (None, " ", "\ud800"):
        quote = Passage(Unchecked("archive", "ci", "r1", role), 11, 15, "3.13")
        with pytest.raises(ValueError):
            fit_conversation_context(**{**inputs, "selected": (OptionalEvidence(quote),), "max_items": 4},
                                     budget=DirectSubmissionBudget())


def test_invalid_required_and_optional_inputs_do_not_become_omissions(inputs):
    for changes, error in (
        ({"binding": ConversationBinding("catalogue", "chat", 1)}, ValueError),
        ({"max_bytes": 1}, ValueError), ({"max_candidates": 1}, ValueError),
        ({"selected": iter(inputs["selected"])}, TypeError),
        ({"selected": (object(),)}, TypeError),
        ({"max_candidates": True}, ValueError),
        ({"recent": (inputs["current_input"],)}, ValueError),
        ({"selected": (OptionalEvidence(passage("archive", "bad", "\ud800")),), "max_items": 4}, ValueError),
    ):
        with pytest.raises(error):
            fit_conversation_context(**{**inputs, **changes}, budget=DirectSubmissionBudget())
    with pytest.raises(ValueError, match="required context"):
        fit_conversation_context(**inputs, budget=DirectSubmissionBudget(1))
    with pytest.raises(ValueError, match="equal priorities"):
        fit_conversation_context(**{**inputs, "selected": tuple(replace(item, group="same")
                                 for item in inputs["selected"])}, budget=DirectSubmissionBudget())


@pytest.mark.parametrize("details", [False, True])
def test_exact_stream_proposal_fit_does_not_reserve_output(inputs, provider, tmp_path, details):
    from plaino.responses import ResponsesClient
    from plaino.store import TurnStore
    from plaino.streaming_store import DurableStreamingTurnError, DurableStreamingTurnRunner

    path = tmp_path / "limits.sqlite"
    limits = StreamingTurnLimits(max_events=17, max_output_chars=256)
    budget = StreamingSubmissionBudget(limits=limits, include_usage_details=details)
    options = {**inputs, "selected": inputs["selected"][1:]}
    fitted = fit_conversation_context(**options, budget=budget)
    provider[2].append(sse_reply(sse_wire(stream_events("Use 3.14."))))
    with TurnStore(path) as store:
        store.create_session("chat")
        with pytest.raises(DurableStreamingTurnError, match="stream_unknown") as stopped:
            DurableStreamingTurnRunner(ResponsesClient(provider[0], timeout=5), store, limits=limits,
                max_stored_chars=fitted.charges.proposal_chars, include_usage_details=details).run(
                    "chat", "Which version?", model="fixture-model", prepared_context=fitted.prepared,
                    authority=inputs["authority"])
        assert stopped.value.stream_result.status == "completed"
        assert isinstance(stopped.value.__cause__, ValueError)
        assert "stored evidence exceeds character budget" in str(stopped.value.__cause__)
    with closing(sqlite3.connect(path)) as db:
        proposal = json.loads(db.execute("SELECT request_json FROM turns").fetchone()[0])
        assert db.execute("SELECT response_json FROM turns").fetchone() == (None,)
        assert db.execute("SELECT count(*) FROM effects WHERE result_json IS NULL").fetchone() == (2,)
    assert proposal["limits"] == asdict(limits)
    assert ("include_usage_details" in proposal) is details
    assert len(json.dumps(proposal, ensure_ascii=True, separators=(",", ":"))) == fitted.charges.proposal_chars
    assert len(provider[1]) == 1


def test_stream_submission_exact_limit_and_one_less_from_saved_record(inputs, provider, tmp_path):
    from plaino.responses import ResponsesClient
    from plaino.store import TurnStore
    from plaino.streaming_store import DurableStreamingTurnRunner

    path = tmp_path / "exact-stream.sqlite"
    options = {**inputs, "selected": inputs["selected"][:1]}
    fitted = fit_conversation_context(**options, budget=StreamingSubmissionBudget(4137))
    assert keys(fitted) == ["long"]
    provider[2].append(sse_reply(sse_wire(stream_events("Use 3.14."))))
    client = ResponsesClient(provider[0], timeout=5)
    with TurnStore(path) as store:
        store.create_session("chat")
        before = saved_state_snapshot(path)
        with pytest.raises(ValueError, match="character budget"):
            DurableStreamingTurnRunner(client, store, max_request_chars=4136).run(
                "chat", "Which version?", model="fixture-model", prepared_context=fitted.prepared,
                authority=inputs["authority"])
        assert saved_state_snapshot(path) == before and not provider[1]
        DurableStreamingTurnRunner(client, store, max_request_chars=4137).run(
            "chat", "Which version?", model="fixture-model", prepared_context=fitted.prepared,
            authority=inputs["authority"])
    with closing(sqlite3.connect(path)) as db:
        proposal = json.loads(db.execute("SELECT request_json FROM turns").fetchone()[0])
        assert db.execute("SELECT response_json IS NOT NULL FROM turns").fetchone() == (1,)
    assert len(json.dumps(proposal["context"], ensure_ascii=True, separators=(",", ":"))) == 4137
    assert len(provider[1]) == 1


HOST = r'''
import json, os, sqlite3, sys
from contextlib import closing
from dataclasses import asdict, replace
target, state, rules, base, mode = sys.argv[1:]
sys.path.insert(0, target)
import plaino.submission_budget as installed
assert installed.__file__.startswith(target)
from plaino.context import Passage, Source
from plaino.context_budget import OptionalEvidence
from plaino.conversation_context import ConversationBinding, prepare_conversation_context
from plaino.governing_state import GoverningStore
from plaino.responses import ResponsesClient
from plaino.session import TurnRunner, TurnError, prepare_conversation_history
from plaino.store import TurnStore
from plaino.streaming_store import DurableStreamingTurnRunner, DurableStreamingTurnError
from plaino.submission_budget import DirectSubmissionBudget, StreamingSubmissionBudget, fit_conversation_context

def passage(scope, key, text, role="document"):
    return Passage(Source(scope, key, "r1", role), 0, len(text), text)

def snapshot():
    with closing(sqlite3.connect(state)) as db:
        return [db.execute("SELECT * FROM " + table + " ORDER BY rowid").fetchall()
                for table in ("messages", "turns", "effects", "events")]

authority = GoverningStore(rules).load("catalogue")
with TurnStore(state) as store:
    history = prepare_conversation_history(store.messages("chat"))
    assert history == [{"role": "user", "content": "First?"}, {"role": "assistant", "content": "Saved."}]
    options = dict(binding=ConversationBinding("catalogue", "chat", authority.revision),
        authority=authority, model="fixture-model", current_input=passage("chat", "ask", "Which version?", "user"),
        recent=tuple(passage("chat", str(index), message["content"], message["role"])
                     for index, message in enumerate(history)),
        selected=(OptionalEvidence(passage("archive", "long", "\u754c" * 400), 10),
                  OptionalEvidence(passage("archive", "ci", "3.13"), 1)),
        max_items=8, max_bytes=4096, max_request_bytes=4096)
    budget = DirectSubmissionBudget(2288) if mode == "direct" else StreamingSubmissionBudget(4571)
    before = snapshot()
    for changes, limit in (({"binding": ConversationBinding("catalogue", "chat", 1)}, budget),
                           ({}, DirectSubmissionBudget(1))):
        try:
            fit_conversation_context(**{**options, **changes}, budget=limit)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid required basis fitted")
        assert snapshot() == before
    prepared = prepare_conversation_context(**options)
    assert not prepared.plan.omitted
    fitted = fit_conversation_context(**options, budget=budget)
    chosen = "ci" if mode == "direct" else "long"
    assert [item.passage.source.key for item, origin in zip(fitted.prepared.plan.items, fitted.prepared.origins)
            if origin == "selected"] == [chosen]
    assert snapshot() == before
    client = ResponsesClient(base, api_key=os.environ["CHAT_KEY"], timeout=5)
    def run(value, configuration, **kwargs):
        if mode == "direct":
            return TurnRunner(client, store=store).run("chat", "Which version?", model="fixture-model",
                prepared_context=value, authority=authority, max_context_chars=configuration.max_context_chars)
        return DurableStreamingTurnRunner(client, store, max_request_chars=configuration.max_request_chars,
            max_stored_chars=configuration.max_stored_chars, limits=configuration.limits).run(
                "chat", "Which version?", model="fixture-model", prepared_context=value, authority=authority, **kwargs)
    lesser = (DirectSubmissionBudget(2287) if mode == "direct" else
              replace(budget, max_request_chars=fitted.charges.submission_chars - 1))
    for value, configuration in ((prepared, budget), (fitted.prepared, lesser)):
        try:
            run(value, configuration)
        except (ValueError, TurnError):
            pass
        else:
            raise AssertionError("oversize snapshot was submitted")
        assert snapshot() == before
    report = {"charges": asdict(fitted.charges), "chosen": chosen,
              "omitted": [[item.index, item.reason] for item in fitted.omitted]}
    previews = []
    try:
        result = run(fitted.prepared, budget, on_output=previews.append)
    except DurableStreamingTurnError as error:
        assert mode == "interrupted" and error.code == "stream_unknown" and not error.evidence_write_failed
        assert [output.event.text for output in previews if output.event.text] == ["Unfinished preview"]
        report.update(turn_id=error.turn_id, effect_id=error.effect_id, preview="Unfinished preview")
    else:
        assert mode != "interrupted"
        assert prepare_conversation_history(store.messages("chat")) == history + [
            {"role": "user", "content": "Which version?"}, {"role": "assistant", "content": "Use 3.14."}]
    print(json.dumps(report))
'''


def installed_fit(terminal, installed_cli, provider, tmp_path, mode):
    state, rules = tmp_path / "chat.sqlite", tmp_path / "rules.sqlite"
    base, posts, replies = provider
    adopt_cli_rule(rules, "Use Python 3.13.")
    replies.append(sse_reply(sse_wire(stream_events("Saved."))))
    first = terminal(state, prompt="First?", rules=rules)
    assert (first.returncode, first.stdout, first.stderr) == (0, "Saved.\n", "")
    adopt_cli_rule(rules, "Use Python 3.14.")
    reply = (completed("Use 3.14.") if mode == "direct" else
             sse_reply(sse_wire(stream_events("Unfinished preview")[:-1] if mode == "interrupted"
                                else stream_events("Use 3.14."))))
    replies.append(reply)
    destination, target = installed_cli
    result = subprocess.run(
        [sys.executable, "-I", "-S", "-B", "-W", "error", "-c", HOST, target, state, rules,
         base.removesuffix("/v1") + "/chat/v1", mode], cwd=destination,
        env={**os.environ, "CHAT_KEY": KEY}, capture_output=True, encoding="utf-8", timeout=15,
    )
    assert (result.returncode, result.stderr) == (0, ""), result.stdout + result.stderr
    print(result.stdout, end="")
    report = json.loads(result.stdout)
    assert len(posts) == 2
    with closing(sqlite3.connect(state)) as db:
        proposals = db.execute("SELECT request_json, response_json FROM turns ORDER BY rowid").fetchall()
    proposal = json.loads(proposals[1][0])
    count = lambda value: len(json.dumps(value, ensure_ascii=True, allow_nan=False, separators=(",", ":")))
    assert report["charges"] == dict(submission_chars=count(proposal["context"]),
                                     request_chars=count(proposal["request"]), proposal_chars=count(proposal))
    context = proposal["context"]
    expected_sources = [("catalogue", "storage", "2", "user", 0, 16),
                        ("archive", report["chosen"], "r1", "document", 0, 4 if mode == "direct" else 400),
                        ("chat", "0", "r1", "user", 0, 6), ("chat", "1", "r1", "assistant", 0, 6),
                        ("chat", "ask", "r1", "user", 0, 14)]
    assert [(*entry["source"].values(), entry["start"], entry["end"])
            for entry in context["provenance"]] == expected_sources
    assert context["origins"] == ["governing", "selected", "recent", "recent", "current_input"]
    assert context["binding"] == dict(project_scope="catalogue", session_scope="chat", authority_revision=2)
    request = posts[1]["body"]
    assert request == {**proposal["request"], "stream": mode != "direct"}
    assert request["instructions"] == "Use Python 3.14."
    assert [item["content"][0]["text"] for item in request["input"][1:]] == ["First?", "Saved.", "Which version?"]
    quote = json.loads(request["input"][0]["content"][0]["text"])
    assert quote["source"]["key"] == report["chosen"]
    assert quote["text"] == ("3.13" if mode == "direct" else "\u754c" * 400)
    return state, rules, report, proposals


def reopen_answer(terminal, provider, state, rules):
    provider[2].append(sse_reply(sse_wire(stream_events("Still 3.14."))))
    reopened = terminal(state, prompt="Again?", rules=rules)
    assert (reopened.returncode, reopened.stdout, reopened.stderr) == (0, "Still 3.14.\n", "")
    assert len(provider[1]) == 3
    assert [post["path"] for post in provider[1]] == ["/chat/v1/responses"] * 3
    assert provider[1][2]["body"] == {
        "model": "fixture-model", "stream": True, "instructions": "Use Python 3.14.",
        "input": [{"role": role, "content": [{"type": "input_text", "text": text}]}
                  for role, text in (("user", "First?"), ("assistant", "Saved."),
                                     ("user", "Which version?"), ("assistant", "Use 3.14."),
                                     ("user", "Again?"))],
    }
    with closing(sqlite3.connect(state)) as db:
        rows = db.execute("SELECT role, content FROM messages ORDER BY message_id").fetchall()
        assert all(role == "assistant" for role, content in rows)
        assert [message for role, content in rows for message in json.loads(content)["messages"]] == [
            {"role": role, "content": text} for role, text in (
                ("user", "First?"), ("assistant", "Saved."), ("user", "Which version?"),
                ("assistant", "Use 3.14."), ("user", "Again?"), ("assistant", "Still 3.14."))]
        assert db.execute("SELECT count(*) FROM effects WHERE result_json IS NULL").fetchone() == (0,)


def test_reopen_cli_after_exact_direct_proposal_fit(terminal, installed_cli, provider, tmp_path):
    state, rules, report, proposals = installed_fit(terminal, installed_cli, provider, tmp_path, "direct")
    assert report["charges"]["proposal_chars"] == 2288
    assert report["omitted"] == [[0, "submission_char_limit"]]
    assert json.loads(proposals[1][0])["schema"] == "plaino.session.proposal/1"
    assert proposals[1][1] is not None
    reopen_answer(terminal, provider, state, rules)


def test_reopen_cli_after_stream_submission_fit(terminal, installed_cli, provider, tmp_path):
    state, rules, report, proposals = installed_fit(terminal, installed_cli, provider, tmp_path, "stream")
    assert report["charges"]["submission_chars"] == 4137
    assert report["charges"]["proposal_chars"] == 7279
    assert report["omitted"] == [[1, "submission_char_limit"]]
    assert json.loads(proposals[1][0])["schema"] == "plaino.streaming.proposal/1"
    assert proposals[1][1] is not None
    reopen_answer(terminal, provider, state, rules)


QUOTE_HOST = r'''
from contextlib import closing
from dataclasses import asdict, dataclass, replace
from enum import StrEnum
import json, sqlite3
from plaino.context import Passage, Record, Source, select
from plaino.context_budget import OptionalEvidence
from plaino.conversation_context import ConversationBinding, select_recent_exchanges
from plaino.governing_state import GoverningStore
from plaino.responses import ResponsesClient
from plaino.session import TurnRunner, prepare_conversation_history
from plaino.store import TurnStore
from plaino.streaming_store import DurableStreamingTurnRunner
from plaino.submission_budget import DirectSubmissionBudget, StreamingSubmissionBudget, fit_conversation_context

@dataclass(frozen=True)
class DisplaySource(Source):
    ui_label: str = "CI panel"

class Speaker(StrEnum):
    USER = "user"

def choice(source):
    quote = select(Record(source, "Use Python 3.13"), start=11, end=15)
    return OptionalEvidence(quote, 7, group="version")

def snapshot():
    with closing(sqlite3.connect(state)) as db:
        return [db.execute("SELECT * FROM " + table + " ORDER BY rowid").fetchall()
                for table in ("sessions", "messages", "turns", "effects", "events")]

state, rules, base, mode = sys.argv[1:]
stream = mode == "stream"
authority = GoverningStore(rules).load("catalogue")
binding = ConversationBinding("catalogue", "chat", authority.revision)
budget = StreamingSubmissionBudget() if stream else DirectSubmissionBudget()
with TurnStore(state) as store:
    if not stream:
        store.create_session("chat")
    before = snapshot()
    history = prepare_conversation_history(store.messages("chat"))
    recent = select_recent_exchanges(history, session_scope="chat", max_exchanges=1,
                                     max_messages=2, max_bytes=100).recent
    options = dict(authority=authority, recent=recent, model="fixture-model",
                   current_input=Passage(Source("chat", "ask", "r1", "user"), 0, 4, "Why?"),
                   max_items=8, max_bytes=4096, max_request_bytes=4096)
    plain = choice(Source("archive", "ci", "r1", "user"))
    control = fit_conversation_context(binding, **options, budget=budget, selected=(plain,))
    assert not control.omitted
    limit = control.charges.proposal_chars
    def allowance(chars):
        return StreamingSubmissionBudget(max_stored_chars=chars) if stream else DirectSubmissionBudget(chars)
    combined = DisplaySource("archive", "ci", "r1", Speaker.USER)
    try:
        fit_conversation_context(replace(binding, authority_revision=authority.revision - 1),
                                 **options, budget=budget, selected=(choice(combined),))
    except ValueError as error:
        assert "authority revision" in str(error)
    else:
        raise AssertionError("stale binding admitted")
    for source in (plain.passage.source, DisplaySource("archive", "ci", "r1", "user"),
                   Source("archive", "ci", "r1", Speaker.USER), combined):
        selected = (choice(source),)
        fitted = fit_conversation_context(binding, **options, selected=selected, budget=allowance(limit))
        assert fitted == control
        for identity in (fitted.prepared.plan.items[1].passage.source, fitted.prepared.request.provenance[1].source):
            assert type(identity) is Source and all(type(value) is str for value in asdict(identity).values())
        short = fit_conversation_context(binding, **options, selected=selected, budget=allowance(limit - 1))
        omission, = short.omitted
        assert omission.evidence is selected[0] and omission.index == 0
        assert omission.reason == "proposal_char_limit" and omission.charges == control.charges
        assert short.prepared.origins == ("governing",) + ("recent",) * len(recent) + ("current_input",)
        assert short.prepared.request.payload["instructions"] == "Use Python 3.14"
    send_budget = budget if stream else allowance(limit)
    fitted = fit_conversation_context(binding, **options, selected=(choice(combined),), budget=send_budget)
    assert fitted == control
    assert combined.ui_label == "CI panel" and combined.role is Speaker.USER
    assert snapshot() == before
    client = ResponsesClient(base, timeout=5)
    if stream:
        result = DurableStreamingTurnRunner(client, store, max_stored_chars=send_budget.max_stored_chars).run(
            "chat", "Why?", model="fixture-model", prepared_context=fitted.prepared, authority=authority)
    else:
        result = TurnRunner(client, store=store).run("chat", "Why?", model="fixture-model",
            prepared_context=fitted.prepared, authority=authority, max_context_chars=send_budget.max_context_chars)
    print(json.dumps(dict(turn_id=result.turn_id, charges=asdict(fitted.charges))))
'''


READ_QUOTE = r'''
from plaino.context_request import read_submitted_passage
from plaino.store import TurnStore
state, turn_id = sys.argv[1:]
with TurnStore(state) as store:
    page = store.recovery_page("chat", limit=3, max_effects=12, max_bytes=100000)
    row, = [row for row in page["rows"] if row["turn_id"] == turn_id]
    quote = read_submitted_passage(row, session_id="chat", turn_id=turn_id, item_index=1,
                                   max_items=8, max_envelope_bytes=1024, max_selected_bytes=4)
    source = quote.source
    print(f"{source.scope}/{source.key}@{source.revision} {source.role} [{quote.start},{quote.end}): {quote.text}")
'''


def chat_input(messages):
    return [{"role": role, "content": [{"type": "input_text", "text": text}]} for role, text in messages]


def check_publications(state, exchanges):
    with closing(sqlite3.connect(state)) as db:
        rows = db.execute("SELECT content FROM messages WHERE session_id='chat' ORDER BY message_id").fetchall()
        assert [json.loads(content)["messages"] for content, in rows] == [
            [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]
            for question, answer in exchanges]
        assert db.execute("SELECT count(*), count(response_json) FROM turns").fetchone() == (len(rows), len(rows))
        assert db.execute("SELECT count(*) FROM effects WHERE result_json IS NULL").fetchone() == (0,)


def send_host_quote(installed_quote_host, provider, state, rules, *, stream):
    base, posts, replies = provider
    replies.append(sse_reply(sse_wire(stream_events("Corrected."))) if stream else completed("Corrected."))
    report = json.loads(installed_quote_host(QUOTE_HOST, state, rules, base.removesuffix("/v1") + "/chat/v1",
                                             "stream" if stream else "direct"))
    assert [post["path"] for post in posts] == ["/chat/v1/responses"] * (2 if stream else 1)
    with closing(sqlite3.connect(state)) as db:
        saved, = db.execute("SELECT request_json FROM turns WHERE session_id='chat' AND turn_id=? "
                            "AND response_json IS NOT NULL", (report["turn_id"],)).fetchone()
    proposal = json.loads(saved)
    context = proposal["context"]
    def count(value):
        return len(json.dumps(value, ensure_ascii=True, allow_nan=False, separators=(",", ":")))

    assert report["charges"] == dict(submission_chars=count(context), request_chars=count(proposal["request"]),
                                     proposal_chars=count(proposal))
    source = dict(scope="archive", key="ci", revision="r1", role="user")
    entry = context["provenance"][1]
    assert (entry["source"], entry["start"], entry["end"]) == (source, 11, 15)
    history = [("user", "First?"), ("assistant", "Noted.")] if stream else []
    assert context["origins"] == ["governing", "selected", *(["recent"] * len(history)), "current_input"]
    assert context["binding"] == dict(project_scope="catalogue", session_scope="chat",
                                      authority_revision=2 if stream else 1)
    body = posts[-1]["body"]
    assert body == {**proposal["request"], "stream": stream}
    assert body["instructions"] == "Use Python 3.14"
    envelope = body["input"][0]["content"][0]["text"]
    assert json.loads(envelope) == dict(kind="evidence", source=source, start=11, end=15, text="3.13")
    assert body["input"] == chat_input([("user", envelope), *history, ("user", "Why?")])
    for label in ("ui_label", "CI panel"):
        assert label not in saved and label not in json.dumps(body)
    before = saved_state_snapshot(state)
    recovered = installed_quote_host(READ_QUOTE, state, report["turn_id"])
    assert recovered == "archive/ci@r1 user [11,15): 3.13\n"
    print(recovered, end="")
    assert saved_state_snapshot(state) == before and len(posts) == (2 if stream else 1)
    return report["turn_id"]


def test_installed_direct_fit_recovers_host_quote(terminal, installed_quote_host, provider, tmp_path):
    state, rules = tmp_path / "chat.sqlite", tmp_path / "rules.sqlite"
    adopt_cli_rule(rules, "Use Python 3.14")
    turn_id = send_host_quote(installed_quote_host, provider, state, rules, stream=False)
    before = saved_state_snapshot(state)
    status = terminal(state, "--session-id", "chat", "--state-status")
    assert (status.returncode, status.stderr) == (0, "")
    turn, = json.loads(status.stdout)["turns"]
    assert (turn["turn_id"], turn["status"]) == (turn_id, "published")
    assert saved_state_snapshot(state) == before and len(provider[1]) == 1
    check_publications(state, [("Why?", "Corrected.")])


def test_installed_stream_fit_recovers_host_quote(terminal, installed_quote_host, provider, tmp_path):
    state, rules = tmp_path / "chat.sqlite", tmp_path / "rules.sqlite"
    adopt_cli_rule(rules, "Use Python 3.13")
    provider[2].append(sse_reply(sse_wire(stream_events("Noted."))))
    first = terminal(state, prompt="First?", rules=rules)
    assert (first.returncode, first.stdout, first.stderr) == (0, "Noted.\n", "")
    assert provider[1][0]["body"]["instructions"] == "Use Python 3.13"
    adopt_cli_rule(rules, "Use Python 3.14")
    send_host_quote(installed_quote_host, provider, state, rules, stream=True)
    provider[2].append(sse_reply(sse_wire(stream_events("Use 3.14."))))
    again = terminal(state, prompt="Again?", rules=rules)
    assert (again.returncode, again.stdout, again.stderr) == (0, "Use 3.14.\n", "")
    assert [post["path"] for post in provider[1]] == ["/chat/v1/responses"] * 3
    assert provider[1][2]["body"] == {
        "model": "fixture-model", "stream": True, "instructions": "Use Python 3.14",
        "input": chat_input([("user", "First?"), ("assistant", "Noted."), ("user", "Why?"),
                             ("assistant", "Corrected."), ("user", "Again?")])}
    check_publications(state, [("First?", "Noted."), ("Why?", "Corrected."), ("Again?", "Use 3.14.")])


def test_fitted_stream_keeps_unknown_attempts_on_reentry(terminal, installed_cli, provider, tmp_path):
    state, rules, report, proposals = installed_fit(terminal, installed_cli, provider, tmp_path, "interrupted")
    before = saved_state_snapshot(state)
    with closing(sqlite3.connect(state)) as db:
        assert proposals[0][1] is not None and proposals[1][1] is None
        assert db.execute("SELECT count(*) FROM messages").fetchone() == (1,)
        assert json.loads(db.execute("SELECT content FROM messages").fetchone()[0])["messages"] == [
            {"role": "user", "content": "First?"}, {"role": "assistant", "content": "Saved."}]
        unknown = db.execute("SELECT effect_id, json_extract(tool_call_json, '$.type') FROM effects "
                             "WHERE result_json IS NULL ORDER BY rowid").fetchall()
        assert unknown[0] == (report["effect_id"], "model_request")
        assert len(unknown) == 2
        assert unknown[1][1] == "stream_publication" and unknown[1][0] != unknown[0][0]
        effects = db.execute("SELECT effect_id, CASE WHEN result_json IS NULL THEN 'unknown' "
                             "ELSE 'observed' END FROM effects WHERE turn_id=? ORDER BY rowid",
                             (report["turn_id"],)).fetchall()
        assert [status for identity, status in effects] == ["unknown", "unknown", "observed"]
    rejected = terminal(state, prompt="Again?", rules=rules)
    assert (rejected.returncode, rejected.stdout) == (1, "")
    assert "retained outcomes require inspection; no work sent" in rejected.stderr
    retained = json.loads(rejected.stderr.splitlines()[-1])["turns"]
    assert [turn["status"] for turn in retained] == ["published", "needs_reconciliation"]
    assert retained[1]["turn_id"] == report["turn_id"]
    assert [(effect["effect_id"], effect["status"]) for effect in retained[1]["effects"]] == effects
    assert saved_state_snapshot(state) == before and len(provider[1]) == 2
