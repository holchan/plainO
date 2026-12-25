"""Atomic evidence choices and a governed handoff through an installed wheel."""

from contextlib import closing
import inspect
import json
import sqlite3
import subprocess
import sys

import pytest

from plaino.context import ContextItem, Passage, Source
from plaino.context_budget import OptionalEvidence, plan_context
from plaino.context_request import prepare_context_request
from test_cli import adopt_cli_rule, installed_cli, provider, sse_reply, sse_wire, stream_events
from test_cli_reentry import terminal


def passage(key, text, *, scope="archive", role="document", start=0):
    return Passage(Source(scope, key, "revision-1", role), start, start + len(text), text)


def selected(text, priority=0, *, group=None):
    return OptionalEvidence(passage(text, text), priority, group=group)


def test_first_occurrence_breaks_ties_and_repetitions_consume_slots():
    first = selected("old", 5, group="pair")
    other = selected("new", 5)
    last = selected("qualifier", 5, group="pair")
    choices = (first, other, last, first)
    plan = plan_context("chat", selected=choices, max_items=3, max_candidates=4, max_bytes=100)
    assert [item.passage for item in plan.items] == [first.passage, last.passage, first.passage]
    assert [(item.evidence, item.reason) for item in plan.omitted] == [(other, "item_limit")]
    full = plan_context("chat", selected=choices, max_items=4, max_bytes=100)
    assert [item.passage for item in full.items] == [item.passage for item in choices]
    assert not full.omitted


def test_group_is_keyword_only_and_default_occurrences_remain_independent():
    item = selected("first")
    assert item.group is None
    with pytest.raises(TypeError):
        OptionalEvidence(item.passage, 0, "linked")
    plan = plan_context("chat", selected=(item, item), max_items=1, max_candidates=2, max_bytes=100)
    assert [entry.passage for entry in plan.items] == [item.passage]
    assert [(entry.evidence, entry.reason) for entry in plan.omitted] == [(item, "item_limit")]


@pytest.mark.parametrize("group", ["", "  ", 3, "\ud800"])
def test_group_label_must_be_a_nonblank_scalar_string(group):
    with pytest.raises((TypeError, ValueError), match="group"):
        selected("quote", group=group)


@pytest.mark.parametrize("bound, diagnostic", [(1, "max_candidates scan bound"), (2, "equal priorities")])
def test_group_errors_release_the_bounded_reader(bound, diagnostic):
    events = []

    def read():
        try:
            yield selected("quote", 1, group="pair")
            yield selected("qualifier", 2, group="pair")
        finally:
            events.append("closed")

    reader = read()
    with pytest.raises(ValueError, match=diagnostic):
        plan_context("chat", selected=reader, max_items=0, max_candidates=bound, max_bytes=100)
    assert events == ["closed"]


def test_invalid_tail_fails_byte_admission_but_not_item_omission():
    choices = (selected("too long", group="pair"), OptionalEvidence(passage("tail", "\udfff"), group="pair"))
    with pytest.raises(UnicodeEncodeError):
        plan_context("chat", selected=choices, max_items=2, max_bytes=1)
    plan = plan_context("chat", selected=choices, max_items=1, max_candidates=2, max_bytes=1)
    assert [item.reason for item in plan.omitted] == ["item_limit", "item_limit"]


@pytest.mark.parametrize("limit, reason", [
    ("max_items", "item_limit"), ("max_bytes", "byte_limit"), ("max_tokens", "token_limit"),
    ("max_request_bytes", "request_byte_limit"), ("max_request_tokens", "request_token_limit"),
])
def test_combined_choice_measured_in_final_order_at_fit_and_one_under(limit, reason):
    rule = passage("rule", "R", scope="chat", role="user")
    question = passage("question", "Q", scope="chat", role="user")
    quote = selected("\u00e9", 5, group="pair")
    middle = selected("M", 9)
    qualifier = selected("Z", 5, group="pair")
    expected = (ContextItem("instruction", rule), ContextItem("evidence", quote.passage),
                ContextItem("evidence", middle.passage), ContextItem("evidence", qualifier.passage),
                ContextItem("message", question))
    payload = prepare_context_request("chat", expected, model="model", max_items=5, max_bytes=4096).payload
    wire_size = len(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    measured = []

    def tokens(text):
        assert text in ("RQ", "RMQ", "R\u00e9MZQ")
        return 17 if text == "R\u00e9MZQ" else len(text)

    def request_tokens(request):
        measured.append(request)
        assert len(request["input"]) <= 2 or request == payload
        return 31 if request == payload else len(request["input"])

    options = dict(instructions=(rule,), messages=(question,), selected=(quote, middle, qualifier),
                   max_items=5, max_bytes=6, max_tokens=17, tokenizer=tokens, model="model",
                   max_request_bytes=wire_size, max_request_tokens=31, request_token_counter=request_tokens)
    fitted = plan_context("chat", **options)
    assert fitted.items == expected and not fitted.omitted
    assert (fitted.text_bytes, fitted.token_count, fitted.request_token_count) == (6, 17, 31)
    assert measured[-1] == payload
    measured.clear()
    options[limit] -= 1
    rejected = plan_context("chat", **options)
    assert rejected.items == (expected[0], expected[2], expected[4])
    assert [(entry.evidence, entry.reason) for entry in rejected.omitted] == [(quote, reason), (qualifier, reason)]
    assert (rejected.text_bytes, rejected.token_count, rejected.request_token_count) == (3, 3, 2)
    assert (payload in measured) == (limit == "max_request_tokens")


def test_interleaved_rejections_do_not_consume_capacity_or_reorder_omissions():
    choices = (selected("A", 2, group="a"), selected("B", 3, group="b"),
               selected("C", 2, group="a"), selected("D", 3, group="b"), selected("E", 1))
    plan = plan_context("chat", selected=choices, max_items=2, max_candidates=5, max_bytes=1,
                        max_tokens=1, tokenizer=len)
    assert [item.passage.text for item in plan.items] == ["E"]
    assert [(item.evidence, item.reason) for item in plan.omitted] == [
        (candidate, "byte_limit") for candidate in choices[:4]
    ]


def installed_host(state, rules, base):
    import json

    from plaino.context import Record, Source, select
    from plaino.context_budget import OptionalEvidence, plan_context
    from plaino.conversation_context import ConversationBinding, prepare_conversation_context
    from plaino.evidence_store import EvidenceStore
    from plaino.governing_state import GoverningStore
    from plaino.responses import ResponsesClient
    from plaino.store import TurnStore
    from plaino.streaming_store import DurableStreamingTurnRunner

    old = Source("old-chat", "python", "rev-3", "user")
    caveat = Source("manual", "scope", "rev-7", "developer")
    archive = EvidenceStore(state + ".originals", allowed_scopes=["old-chat", "manual"])
    archive.archive([Record(old, "Prior: Use 3.13!"), Record(caveat, "Note: Legacy only.")])
    pair = (OptionalEvidence(archive.select(old, start=7, end=15), 10, group="linked-local"),
            OptionalEvidence(archive.select(caveat, start=6, end=17), 10, group="linked-local"))
    exact = plan_context("release", selected=pair, max_items=2, max_bytes=19)
    assert [item.passage.text for item in exact.items] == ["Use 3.13", "Legacy only"]
    below = plan_context("release", selected=pair, max_items=2, max_bytes=18)
    assert not below.items and [item.reason for item in below.omitted] == ["byte_limit", "byte_limit"]

    authority = GoverningStore(rules).load("catalogue")
    assert authority.revision == 2
    question = Record(Source("release", "question", "q1", "user"), "Which version governs?")
    note = OptionalEvidence(archive.select(caveat, start=0, end=4), 1)
    options = dict(authority=authority, current_input=select(question, start=0, end=len(question.text)),
                   model="fixture-model", selected=(*pair, note), recent=(), max_bytes=2048, max_request_bytes=8192)
    binding = ConversationBinding("catalogue", "release", authority.revision)
    with TurnStore(state) as store:
        before = store.recover("release"), store.messages("release")
        assert len(before[1]) == 1
        preview = prepare_conversation_context(binding, max_items=3, **options)
        assert [item.passage.text for item in preview.plan.items] == ["Use Python 3.14", "Note", question.text]
        assert [(item.evidence, item.reason) for item in preview.plan.omitted] == [
            (member, "item_limit") for member in pair
        ]
        inputs = preview.request.payload["input"]
        assert len(inputs) == 2 and json.loads(inputs[0]["content"][0]["text"])["text"] == "Note"
        assert inputs[-1]["content"][0]["text"] == question.text
        fact = Record(Source("catalogue", "read", "obs-1", "tool"), "Read complete")
        history = Record(Source("release", "reply", "h1", "assistant"), "Initial answer.")
        reserved = prepare_conversation_context(
            binding, max_items=5, required_effects=(select(fact, start=0, end=len(fact.text)),),
            **{**options, "recent": (select(history, start=0, end=len(history.text)),)},
        )
        assert reserved.origins == ("governing", "selected", "required_effect", "recent", "current_input")
        assert [item.passage.text for item in reserved.plan.items] == [
            "Use Python 3.14", "Note", fact.text, history.text, question.text,
        ]
        assert reserved.plan.omitted == preview.plan.omitted
        prepared = prepare_conversation_context(binding, max_items=4, **options)
        assert prepared.origins == ("governing", "selected", "selected", "current_input")
        assert [item.passage for item in prepared.plan.items[1:3]] == [member.passage for member in pair]
        assert (store.recover("release"), store.messages("release")) == before
        client = ResponsesClient(base, api_key="fixture-key", timeout=5)
        runner = DurableStreamingTurnRunner(client, store)
        runner.run("release", question.text, model="fixture-model", prepared_context=prepared, authority=authority)


def test_governed_cli_reopens_after_linked_quote_selection(terminal, installed_cli, provider, tmp_path):
    destination, target = installed_cli
    state, rules = tmp_path / "linked.sqlite", tmp_path / "rules.sqlite"
    base, posts, replies = provider
    base = base.removesuffix("/v1") + "/linked/v1"
    replies.extend(sse_reply(sse_wire(stream_events(text))) for text in (
        "Initial answer.", "Host answer.", "Current version: 3.14.",
    ))
    adopt_cli_rule(rules, "Use Python 3.13")
    first = terminal(state, "--session-id", "release", prompt="Initial question?", rules=rules)
    assert (first.returncode, first.stdout, first.stderr) == (0, "Initial answer.\n", "")
    assert len(posts) == 1 and posts[0]["body"]["instructions"] == "Use Python 3.13"
    adopt_cli_rule(rules, "Use Python 3.14")
    script = ("import sys\nsys.path.insert(0, sys.argv[1])\n" + inspect.getsource(installed_host)
              + "\ninstalled_host(*sys.argv[2:])")
    host = subprocess.run([sys.executable, "-I", "-S", "-B", "-W", "error", "-c", script,
                           target, state, rules, base], cwd=destination, capture_output=True, text=True, timeout=15)
    assert (host.returncode, host.stderr) == (0, ""), host.stderr
    assert len(posts) == 2
    reopened = terminal(state, "--session-id", "release", prompt="Again?", rules=rules)
    assert (reopened.returncode, reopened.stdout, reopened.stderr) == (0, "Current version: 3.14.\n", "")
    assert [post["path"] for post in posts] == ["/linked/v1/responses"] * 3

    def message(role, text):
        return {"role": role, "content": [{"type": "input_text", "text": text}]}

    envelopes = [
        {"kind": "evidence", "source": {"scope": "old-chat", "key": "python", "revision": "rev-3", "role": "user"},
         "start": 7, "end": 15, "text": "Use 3.13"},
        {"kind": "evidence", "source": {"scope": "manual", "key": "scope", "revision": "rev-7", "role": "developer"},
         "start": 6, "end": 17, "text": "Legacy only"},
    ]
    quotes = [json.dumps(envelope, separators=(",", ":")) for envelope in envelopes]
    framing = {"model": "fixture-model", "stream": True, "instructions": "Use Python 3.14"}
    question = message("user", "Which version governs?")
    assert posts[1]["body"] == {**framing, "input": [message("user", text) for text in quotes] + [question]}
    assert posts[2]["body"] == {**framing, "input": [
        message("user", "Initial question?"), message("assistant", "Initial answer."),
        question, message("assistant", "Host answer."), message("user", "Again?"),
    ]}
    with closing(sqlite3.connect(state)) as database:
        rows = database.execute("SELECT request_json FROM turns WHERE session_id='release' ORDER BY rowid").fetchall()
        history = database.execute("SELECT content FROM messages WHERE session_id='release' ORDER BY message_id").fetchall()
    assert [json.loads(row[0])["messages"] for row in history] == [
        [{"role": "user", "content": prompt}, {"role": "assistant", "content": reply}]
        for prompt, reply in (("Initial question?", "Initial answer."), ("Which version governs?", "Host answer."),
                              ("Again?", reopened.stdout.strip()))
    ]
    assert len(rows) == 3 and all("linked-local" not in row[0] for row in rows)
    initial, submitted, final = [json.loads(row[0])["context"] for row in rows]
    assert [context["binding"]["authority_revision"] for context in (initial, submitted, final)] == [1, 2, 2]
    assert submitted["origins"] == ["governing", "selected", "selected", "current_input"]
    assert submitted["request"] == {key: value for key, value in posts[1]["body"].items() if key != "stream"}
    assert submitted["provenance"][1:3] == [
        {"item_index": index + 1, "kind": "evidence", "source": envelope["source"],
         "start": envelope["start"], "end": envelope["end"], "request_path": ["input", index, "content", 0, "text"],
         "request_start": 0, "request_end": len(quotes[index])}
        for index, envelope in enumerate(envelopes)
    ]
    assert final["origins"] == ["governing", "recent", "recent", "recent", "recent", "current_input"]
