from contextlib import closing
from copy import deepcopy
from dataclasses import replace
import hashlib
import inspect
import json
import os
import sqlite3
import subprocess
import sys

import pytest

from plaino.authority import Authority, adopt, propose
from plaino.context import Passage, Record, Source
from plaino.context_budget import OptionalEvidence
from plaino.conversation_context import ConversationBinding, prepare_conversation_context
from plaino.quote_selection import select_preview_quote
from test_cli import adopt_cli_rule, installed_cli, provider, sse_reply, sse_wire, stream_events


def _authority(rule):
    initial = Authority("project")
    source = Source("project", "version", "1", "user")
    instruction = Passage(source, 0, len(rule), rule)
    return adopt(initial, propose(initial, "version", instruction),
                 decision=Passage(Source("project", "approval", "1", "user"), 0, 3, "yes"),
                 current_record=Record(source, rule))


def _path(index):
    return ("input", index, "content", 0, "text")


@pytest.fixture
def preview():
    authority = _authority("Use Python 3.14")
    text = 'old "\n\U0001f642\\n\x02 old'
    saved = Passage(Source("archive", "old", "rev", "tool"), 42, 42 + len(text), text)
    prepared = prepare_conversation_context(
        ConversationBinding("project", "chat", 1), authority=authority, model="test",
        current_input=Passage(Source("chat", "question", "1", "user"), 0, 3, "old"),
        recent=[Passage(Source("chat", "reply", "1", "assistant"), 0, 3, "old")],
        required_effects=[Passage(Source("project", "effect", "1", "tool"), 0, 3, "old")],
        selected=[OptionalEvidence(saved), OptionalEvidence(replace(
            saved, source=replace(saved.source, revision="other"),
        ))], max_items=6, max_bytes=1000, max_request_bytes=4096,
    )
    envelope = prepared.request.payload["input"][0]["content"][0]["text"]
    start = envelope.rindex("old")
    size = len(json.dumps(prepared.request.payload, ensure_ascii=False, separators=(",", ":")).encode())
    options = dict(authority=authority, model="test", request_path=_path(0), start=start, end=start + 3,
                   max_items=6, max_request_bytes=size, max_selected_bytes=3)
    return prepared, envelope, options


def test_repeated_text_and_escaped_characters_preserve_original_positions(preview):
    prepared, envelope, options = preview
    original = deepcopy(prepared)
    source = Source("archive", "old", "rev", "tool")
    assert select_preview_quote(prepared, **options) == Passage(source, 53, 56, "old")
    other = prepared.request.payload["input"][1]["content"][0]["text"].rindex("old")
    assert select_preview_quote(prepared, **{
        **options, "request_path": _path(1), "start": other, "end": other + 3,
    }) == Passage(replace(source, revision="other"), 53, 56, "old")

    escaped = r'\"\n' + "\U0001f642" + r'\\n\u0002'
    start = envelope.index(escaped)
    span = dict(options, start=start, end=start + len(escaped), max_selected_bytes=9)
    assert select_preview_quote(prepared, **span) == Passage(source, 46, 52, '"\n\U0001f642\\n\x02')
    with pytest.raises(ValueError, match="max_selected_bytes"):
        select_preview_quote(prepared, **dict(span, max_selected_bytes=8))
    for split in (1, 3, 6, 9, 13):
        with pytest.raises(ValueError, match="escape"):
            select_preview_quote(prepared, **dict(span, start=start + split))
        with pytest.raises(ValueError, match="escape"):
            select_preview_quote(prepared, **dict(span, end=start + split))
    assert prepared == original


def test_only_complete_selected_text_inside_the_limits_is_quotable(preview):
    prepared, envelope, options = preview
    effect = prepared.request.payload["input"][2]["content"][0]["text"].rindex("old")
    for change in (
        dict(request_path=("instructions",), start=0, end=3),
        dict(request_path=_path(2), start=effect, end=effect + 3),
        dict(request_path=_path(3), start=0, end=3), dict(request_path=_path(4), start=0, end=3),
        dict(start=envelope.index("old")), dict(end=len(envelope) - 1), dict(end=len(envelope) + 1),
        dict(start=options["end"]), dict(start=-1), dict(start=False), dict(end=True),
        dict(request_path=_path(False)), dict(request_path=("input", 0, "content", False, "text")),
        dict(request_path=list(_path(0))), dict(request_path=_path(10)), dict(max_selected_bytes=True),
        dict(max_items=5), dict(max_request_bytes=options["max_request_bytes"] - 1),
        dict(model="changed"), dict(authority=Authority("project")),
        dict(authority=_authority("Use Python 3.15")),
    ):
        with pytest.raises(ValueError):
            select_preview_quote(prepared, **{**options, **change})


def test_reject_changes_outside_the_highlight_before_tracing(preview):
    prepared, _, options = preview
    request = prepared.request
    items = prepared.plan.items
    rule, selected, *rest = request.provenance
    payload = deepcopy(request.payload)
    payload["input"][-1]["content"][0]["text"] = "changed"
    for invalid in (
        replace(prepared, binding=replace(prepared.binding, session_scope="other")),
        replace(prepared, request=replace(request, payload=payload)),
        replace(prepared, plan=replace(prepared.plan, items=(
            items[0], replace(items[1], kind="message"), *items[2:],
        ))),
        replace(prepared, origins=("governing", "selected", "required_effect", "selected",
                                   "recent", "current_input")),
        replace(prepared, request=replace(request, provenance=(
            replace(rule, source=replace(rule.source, scope="chat")), selected, *rest,
        ))),
        replace(prepared, request=replace(request, provenance=(
            rule, replace(selected, source=replace(selected.source, revision="new")), *rest,
        ))),
        replace(prepared, request=replace(request, provenance=(
            replace(rule, item_index=False), selected, *rest,
        ))),
    ):
        with pytest.raises(ValueError):
            select_preview_quote(invalid, **options)


def _returning_host(base_url, send):
    from pathlib import Path

    from plaino.context import Passage, Source
    from plaino.context_budget import OptionalEvidence
    from plaino.context_request import read_submitted_passage
    from plaino.conversation_context import ConversationBinding, prepare_conversation_context
    from plaino.governing_state import GoverningStore
    from plaino.quote_selection import select_preview_quote
    from plaino.responses import ResponsesClient
    from plaino.store import TurnStore
    from plaino.streaming_store import DurableStreamingTurnRunner

    assert not Path("note.txt").exists()
    with TurnStore("quotes.sqlite", read_only=True) as store:
        page = store.recovery_page("original", limit=2, max_effects=4, max_bytes=100_000)
        original, = page["rows"]
        assert page["exhausted"] and original["status"] == "published"
    saved = read_submitted_passage(
        original, session_id="original", turn_id=original["turn_id"], item_index=1,
        max_items=3, max_envelope_bytes=4096, max_selected_bytes=11,
    )
    assert (saved.text, saved.start, saved.end) == ("Python 3.13", 4, 15)
    authority = GoverningStore("rules.sqlite", read_only=True).load("catalogue")
    prompt = "What changed?"
    options = dict(authority=authority, model="quote-model", max_items=3, max_request_bytes=4096)

    def prepare(passage):
        return prepare_conversation_context(
            ConversationBinding("catalogue", "later", authority.revision),
            current_input=Passage(Source("later", "ask", "1", "user"), 0, len(prompt), prompt),
            selected=[OptionalEvidence(passage)], max_bytes=1000, **options,
        )

    preview = prepare(saved)
    path = preview.request.provenance[1].request_path
    envelope = preview.request.payload["input"][0]["content"][0]["text"]
    start = envelope.index('"text":"Python 3.13"') + len('"text":"Python ')
    for left, right in ((0, 1), (start, start + 5)):
        try:
            select_preview_quote(preview, request_path=path, start=left, end=right,
                                 max_selected_bytes=4, **options)
        except ValueError:
            continue
        raise AssertionError("framing was admitted as evidence")
    quote = select_preview_quote(preview, request_path=path, start=start, end=start + 4,
                                 max_selected_bytes=4, **options)
    assert quote == Passage(saved.source, 11, 15, "3.13")
    narrowed = prepare(quote)
    if send:
        with TurnStore("quotes.sqlite") as store:
            store.create_session("later")
            runner = DurableStreamingTurnRunner(ResponsesClient(base_url, timeout=5), store)
            runner.run("later", prompt, model="quote-model", prepared_context=narrowed,
                       authority=authority)


def _snapshot(path):
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as database:
        return tuple(database.iterdump())


def _publication(path, session):
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as database:
        row, = database.execute(
            "SELECT request_json, response_json FROM turns WHERE session_id=?", (session,),
        )
    return json.loads(row[0]), json.loads(row[1])


def test_installed_narrow_governed_cli_quote_after_source_loss(tmp_path, installed_cli, provider):
    _, target = installed_cli
    base_url, posts, replies = provider
    replies.extend(sse_reply(sse_wire(stream_events(text))) for text in ("Noted.", "Compared."))
    bootstrap = f"import sys; sys.path.insert(0, {str(target)!r})\n"

    def run(program, *args):
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-W", "error", "-c", bootstrap + program, *args],
            cwd=tmp_path, env={**os.environ, "QUOTE_KEY": "fixture-quote-key"},
            capture_output=True, text=True, encoding="utf-8", timeout=20,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert not result.stderr
        return result.stdout.strip()

    note = tmp_path / "note.txt"
    journal = tmp_path / "quotes.sqlite"
    rules = tmp_path / "rules.sqlite"
    initial = b"was Python 3.13 only"
    note.write_bytes(initial)
    adopt_rule = inspect.getsource(adopt_cli_rule) + "\nadopt_cli_rule('rules.sqlite', sys.argv[1])"
    run(adopt_rule, "Use Python 3.13")
    answer = run(
        "import runpy; runpy.run_module('plaino.cli', run_name='__main__')",
        "--durable-stream", "--state", journal.name, "--session-id", "original",
        "--governing-state", rules.name, "--project-scope", "catalogue",
        "--evidence-root", str(tmp_path), "--evidence", "note.txt:4:15",
        "--model", "quote-model", "--api-key-env", "QUOTE_KEY", "--base-url", base_url, "Which?",
    )
    assert answer == "Noted." and len(posts) == 1
    original = _publication(journal, "original")
    assert original[1]["messages"][-1] == {"role": "assistant", "content": "Noted."}
    note.unlink()
    run(adopt_rule, "Use Python 3.14")
    host = inspect.getsource(_returning_host) + "\n_returning_host(sys.argv[1], sys.argv[2] == 'send')"
    before = _snapshot(journal), _snapshot(rules)
    run(host, base_url, "preview")
    assert len(posts) == 1 and before == (_snapshot(journal), _snapshot(rules))
    run(host, base_url, "send")
    assert not note.exists() and _publication(journal, "original") == original
    later = _publication(journal, "later")
    assert later[1]["messages"][-1] == {"role": "assistant", "content": "Compared."}
    assert [post["path"] for post in posts] == ["/v1/responses"] * 2
    source = {"scope": tmp_path.as_uri(), "key": "note.txt", "role": "tool",
              "revision": "sha256:" + hashlib.sha256(initial).hexdigest()}
    for post, (proposal, _), session, revision, rule, prompt, start, text in (
        (posts[0], original, "original", 1, "Use Python 3.13", "Which?", 4, "Python 3.13"),
        (posts[1], later, "later", 2, "Use Python 3.14", "What changed?", 11, "3.13"),
    ):
        body = post["body"]
        assert body["stream"] is True and body["instructions"] == rule
        evidence, question = body["input"]
        assert question == {"role": "user", "content": [{"type": "input_text", "text": prompt}]}
        part, = evidence["content"]
        assert evidence["role"] == "user" and part["type"] == "input_text"
        assert json.loads(part["text"]) == {
            "kind": "evidence", "source": source, "start": start, "end": 15, "text": text,
        }
        context = proposal["context"]
        assert proposal["request"] == body
        assert context["request"] == {key: value for key, value in body.items() if key != "stream"}
        assert context["binding"] == {"project_scope": "catalogue", "session_scope": session,
                                      "authority_revision": revision}
        assert context["origins"] == ["governing", "selected", "current_input"]
        assert context["provenance"][1] == {
            "item_index": 1, "kind": "evidence", "source": source, "start": start, "end": 15,
            "request_path": list(_path(0)), "request_start": 0, "request_end": len(part["text"]),
        }
    entry = later[0]["context"]["provenance"][1]
    quoted = json.loads(later[0]["request"]["input"][0]["content"][0]["text"])
    print(f"{quoted['text']} at [{entry['start']},{entry['end']}); current={later[0]['request']['instructions']}")
