"""Discover original source positions in published conversation submissions."""

from contextlib import closing
from copy import deepcopy
from dataclasses import asdict, replace
import hashlib
import inspect
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys

import pytest

from plaino.authority import Authority
from plaino.context import Passage, Source
from plaino.context_budget import OptionalEvidence
from plaino.context_request import SubmittedQuote, find_submitted_quotes
from plaino.conversation_context import ConversationBinding, prepare_conversation_context
from plaino.session import TurnRunner
from plaino.store import TurnStore
from test_cli import (
    adopt_cli_rule, completed, installed_cli, provider as quotes_peer, sse_reply, sse_wire, stream_events,
)


@pytest.fixture
def submissions():
    quote = Passage(Source("chat", "note", "old", "user"), 2, 5, '\u00e9\n\U0001f642')
    envelope = json.dumps({"kind": "evidence", **asdict(quote)}, ensure_ascii=False, separators=(",", ":"))
    prompt = Passage(quote.source, 0, len(envelope), envelope)
    authority = Authority("project")

    class Client:
        def create(self, request):
            return completed()

    with TurnStore(":memory:") as store:
        store.create_session("chat")
        runner = TurnRunner(Client(), store=store)
        runner.run("chat", envelope, model="sample")
        for count in (2, 1):
            prepared = prepare_conversation_context(
                ConversationBinding("project", "chat", 0), authority=authority, current_input=prompt,
                model="sample", selected=[OptionalEvidence(quote)] * count, required_effects=[quote],
                recent=[replace(prompt, source=replace(quote.source, key="prior"))],
                max_items=5, max_bytes=2000, max_request_bytes=10_000,
            )
            runner.run("chat", envelope, model="sample", prepared_context=prepared, authority=authority)
        limits = dict(limit=8, max_effects=5, max_bytes=100_000)
        sent = store.recovery_page("chat", **limits)["rows"][-1]["request"]
        store.begin_turn("chat", "draft", sent)
        store.begin_turn("chat", "interrupted", sent)
        store.record_attempt("interrupted", "pending", {
            "call_id": "interrupted:model:0", "type": "model_request",
            "name": "responses.create", "arguments": sent["request"],
        })
        page = store.recovery_page("chat", **limits)
    options = dict(session_id="chat", source=quote.source, position=4, max_items=9, max_matches=3,
                   max_envelope_bytes=3 * len(envelope.encode()), max_selected_bytes=3 * len(quote.text.encode()))
    return page, options


def test_only_selected_published_occurrences_in_page_order(submissions):
    page, options = submissions
    original = deepcopy(page)
    rows = page["rows"]
    assert [row["status"] for row in rows] == ["published"] * 3 + ["proposed", "needs_reconciliation"]
    hits = find_submitted_quotes(page, **options)
    expected = tuple(SubmittedQuote(rows[turn]["turn_id"], index, options["source"], 2, 5)
                     for turn, index in ((1, 0), (1, 1), (2, 0)))
    assert hits == expected
    with pytest.raises(ValueError, match="max_matches"):
        find_submitted_quotes(page, **(options | {"max_matches": 2}))
    assert find_submitted_quotes(page, **(options | {"position": 2})) == hits
    for position in (1, 5):
        assert find_submitted_quotes(page, **(options | {"position": position, "max_matches": 0})) == ()
    for field in ("scope", "key", "revision", "role"):
        other = replace(options["source"], **{field: "different"})
        assert find_submitted_quotes(page, **(options | {"source": other, "max_envelope_bytes": 0})) == ()
    assert page == original
    rows[1]["request"]["context"]["provenance"][0]["source"]["role"] = "assistant"
    rows[1]["turn_id"] = "changed"
    assert hits == expected


def test_provenance_cannot_hide_a_later_selection(submissions):
    page, options = submissions
    other = replace(options["source"], revision="new")
    for change in ({"start": 5, "end": 8}, {"source": asdict(other)}):
        damaged = deepcopy(page)
        damaged["rows"][1]["request"]["context"]["provenance"][1].update(change)
        with pytest.raises(ValueError):
            find_submitted_quotes(damaged, **options)


def test_page_budgets_are_aggregate_and_checked_even_without_matches(submissions):
    page, options = submissions
    with TurnStore(":memory:") as store:
        empty = store.recovery_page("chat", limit=1, max_effects=0, max_bytes=0)
    zeros = {name: 0 for name in options if name.startswith("max_")}
    assert find_submitted_quotes(empty, **(options | zeros)) == ()
    for name in zeros:
        with pytest.raises(ValueError):
            find_submitted_quotes(page, **(options | {name: options[name] - 1}))
    for name in (*zeros, "position"):
        for invalid in (True, -1, 1.0):
            with pytest.raises(ValueError):
                find_submitted_quotes(empty, **(options | {name: invalid}))
    with pytest.raises(TypeError):
        find_submitted_quotes(empty, **(options | {"source": asdict(options["source"])}))
    with pytest.raises(ValueError):
        find_submitted_quotes(page, **(options | {"session_id": "other"}))


def test_bad_later_claim_rejects_the_entire_page(submissions):
    page, options = submissions
    for path, value in (
        (("session_id",), "other"), (("effects", 0, "status"), "unknown"),
        (("response", "responses", 0, "id"), "unrelated"),
        (("request", "request", "model"), "different"),
        (("request", "context"), None),
        (("effects", 0, "tool_call", "arguments", "input"), []),
        (("request", "context", "origins", 0), "recent"),
        (("request", "context", "provenance", 0, "start"), False),
        (("request", "context", "provenance", 0, "end"), 1),
        (("request", "context", "provenance", 0, "item_index"), 1),
        (("request", "context", "provenance", 0, "source"), {}),
    ):
        damaged = deepcopy(page)
        target = damaged["rows"][2]
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value
        with pytest.raises(ValueError):
            find_submitted_quotes(damaged, **options)
    last = page["rows"][2]
    for request in (last["request"]["context"]["request"], last["request"]["request"],
                    last["effects"][0]["tool_call"]["arguments"]):
        part = request["input"][0]["content"][0]
        part["text"] = part["text"].replace('"start":2', '"start":3')
    with pytest.raises(ValueError, match="provenance"):
        find_submitted_quotes(page, **options)


def _reuse_in_returning_host(endpoint, revision, new_revision):
    from dataclasses import replace
    from pathlib import Path

    from plaino.context import Passage, Source
    from plaino.context_budget import OptionalEvidence
    from plaino.context_request import find_submitted_quotes, read_submitted_passage
    from plaino.conversation_context import ConversationBinding, prepare_conversation_context
    from plaino.governing_state import GoverningStore
    from plaino.responses import ResponsesClient
    from plaino.store import TurnStore
    from plaino.streaming_store import DurableStreamingTurnRunner

    state = ".state/source-position.sqlite"
    source = Source(Path.cwd().as_uri(), "version.txt", revision, "tool")
    limits = dict(limit=4, max_effects=8, max_bytes=100_000)
    with TurnStore(state, read_only=True) as journal:
        page = journal.recovery_page("original", **limits)
        assert journal.messages("later") == []
    budgets = dict(max_items=4, max_envelope_bytes=4096, max_selected_bytes=20)

    def locate(position, identity=source):
        return find_submitted_quotes(page, session_id="original", source=identity,
                                     position=position, max_matches=2, **budgets)

    broad, narrow = locate(15)
    assert [(hit.item_index, hit.start, hit.end) for hit in (broad, narrow)] == [(1, 4, 20), (2, 15, 19)]
    assert broad.source == narrow.source == source
    assert broad.turn_id == narrow.turn_id
    assert locate(19) == (broad,) and locate(20) == ()
    assert locate(15, replace(source, revision=new_revision)) == ()
    assert locate(15, replace(source, role="assistant")) == ()
    row, = (row for row in page["rows"] if row["turn_id"] == narrow.turn_id)
    passage = read_submitted_passage(row, session_id="original", turn_id=narrow.turn_id,
                                     item_index=narrow.item_index, **budgets)
    assert passage == Passage(source, 15, 19, "3.13")
    rules = GoverningStore("rules.sqlite", read_only=True)
    current = rules.load("catalogue")
    question = "Which is current?"
    prepared = prepare_conversation_context(
        ConversationBinding("catalogue", "later", current.revision), authority=current,
        current_input=Passage(Source("later", "question", "1", "user"), 0, len(question), question),
        selected=[OptionalEvidence(passage)], model="sample",
        max_items=3, max_bytes=1024, max_request_bytes=10_000,
    )
    assert prepared.origins == ("governing", "selected", "current_input")
    with TurnStore(state) as journal:
        assert journal.recovery_page("later", **limits)["rows"] == []
        journal.create_session("later")
        runner = DurableStreamingTurnRunner(ResponsesClient(endpoint, timeout=5), journal)
        runner.run("later", question, model="sample", prepared_context=prepared, authority=current)
    with TurnStore(state, read_only=True) as journal:
        assert journal.recovery_page("original", **limits) == page
        later, = journal.recovery_page("later", **limits)["rows"]
    assert rules.load("catalogue") == current
    assert read_submitted_passage(later, session_id="later", turn_id=later["turn_id"],
                                  item_index=1, **budgets) == passage
    print(later["response"]["messages"][-1]["content"])


def test_installed_reuse_by_original_position(request, tmp_path, installed_cli, quotes_peer):
    _, target = installed_cli
    root = Path(__file__).resolve().parents[1]
    assert not target.resolve().is_relative_to(root) and not tmp_path.resolve().is_relative_to(root)
    bootstrap = (
        "import sys, pathlib\n"
        f"target = pathlib.Path({str(target)!r}).resolve()\n"
        "sys.path.insert(0, str(target))\n"
        "import plaino.context_request\n"
        "assert pathlib.Path(plaino.context_request.__file__).resolve() == target / 'plaino/context_request.py'\n"
    )

    def run(program, *args):
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-W", "error", "-c", bootstrap + program, *args],
            cwd=tmp_path, env={**os.environ, "QUOTE_KEY": "fixture-quote-key"},
            capture_output=True, text=True, encoding="utf-8", timeout=20,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert not result.stderr
        return result.stdout.strip()

    endpoint, posts, replies = quotes_peer
    answer = "Current 3.14; historical 3.13."
    replies.extend(sse_reply(sse_wire(stream_events(text))) for text in ("Saved.", answer))
    destination = Path(".state/source-position.sqlite")
    journal = tmp_path / destination
    journal.parent.mkdir()
    note = tmp_path / "version.txt"
    original = b"old Use Python 3.13. private"
    updated = b"new Use Python 3.14. private"
    note.write_bytes(original)
    adopt = inspect.getsource(adopt_cli_rule) + "\nadopt_cli_rule('rules.sqlite', sys.argv[1])"
    run(adopt, "Use Python 3.13.")
    assert run(
        "import runpy; runpy.run_module('plaino.cli', run_name='__main__')",
        "--durable-stream", "--state", str(journal), "--session-id", "original",
        "--governing-state", "rules.sqlite", "--project-scope", "catalogue",
        "--evidence-root", str(tmp_path), "--evidence", "version.txt:4:20", "--evidence", "version.txt:15:19",
        "--model", "sample", "--base-url", endpoint, "--api-key-env", "QUOTE_KEY", "Which version?",
    ) == "Saved."
    note.write_bytes(updated)
    run(adopt, "Use Python 3.14.")
    assert len(posts) == 1
    revision = "sha256:" + hashlib.sha256(original).hexdigest()
    result = run(inspect.getsource(_reuse_in_returning_host) + "\n_reuse_in_returning_host(*sys.argv[1:])",
                 endpoint, revision, "sha256:" + hashlib.sha256(updated).hexdigest())
    assert result == answer and note.read_bytes() == updated
    assert [post["path"] for post in posts] == ["/v1/responses"] * 2
    source = dict(scope=tmp_path.as_uri(), key="version.txt", revision=revision, role="tool")

    def message(text):
        return {"role": "user", "content": [{"type": "input_text", "text": text}]}

    def evidence(start, end):
        return message(json.dumps(dict(kind="evidence", source=source, start=start, end=end,
                                       text=original[start:end].decode()), separators=(",", ":")))

    old, later = [post["body"] for post in posts]
    assert old == {"model": "sample", "stream": True, "instructions": "Use Python 3.13.",
                   "input": [evidence(4, 20), evidence(15, 19), message("Which version?")]}
    assert later == {"model": "sample", "stream": True, "instructions": "Use Python 3.14.",
                     "input": [evidence(15, 19), message("Which is current?")]}
    with closing(sqlite3.connect(journal.as_uri() + "?mode=ro", uri=True)) as database:
        assert database.execute("SELECT session_id FROM turns ORDER BY rowid").fetchall() == [
            ("original",), ("later",),
        ]
        saved, = database.execute("SELECT request_json FROM turns WHERE session_id='later'")
        proposal = json.loads(saved[0])
        assert proposal["request"] == later
        assert proposal["context"]["origins"] == ["governing", "selected", "current_input"]
        assert proposal["context"]["binding"]["authority_revision"] == 2
        publication, = database.execute("SELECT content FROM messages WHERE session_id='later'")
        assert json.loads(publication[0])["messages"] == [
            {"role": "user", "content": "Which is current?"}, {"role": "assistant", "content": answer},
        ]
    if any(argument.endswith(f"::{request.node.name}") for argument in request.config.args):
        _publish_scenario_journal(journal, destination)
    print(result)


def _publish_scenario_journal(source, destination):
    destination.parent.mkdir(exist_ok=True)
    with source.open("rb") as original, destination.open("xb") as output:
        shutil.copyfileobj(original, output)


def test_scenario_database_publication_refuses_existing_destination(tmp_path):
    destination = tmp_path / ".state" / "source-position.sqlite"
    destination.parent.mkdir()
    with closing(sqlite3.connect(destination)) as database:
        database.execute("CREATE TABLE unrelated(marker TEXT)")
        database.execute("INSERT INTO unrelated VALUES ('keep')")
        database.commit()
    before = destination.read_bytes()
    source = tmp_path / "owned.sqlite"
    source.write_bytes(b"private test journal")
    with pytest.raises(FileExistsError):
        _publish_scenario_journal(source, destination)
    assert destination.read_bytes() == before
    with closing(sqlite3.connect(destination.as_uri() + "?mode=ro", uri=True)) as database:
        assert database.execute("SELECT marker FROM unrelated").fetchall() == [("keep",)]
