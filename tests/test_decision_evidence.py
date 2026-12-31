"""Historical user decisions, separately retained evidence and governed chat."""

from contextlib import closing
from dataclasses import FrozenInstanceError
from hashlib import sha256
import json
import os
import sqlite3
import subprocess
import sys

import pytest

from plaino.authority import propose
from plaino.context import Passage, Record, Source, select
from plaino.decision_evidence import DecisionCitation, quote_decision
from plaino.evidence_store import EvidenceStore, ScopeDeniedError, SourceConflictError
from plaino.governing_state import GoverningStore
from test_cli import KEY, ROOT, installed_cli, provider, sse_reply, sse_wire, stream_events


WITHDRAWAL = "Withdraw 3.13 for staging only.\r\n"
ORIGINAL = WITHDRAWAL + "The build pipeline remains unchanged.\r\n"
QUESTION = "What did I withdraw?"
ANSWER = "Current: Python 3.14. Earlier withdrawal: staging only."
SHARED = ("Draft: Withdraw 3.13 for docs only. Final: Withdraw 3.13 for staging only. "
          "Internal appendix: 42.")


@pytest.fixture
def history(tmp_path, installed_cli, request):
    _, target = installed_cli
    assert not tmp_path.resolve().is_relative_to(ROOT)
    assert not target.resolve().is_relative_to(ROOT)
    bootstrap = (
        f"import sys; from pathlib import Path; sys.path.insert(0, {str(target)!r});"
        f"import plaino; assert Path(plaino.__file__).resolve().parent == Path({str(target / 'plaino')!r})\n"
    )

    def installed(script, *args):
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-W", "error", "-c", bootstrap + script, *args],
            cwd=tmp_path, env={**os.environ, "CHAT_KEY": KEY}, capture_output=True,
            encoding="utf-8", timeout=30,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert result.stderr == ""
        return result.stdout

    record_history(installed, *getattr(request, "param", (ORIGINAL, "note-v2", 0)))
    return installed


def record_history(installed, original, source_revision, start):
    installed(r"""
from plaino.authority import propose
from plaino.context import Record, Source, select
from plaino.evidence_store import EvidenceStore
from plaino.governing_state import GoverningStore

rules = GoverningStore("rules.sqlite")
withdrawal = Record(Source("release", "withdrawal", sys.argv[2], "user"), sys.argv[1])
start = int(sys.argv[3])
archive = EvidenceStore("archive.sqlite", allowed_scopes=["release"])
assert archive.archive([withdrawal]) == 1
for revision, version in [(0, "3.13"), (2, "3.14")]:
    rule = Record(Source("release", "rule", version, "user"), "Use Python " + version)
    approval = Record(Source("release", "approval", version, "user"), "Adopt " + version)
    proposal = propose(rules.load("release"), "python", select(rule, start=0, end=len(rule.text)))
    rules.record_proposal(version, proposal, original_record=rule)
    rules.adopt("release", version, expected_revision=revision, current_record=rule,
                decision=select(approval, start=0, end=len(approval.text)))
    if revision == 0:
        rules.revoke("release", "python", expected_revision=1,
                     decision=select(withdrawal, start=start, end=start + 13))
""", original, source_revision, str(start))


HOST = """
from dataclasses import asdict
import json
import runpy
from plaino.context_selection import StaleSourceError
from plaino.decision_evidence import quote_decision
from plaino.evidence_store import EvidenceStore
from plaino.governing_state import GoverningStore

options = json.loads(sys.argv.pop(1))
rules = GoverningStore("rules.sqlite", read_only=True)
assert rules.instruction_origin("release", revision=2, key="python") is None
archive = EvidenceStore("archive.sqlite", allowed_scopes=["release"])
try:
    citation = quote_decision(rules, archive, **options)
except (StaleSourceError, ValueError) as error:
    print("decision quote rejected:", type(error).__name__, str(error))
    sys.exit(0)
print(json.dumps(asdict(citation)), flush=True)
if len(sys.argv) == 1:
    sys.exit(0)
passage = citation.original
pin = {**asdict(passage.source), "start": passage.start, "end": passage.end}
sys.argv[1:1] = ["--archive-evidence", json.dumps(pin)]
runpy.run_module("plaino.cli", run_name="__main__")
"""


def chat_args(base_url):
    return (
        "--durable-stream", "--state", "chat.sqlite",
        "--session-id", "later", "--model", "fixture", "--api-key-env", "CHAT_KEY",
        "--base-url", base_url.removesuffix("/v1") + "/governed/v1",
        "--governing-state", "rules.sqlite", "--project-scope", "release",
    )


def submit(installed, base_url, **changes):
    options = dict(scope="release", revision=2, key="python", action="revoke",
                   expected_sha256=sha256(ORIGINAL.encode()).hexdigest(),
                   start_line=1, end_line=1, max_selected_bytes=64)
    options.update(changes)
    return installed(
        HOST, json.dumps(options), *chat_args(base_url),
        "--evidence-archive", "archive.sqlite", "--evidence-scope", "release", QUESTION,
    )


def test_installed_cli_quotes_revocation_under_corrected_rule(tmp_path, history, provider):
    base_url, posts, replies = provider
    source = {"scope": "release", "key": "withdrawal", "revision": "note-v2", "role": "user"}
    original = {"source": source, "start": 0, "end": 33, "text": WITHDRAWAL}
    envelope = json.dumps({"kind": "evidence", **original}, separators=(",", ":"))
    expected = {
        "model": "fixture", "instructions": "Use Python 3.14", "stream": True,
        "input": [{"role": "user", "content": [{"type": "input_text", "text": text}]}
                  for text in (envelope, QUESTION)],
    }
    replies.append(sse_reply(sse_wire(stream_events(ANSWER))))
    citation, answer = submit(history, base_url, max_selected_bytes=33).split("\n", 1)
    assert json.loads(citation) == {
        "scope": "release", "revision": 2, "key": "python", "action": "revoke",
        "decision": {"source": source, "start": 0, "end": 13, "text": "Withdraw 3.13"},
        "original": original,
    }
    assert answer == ANSWER + "\n"
    assert [(post["path"], post["body"]) for post in posts] == [("/governed/v1/responses", expected)]
    with closing(sqlite3.connect(tmp_path / "chat.sqlite")) as database:
        (request, response), = database.execute(
            "SELECT request_json, response_json FROM turns WHERE session_id='later'")
    saved = json.loads(request)
    assert saved["request"] == expected
    context = saved["context"]
    assert context["binding"] == {"project_scope": "release", "session_scope": "later",
                                  "authority_revision": 3}
    assert context["origins"] == ["governing", "selected", "current_input"]
    assert context["provenance"][1] == {
        "item_index": 1, "kind": "evidence", "source": source, "start": 0, "end": 33,
        "request_path": ["input", 0, "content", 0, "text"], "request_start": 0,
        "request_end": len(envelope),
    }
    assert json.loads(response)["messages"] == [
        {"role": "user", "content": QUESTION}, {"role": "assistant", "content": ANSWER},
    ]
    with closing(sqlite3.connect(tmp_path / "rules.sqlite")) as database:
        assert database.execute(
            "SELECT revision, proposal_id FROM plaino_governing_changes "
            "WHERE scope='release' ORDER BY revision"
        ).fetchall() == [(1, "3.13"), (2, None), (3, "3.14")]
    print(answer, end="")


def test_wrong_line_and_replaced_original_do_not_reach_chat(tmp_path, history, provider):
    base_url, posts, _ = provider
    rules = GoverningStore(tmp_path / "rules.sqlite", read_only=True)
    before = rules.load("release")
    assert before.revision == 3
    wrong_line = submit(history, base_url, start_line=2, end_line=2)
    assert wrong_line.startswith("decision quote rejected: ValueError selected lines do not contain")
    wrong_key = submit(history, base_url, key="Python")
    assert wrong_key.startswith("decision quote rejected: ValueError requested key and action")
    with closing(sqlite3.connect(tmp_path / "archive.sqlite")) as database:
        with database:
            assert database.execute(
                "UPDATE plaino_evidence_records SET original_text=? WHERE source_key='withdrawal'",
                (WITHDRAWAL + "A different second line.\r\n",),
            ).rowcount == 1
    replaced = submit(history, base_url)
    assert replaced.startswith("decision quote rejected: StaleSourceError")
    assert posts == []
    assert not (tmp_path / "chat.sqlite").exists()
    assert rules.load("release") == before
    print(wrong_line, wrong_key, replaced, sep="", end="")


@pytest.fixture
def shared_line(history):
    assert len(SHARED.encode()) == 97
    return dict(scope="release", revision=2, key="python", action="revoke",
                expected_sha256=sha256(SHARED.encode()).hexdigest(),
                start=43, end=74, max_selected_bytes=31)


@pytest.mark.parametrize("history", [(SHARED, "r2", 43)], indirect=True)
def test_installed_cli_quotes_the_recorded_clause_within_one_line(
    tmp_path, history, shared_line, provider,
):
    base_url, posts, replies = provider
    rules = GoverningStore(tmp_path / "rules.sqlite", read_only=True)
    before = rules.load("release")
    citation = json.loads(history(HOST, json.dumps(shared_line)))
    source = {"scope": "release", "key": "withdrawal", "revision": "r2", "role": "user"}
    original = {"source": source, "start": 43, "end": 74, "text": "Withdraw 3.13 for staging only."}
    assert citation == {
        "scope": "release", "revision": 2, "key": "python", "action": "revoke",
        "decision": {"source": source, "start": 43, "end": 56, "text": "Withdraw 3.13"},
        "original": original,
    }
    assert posts == [] and not (tmp_path / "chat.sqlite").exists()
    assert before.revision == 3 and rules.load("release") == before

    passage = citation["original"]
    pin = {**passage["source"], "start": passage["start"], "end": passage["end"]}
    cli = "import runpy; runpy.run_module('plaino.cli', run_name='__main__')"
    answer = "Staging only; current Python 3.14."
    replies.append(sse_reply(sse_wire(stream_events(answer))))
    first = history(
        cli, *chat_args(base_url), "--evidence-archive", "archive.sqlite", "--evidence-scope",
        "release", "--archive-evidence", json.dumps(pin), "--max-evidence-bytes", "31", QUESTION,
    )
    assert first == answer + "\n"
    print(first, end="")
    assert len(posts) == 1
    replies.append(sse_reply(sse_wire(stream_events("Python 3.14."))))
    second = history(cli, *chat_args(base_url), "And today?")
    assert second == "Python 3.14.\n"
    print(second, end="")

    envelope = json.dumps({"kind": "evidence", **original}, separators=(",", ":"))
    expected = []
    for messages in [[("user", envelope), ("user", QUESTION)],
                     [("user", QUESTION), ("assistant", answer), ("user", "And today?")]]:
        expected.append({
            "model": "fixture", "instructions": "Use Python 3.14", "stream": True,
            "input": [{"role": role, "content": [{"type": "input_text", "text": text}]}
                      for role, text in messages],
        })
    assert [post["path"] for post in posts] == ["/governed/v1/responses"] * 2
    assert [post["body"] for post in posts] == expected
    with closing(sqlite3.connect(tmp_path / "chat.sqlite")) as database:
        rows = database.execute(
            "SELECT request_json, response_json FROM turns WHERE session_id='later' ORDER BY rowid"
        ).fetchall()
        assert database.execute(
            "SELECT count(*) FROM events WHERE session_id='later' AND kind='published'"
        ).fetchone() == (2,)
    saved = [json.loads(request) for request, _ in rows]
    assert [item["request"] for item in saved] == expected
    assert [json.loads(response)["messages"] for _, response in rows] == [
        [{"role": "user", "content": QUESTION}, {"role": "assistant", "content": answer}],
        [{"role": "user", "content": "And today?"}, {"role": "assistant", "content": "Python 3.14."}],
    ]
    initial, reopened = [item["context"] for item in saved]
    assert initial["binding"] == reopened["binding"] == {
        "project_scope": "release", "session_scope": "later", "authority_revision": 3,
    }
    assert initial["origins"] == ["governing", "selected", "current_input"]
    assert initial["provenance"][1] == {
        "item_index": 1, "kind": "evidence", "source": source, "start": 43, "end": 74,
        "request_path": ["input", 0, "content", 0, "text"], "request_start": 0,
        "request_end": len(envelope),
    }
    assert reopened["origins"] == ["governing", "recent", "recent", "current_input"]


@pytest.mark.parametrize("history", [(SHARED, "r2", 43)], indirect=True)
def test_installed_host_rejects_unverified_decision_ranges_before_chat(
    tmp_path, history, shared_line, provider,
):
    base_url, posts, _ = provider
    rules = GoverningStore(tmp_path / "rules.sqlite", read_only=True)
    before = rules.load("release")

    def rejected(reason, **changes):
        output = history(
            HOST, json.dumps(shared_line | changes), *chat_args(base_url),
            "--evidence-archive", "archive.sqlite", "--evidence-scope", "release",
            "--max-evidence-bytes", "31", QUESTION,
        )
        print(output, end="")
        assert output.startswith("decision quote rejected: " + reason)

    rejected("ValueError selected range does not contain", start=7, end=35)
    rejected("ValueError selected range does not contain", end=55)
    rejected("ValueError selection exceeds max_selected_bytes", max_selected_bytes=30)
    rejected("ValueError requested key and action", key="Python")
    rejected("ValueError requested key and action", action="adopt")

    def replace_original(replacement):
        with closing(sqlite3.connect(tmp_path / "archive.sqlite")) as database, database:
            assert database.execute(
                "UPDATE plaino_evidence_records SET original_text=? WHERE source_key='withdrawal'",
                (replacement,),
            ).rowcount == 1

    replace_original(SHARED.replace("42.", "43."))
    rejected("StaleSourceError")
    changed = SHARED.replace("Final: Withdraw", "Final: Withhold")
    replace_original(changed)
    rejected("ValueError archived original disagrees", expected_sha256=sha256(changed.encode()).hexdigest())
    assert posts == [] and not (tmp_path / "chat.sqlite").exists()
    assert before.revision == 3 and rules.load("release") == before


def test_approval_requires_the_recorded_occurrence_and_literal_user_text(tmp_path):
    rules = GoverningStore(tmp_path / "rules.sqlite")
    rule = Record(Source("release", "proposal", "1", "assistant"), "Use Python 3.13")
    proposal = propose(rules.load("release"), "python", select(rule, start=0, end=15))
    rules.record_proposal("old", proposal, original_record=rule)
    source = Source("release", "approval", "note:alpha", "user")
    first = "Approve 3.13?\n"
    line = "\u2713 Approve 3.13 for staging only.\r\n"
    record = Record(source, first + line)
    decision = select(record, start=len(first) + 2, end=len(first) + 14)
    rules.adopt("release", "old", expected_revision=0, decision=decision, current_record=rule)
    archive = EvidenceStore(tmp_path / "approval.sqlite", allowed_scopes=["release"])
    archive.archive([record])
    options = dict(scope="release", revision=1, key="python", action="adopt",
                   expected_sha256=sha256(record.text.encode()).hexdigest(),
                   start_line=2, end_line=2, max_selected_bytes=len(line.encode()))
    citation = quote_decision(rules, archive, **options)
    assert citation == DecisionCitation("release", 1, "python", "adopt",
                                        Passage(source, 16, 28, "Approve 3.13"),
                                        Passage(source, 14, len(record.text), line))
    with pytest.raises(FrozenInstanceError):
        citation.action = "revoke"
    identifiers = {name: options[name] for name in (
        "scope", "revision", "key", "action", "expected_sha256",
    )}
    bounds = dict(start=14, end=28)
    approval = quote_decision(rules, archive, **identifiers, **bounds, max_selected_bytes=16)
    assert approval.decision == decision
    assert approval.original == Passage(source, 14, 28, "\u2713 Approve 3.13")
    for budget in (15, None, True, -1, 16.0):
        with pytest.raises(ValueError, match="max_selected_bytes"):
            quote_decision(rules, archive, **identifiers, **bounds, max_selected_bytes=budget)
    for invalid in ({}, {"start": 14}, {"end_line": 2}, bounds | {"start_line": 2},
                    bounds | {"start_line": 2, "end_line": 2}, bounds | {"start": False},
                    bounds | {"start": -1}, bounds | {"end": 13}, bounds | {"end": 100},
                    {"end": 28}, {"start_line": 2}, bounds | {"end": True},
                    bounds | {"start": 14.0}, {"start_line": True, "end_line": 2},
                    {"start_line": 2, "end_line": False}):
        with pytest.raises(ValueError):
            quote_decision(rules, archive, **identifiers, **invalid, max_selected_bytes=64)
    for changes, reason in [
        ({"start_line": 1, "end_line": 1}, "interval"),
        ({"action": "revoke"}, "key and action"), ({"action": "approve"}, "action must"),
        ({"revision": 0}, "positive integer"), ({"revision": True}, "positive integer"),
        ({"end_line": 1}, "start_line"), ({"max_selected_bytes": len(line)}, "max_selected_bytes"),
    ]:
        with pytest.raises(ValueError, match=reason):
            quote_decision(rules, archive, **(options | changes))
    with pytest.raises(KeyError):
        quote_decision(rules, archive, **(options | {"scope": "Release"}))
    denied = EvidenceStore(tmp_path / "approval.sqlite", allowed_scopes=["elsewhere"])
    with pytest.raises(ScopeDeniedError):
        quote_decision(rules, denied, **options)
    other = EvidenceStore(tmp_path / "other.sqlite", allowed_scopes=["release"])
    changed = Record(source, first + line.replace("3.13", "3.14"))
    other.archive([changed])
    changed_digest = sha256(changed.text.encode()).hexdigest()
    with pytest.raises(ValueError, match="decision text"):
        quote_decision(rules, other, **(options | {"expected_sha256": changed_digest}))
    different_role = EvidenceStore(tmp_path / "assistant.sqlite", allowed_scopes=["release"])
    different_role.archive([Record(Source("release", "approval", "note:alpha", "assistant"), record.text)])
    with pytest.raises(SourceConflictError):
        quote_decision(rules, different_role, **options)


def test_partial_multiline_decision_and_nonliteral_identifiers_are_rejected(tmp_path):
    class Folded(str):
        def __eq__(self, other):
            return self.casefold() == other.casefold()

        def __ne__(self, other):
            return not self == other

    rules = GoverningStore(tmp_path / "rules.sqlite")
    archive = EvidenceStore(tmp_path / "archive.sqlite", allowed_scopes=["release"])
    rule = Record(Source("release", "version", "3.13", "user"), "Use Python 3.13")
    approval = Record(Source("release", "decision", "saved", "user"), "Yes, adopt\nfor staging.")
    archive.archive([approval])
    proposal = propose(rules.load("release"), "python", select(rule, start=0, end=len(rule.text)))
    rules.record_proposal("version", proposal, original_record=rule)
    decision = select(approval, start=5, end=len(approval.text))
    rules.adopt("release", "version", expected_revision=0, current_record=rule, decision=decision)
    options = dict(scope="release", revision=1, key="python", action="adopt",
                   expected_sha256=sha256(approval.text.encode()).hexdigest(),
                   start_line=1, end_line=2, max_selected_bytes=64)
    assert quote_decision(rules, archive, **options).decision == decision
    for changes in ({"end_line": 1}, {"start_line": 2}):
        with pytest.raises(ValueError, match="interval"):
            quote_decision(rules, archive, **(options | changes))
    for changes in ({"key": Folded("Python")}, {"action": Folded("ADOPT")}):
        with pytest.raises(ValueError, match="action"):
            quote_decision(rules, archive, **(options | changes))
