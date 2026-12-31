"""Exercise the host in fresh processes against a clean, isolated wheel install."""

import json
from pathlib import Path
from shutil import copyfile

import pytest

from plaino.context import Record, Source
from plaino.evidence_store import EvidenceStore
from plaino.governing_state import GoverningStore
from test_cli import installed_cli, installed_quote_host


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "corrected_decision.py"
LAB = {"revision": 1, "instructions": ["Use hosted storage."]}


@pytest.fixture
def installed_example(installed_quote_host, tmp_path):
    def run(*arguments):
        output = installed_quote_host(
            "import runpy\nrunpy.run_path(sys.argv.pop(1), run_name='__main__')",
            EXAMPLE, "--state-dir", tmp_path, *arguments,
        )
        return json.loads(output)

    return run, tmp_path


def captured(report, directory, *, quote=False, compare=True):
    body = (directory / "request.json").read_bytes()
    assert body == report["wire"].encode("utf-8")
    assert len(body) == report["request_bytes"]
    payload = json.loads(body)
    prompt = "What changed about storage?" if quote else "Which storage should the catalogue use?"
    assert payload["input"][-1] == {
        "role": "user", "content": [{"type": "input_text", "text": prompt}],
    }
    assert payload["model"] == "offline-script"
    assert payload["stream"] is False
    assert b"Unrelated historical note" not in body
    if not compare:
        assert "full_history_request_bytes" not in report
        assert not (directory / "full-history-request.json").exists()
        return payload

    baseline = (directory / "full-history-request.json").read_bytes()
    assert len(baseline) == report["full_history_request_bytes"]
    assert len(body) < len(baseline)
    full = json.loads(baseline)
    assert payload["instructions"] == full["instructions"]
    assert payload["model"] == full["model"]
    assert full["stream"] is False
    assert payload["input"][-1] == full["input"][-1]
    history = [json.loads(message["content"][0]["text"]) for message in full["input"][:-1]]
    expected = {"suggestion", *(f"notes-{number:02}" for number in range(24))}
    revision = report["scopes"]["catalogue"]["revision"]
    if revision >= 1:
        expected.update(("offline-rule", "correction"))
    if revision == 2:
        expected.add("withdrawal")
    assert sorted(entry["source"]["key"] for entry in history) == sorted(expected)
    assert all(entry["source"]["scope"] == "catalogue" for entry in history)
    assert any("caf\u00e9" in entry["text"] for entry in history)
    archive = EvidenceStore(directory / "archive.sqlite", allowed_scopes=("catalogue",))
    for entry in history:
        original = archive.get(Source(**entry["source"]))
        assert entry["kind"] == "evidence"
        assert (entry["start"], entry["end"], entry["text"]) == (0, len(original.text), original.text)
    return payload


def test_installed_explicit_correction_changes_next_request_not_original(installed_example):
    run, directory = installed_example
    initial = run("init")
    assert initial["scopes"] == {"catalogue": {"revision": 0, "instructions": []}, "lab": LAB}
    before = run("ask", "--compare")
    assert captured(before, directory)["instructions"] == ""
    assert before["citations"] == []
    run("correct")
    current = run("ask", "--compare")
    assert captured(current, directory)["instructions"] == "Keep the catalogue offline."
    assert len(json.loads(current["wire"])["input"]) == 1
    quoted = run("ask", "--quote", "--compare")
    payload = captured(quoted, directory, quote=True)
    assert payload["instructions"] == "Keep the catalogue offline."
    assert quoted["scopes"] == {
        "catalogue": {"revision": 1, "instructions": ["Keep the catalogue offline."]}, "lab": LAB,
    }
    old, decision = [json.loads(message["content"][0]["text"]) for message in payload["input"][:-1]]
    assert old == {
        "kind": "evidence", "source": {"scope": "catalogue", "key": "suggestion",
                                        "revision": "1", "role": "assistant"},
        "start": 0, "end": 21, "text": "Use hosted storage.\r\n",
    }
    assert decision["text"] == "Adopt offline storage for the catalogue.\r\n"
    citation, = quoted["citations"]
    assert (citation["scope"], citation["revision"], citation["key"], citation["action"]) == (
        "catalogue", 1, "storage", "adopt",
    )
    assert citation["original"] == {key: value for key, value in decision.items() if key != "kind"}
    assert citation["decision"]["text"] == "Adopt offline storage for the catalogue."
    assert [entry["kind"] for entry in quoted["provenance"]] == [
        "instruction", "evidence", "evidence", "message",
    ]


def test_installed_counterexample_quotes_cannot_restore_revoked_authority(installed_example):
    run, directory = installed_example
    run("init")
    run("correct")
    run("revoke")
    for options in ((), ("--compare",)):
        quoted = run("ask", "--quote", *options)
        payload = captured(quoted, directory, quote=True, compare=bool(options))
        assert payload["instructions"] == ""
        assert quoted["scopes"] == {"catalogue": {"revision": 2, "instructions": []}, "lab": LAB}
        assert [(entry["revision"], entry["action"]) for entry in quoted["citations"]] == [
            (1, "adopt"), (2, "revoke"),
        ]
        evidence = [json.loads(message["content"][0]["text"]) for message in payload["input"][:-1]]
        assert [entry["text"] for entry in evidence] == [
            "Use hosted storage.\r\n", "Adopt offline storage for the catalogue.\r\n",
            "Withdraw the catalogue storage rule.\r\n",
        ]
        assert all(entry["kind"] == "evidence" for entry in evidence)
        assert all(entry["kind"] != "instruction" for entry in quoted["provenance"])
    archive = EvidenceStore(directory / "archive.sqlite", allowed_scopes=("catalogue",))
    recovered = archive.get(Source("catalogue", "suggestion", "1", "assistant"))
    assert recovered.text == "Use hosted storage.\r\nAn option to consider, not an adopted rule.\r\n"
    rules = GoverningStore(directory / "rules.sqlite", read_only=True)
    assert rules.load("catalogue").current == ()
    assert rules.load("lab").current[0].key == "storage"


def test_installed_quotes_ignore_unadopted_words_and_oversized_history(installed_example):
    run, directory = installed_example
    run("init")
    archive = EvidenceStore(directory / "archive.sqlite", allowed_scopes=("catalogue",))
    archive.archive((
        Record(Source("catalogue", "correction", "1", "user"),
               "Adopt offline storage for the catalogue.\r\nThe lab project is unchanged.\r\n"),
        Record(Source("catalogue", "extra", "1", "document"), "x" * 262144),
    ))
    report = run("ask", "--quote")
    payload = captured(report, directory, quote=True, compare=False)
    assert payload["instructions"] == ""
    assert len(payload["input"]) == 2
    assert json.loads(payload["input"][0]["content"][0]["text"])["text"] == "Use hosted storage.\r\n"
    assert report["scopes"] == {"catalogue": {"revision": 0, "instructions": []}, "lab": LAB}
    assert report["citations"] == []
    run("correct")
    current = captured(run("ask"), directory, compare=False)
    assert current["instructions"] == "Keep the catalogue offline."
    assert len(current["input"]) == 1


def test_installed_changed_unquoted_tail_blocks_submission(installed_example, installed_quote_host):
    run, directory = installed_example
    run("init")
    run("correct")
    changed = directory / "changed"
    changed.mkdir()
    copyfile(directory / "rules.sqlite", changed / "rules.sqlite")
    archive = EvidenceStore(directory / "archive.sqlite", allowed_scopes=("catalogue",))
    counterfeit = EvidenceStore(changed / "archive.sqlite", allowed_scopes=("catalogue",))
    records = archive.records("catalogue", max_records=64, max_archive_bytes=262144)
    counterfeit.archive(Record(record.source, record.text.replace("is unchanged.", "is changed."))
                        for record in records)
    installed_quote_host("""
import runpy
from unittest.mock import patch
from plaino.context_selection import StaleSourceError
from plaino.responses import ResponsesClient
with patch.object(ResponsesClient, 'create') as send:
    try:
        runpy.run_path(sys.argv.pop(1), run_name='__main__')
    except StaleSourceError:
        send.assert_not_called()
    else:
        raise AssertionError('changed unselected original tail was accepted')
""", EXAMPLE, "--state-dir", changed, "ask", "--quote", "--compare")
    state = GoverningStore(changed / "rules.sqlite", read_only=True).load("catalogue")
    assert state.revision == 1
    assert state.instructions[0].text == "Keep the catalogue offline."
    assert not (changed / "request.json").exists()
    assert not (changed / "full-history-request.json").exists()
