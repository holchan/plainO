"""Explicit anonymous composition through the ordinary and installed CLI."""

from contextlib import closing
import json
import os
import sqlite3
import subprocess
import sys

import pytest

from plaino.cli import main
from plaino.context import Record, Source
from plaino.evidence_store import EvidenceStore
from test_cli import (
    KEY, adopt_cli_rule, completed, installed_cli, provider, saved_state_snapshot,
    sse_reply, sse_wire, stream_events,
)


@pytest.fixture
def installed_terminal(installed_cli):
    destination, target = installed_cli
    bootstrap = (
        f"import sys,runpy;sys.path.insert(0,{str(target)!r});"
        "runpy.run_module('plaino.cli',run_name='__main__')"
    )

    def run(*options, input="", credential=None):
        environment = {name: value for name, value in os.environ.items()
                       if name not in ("OPENAI_API_KEY", "CHAT_KEY")}
        if credential is not None:
            environment["CHAT_KEY"] = credential
        return subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-W", "error", "-c", bootstrap,
             *map(str, options)],
            cwd=destination, env=environment, input=input, capture_output=True,
            encoding="utf-8", timeout=20,
        )

    return run


@pytest.mark.parametrize("mode", [[], ["--durable-stream"]])
def test_product_default_requires_key_before_state_or_http(installed_terminal, provider, tmp_path, mode):
    state = tmp_path / "uncreated.sqlite"
    result = installed_terminal(
        "--model", "fixture-model", "--base-url", provider[0], "--state", state, *mode, "Hello?",
    )
    assert result.returncode == 2 and result.stdout == ""
    assert "set the credential environment variable" in result.stderr
    assert not state.exists() and provider[1] == []


@pytest.mark.parametrize("mode", [[], ["--stream"], ["--durable-stream"]])
def test_anonymous_skips_key_lookup_and_preserves_text(provider, tmp_path, monkeypatch, capsys, mode):
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    lookup = os.environ.get

    def reject_key_lookup(name, *args):
        if name == "OPENAI_API_KEY":
            raise AssertionError("anonymous mode must not look up a credential")
        return lookup(name, *args)

    monkeypatch.setattr(os.environ, "get", reject_key_lookup)
    text = "Caf\u00e9 \U0001f680."
    provider[2].append(sse_reply(sse_wire(stream_events("Caf\u00e9 ", "\U0001f680."))) if mode
                       else completed(text))
    state = tmp_path / "chat.sqlite"
    assert main([
        "--anonymous", "--model", "fixture-model", "--base-url", provider[0],
        "--state", str(state), *mode, "Question?",
    ]) == 0
    output = capsys.readouterr()
    assert (output.out, output.err) == (text + "\n", "")
    assert len(provider[1]) == 1
    assert provider[1][0]["authorization"] is None
    assert provider[1][0]["body"]["stream"] is bool(mode)
    assert KEY.encode() not in state.read_bytes()


def test_anonymous_and_explicit_credential_selection_are_exclusive(provider, tmp_path, capsys):
    state = tmp_path / "uncreated.sqlite"
    with pytest.raises(SystemExit) as error:
        main(["--anonymous", "--api-key-env", KEY, "--state", str(state), "Question?"])
    assert error.value.code == 2
    output = capsys.readouterr()
    assert output.out == "" and KEY not in output.err
    assert not state.exists() and provider[1] == []


@pytest.mark.parametrize("mode", [[], ["--stream"], ["--durable-stream"]])
def test_product_key_backed_modes_still_authorize_and_redact(
    installed_terminal, provider, tmp_path, mode,
):
    provider[2].append(sse_reply(sse_wire(stream_events("Echo: " + KEY[:10], KEY[10:] + ".")))
                       if mode else completed("Echo: " + KEY + "."))
    state = tmp_path / "keyed.sqlite"
    result = installed_terminal(
        "--model", "fixture-model", "--base-url", provider[0], "--api-key-env", "CHAT_KEY",
        "--state", state, *mode, "Safe question?", credential=KEY,
    )
    assert (result.returncode, result.stdout, result.stderr) == (0, "Echo: [redacted].\n", "")
    assert len(provider[1]) == 1 and provider[1][0]["authorization"] == "Bearer " + KEY
    assert KEY.encode() not in state.read_bytes()


def test_product_cli_anonymous_loopback_reopens_and_fences_interrupted_session(
    installed_terminal, provider, tmp_path,
):
    state, rules, archive = (tmp_path / name for name in ("chat.sqlite", "rules.sqlite", "originals.sqlite"))
    adopt_cli_rule(rules, "Use Python 3.13")
    EvidenceStore(archive, allowed_scopes=["old-chat", "private"]).archive([
        Record(Source("old-chat", "python", "rev-1", "user"), "Prior: Use Python 3.13!"),
        Record(Source("private", "unrelated", "rev-1", "user"), "UNSELECTED-PRIVATE-BODY"),
    ])
    pin = {"scope": "old-chat", "key": "python", "revision": "rev-1", "role": "user",
           "start": 7, "end": 22}
    options = [
        "--anonymous", "--model", "fixture-model", "--base-url", provider[0],
        "--durable-stream", "--state", state, "--governing-state", rules,
        "--project-scope", "catalogue", "--evidence-archive", archive,
        "--evidence-scope", "old-chat", "--archive-evidence", json.dumps(pin),
    ]
    provider[2].append(sse_reply(sse_wire(stream_events("Prior answer: 3.13."))))
    first = installed_terminal(*options, "First?")
    assert (first.returncode, first.stdout, first.stderr) == (0, "Prior answer: 3.13.\n", "")
    assert len(provider[1]) == 1

    adopt_cli_rule(rules, "Use Python 3.14")
    EvidenceStore(archive, allowed_scopes=["old-chat"]).archive([
        Record(Source("old-chat", "python", "rev-2", "user"), "Use Python 3.99"),
    ])
    archive_before = archive.read_bytes()
    provider[2].append(sse_reply(sse_wire(stream_events("Current answer: ", "3.14."))))
    second = installed_terminal(*options, "Which version now?")
    assert (second.returncode, second.stdout, second.stderr) == (0, "Current answer: 3.14.\n", "")
    print(second.stdout, end="")
    assert len(provider[1]) == 2

    source = {name: pin[name] for name in ("scope", "key", "revision", "role")}
    envelope = json.dumps({"kind": "evidence", "source": source, "start": 7, "end": 22,
                           "text": "Use Python 3.13"}, separators=(",", ":"))

    def message(role, text):
        return {"role": role, "content": [{"type": "input_text", "text": text}]}

    expected = [
        {"model": "fixture-model", "stream": True, "instructions": "Use Python 3.13",
         "input": [message("user", envelope), message("user", "First?")]},
        {"model": "fixture-model", "stream": True, "instructions": "Use Python 3.14",
         "input": [message("user", envelope), message("user", "First?"),
                   message("assistant", "Prior answer: 3.13."), message("user", "Which version now?")]},
    ]
    assert [post["body"] for post in provider[1]] == expected
    assert all(post["authorization"] is None and post["path"] == "/v1/responses" for post in provider[1])
    with closing(sqlite3.connect(state)) as connection:
        assert connection.execute("SELECT COUNT(*) FROM turns WHERE response_json IS NOT NULL").fetchone() == (2,)
        proposals = [json.loads(row[0]) for row in connection.execute("SELECT request_json FROM turns ORDER BY rowid")]
        for index, proposal in enumerate(proposals):
            context = proposal["context"]
            assert context["binding"] == {"project_scope": "catalogue", "session_scope": "chat",
                                           "authority_revision": index + 1}
            assert context["request"] == {name: value for name, value in expected[index].items() if name != "stream"}
            assert context["origins"] == ["governing", "selected", *(["recent"] * (index * 2)), "current_input"]
            assert context["provenance"][1] == {
                "item_index": 1, "kind": "evidence", "source": source, "start": 7, "end": 22,
                "request_path": ["input", 0, "content", 0, "text"], "request_start": 0,
                "request_end": len(envelope),
            }
        assert connection.execute("SELECT COUNT(*) FROM effects").fetchone() == (4,)
        assert connection.execute("SELECT COUNT(*) FROM effects WHERE result_json IS NULL").fetchone() == (0,)

    partial_events = stream_events("Partial anonymous output.")[:-1]
    provider[2].append(sse_reply(sse_wire(partial_events)))
    stopped = installed_terminal(*options, input="Interrupted?\nNever submit this successor\n")
    assert (stopped.returncode, stopped.stdout) == (1, "Partial anonymous output.")
    assert "displayed text is partial" in stopped.stderr and "No automatic retry" in stopped.stderr
    assert len(provider[1]) == 3 and provider[1][-1]["authorization"] is None
    with closing(sqlite3.connect(state)) as connection:
        assert connection.execute("SELECT COUNT(*) FROM turns").fetchone() == (3,)
        assert connection.execute("SELECT COUNT(*) FROM turns WHERE response_json IS NOT NULL").fetchone() == (2,)
        publications = connection.execute("SELECT role, content FROM messages ORDER BY message_id").fetchall()
        assert [role for role, content in publications] == ["assistant", "assistant"]
        assert [json.loads(content)["messages"] for role, content in publications] == [
            [{"role": "user", "content": "First?"}, {"role": "assistant", "content": "Prior answer: 3.13."}],
            [{"role": "user", "content": "Which version now?"}, {"role": "assistant", "content": "Current answer: 3.14."}],
        ]
        observation = json.loads(connection.execute(
            "SELECT tool_call_json FROM effects ORDER BY rowid DESC LIMIT 1",
        ).fetchone()[0])["arguments"]["observation"]
        assert observation["terminal_status"] is None
        assert observation["raw_evidence"] == partial_events
        unknown_ids = [row[0] for row in connection.execute(
            "SELECT effect_id FROM effects WHERE result_json IS NULL ORDER BY rowid",
        )]

    before = saved_state_snapshot(state)
    inspection = installed_terminal("--state", state, "--durable-stream", "--state-status")
    assert inspection.returncode == 0 and inspection.stderr == ""
    turns = json.loads(inspection.stdout)["turns"]
    assert [turn["status"] for turn in turns] == ["published", "published", "needs_reconciliation"]
    assert [effect["status"] for effect in turns[-1]["effects"]] == ["unknown", "unknown", "observed"]
    assert [effect["effect_id"] for effect in turns[-1]["effects"][:2]] == unknown_ids
    blocked = installed_terminal(*options, "Do not send after restart")
    assert blocked.returncode == 1 and blocked.stdout == ""
    assert "retained outcomes require inspection; no work sent" in blocked.stderr
    assert "needs_reconciliation" in blocked.stderr
    assert json.loads(blocked.stderr.splitlines()[-1]) == json.loads(inspection.stdout)
    assert len(provider[1]) == 3 and saved_state_snapshot(state) == before
    assert archive.read_bytes() == archive_before
    for path in (state, rules):
        content = path.read_bytes()
        assert KEY.encode() not in content and b"Authorization" not in content
        assert b"UNSELECTED-PRIVATE-BODY" not in content and b"3.99" not in content
