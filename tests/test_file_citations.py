from contextlib import closing
from copy import deepcopy
from dataclasses import asdict
import hashlib
import inspect
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from unittest.mock import patch

import pytest

from plaino.context import Record, Source
from plaino.evidence_store import EvidenceStore
from plaino.file_citations import compare_submitted_file_quote
from plaino.file_tools import ScopedFiles
from plaino.store import TurnStore
from test_cli import (
    adopt_cli_rule, installed_cli, provider, saved_state_snapshot, sse_reply, sse_wire, stream_events,
)


def _revision(raw):
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def _run_installed(target, root, program, *arguments):
    bootstrap = f"import sys; sys.path.insert(0, {str(target)!r})\n"
    result = subprocess.run(
        [sys.executable, "-I", "-S", "-B", "-W", "error", "-c", bootstrap + program, *arguments],
        cwd=root, env={**os.environ, "QUOTE_KEY": "fixture-quote-key"},
        capture_output=True, text=True, encoding="utf-8", timeout=20,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stderr == ""
    return result.stdout.strip()


def _publish(target, root, provider, *extra):
    endpoint, posts, replies = provider
    replies.append(sse_reply(sse_wire(stream_events("Noted."))))
    setup = inspect.getsource(adopt_cli_rule) + "\nadopt_cli_rule('rules.sqlite', 'Check versions.')"
    _run_installed(target, root, setup)
    answer = _run_installed(
        target, root, "import runpy; runpy.run_module('plaino.cli', run_name='__main__')",
        "--durable-stream", "--state", "quotes.sqlite", "--session-id", "chat",
        "--governing-state", "rules.sqlite", "--project-scope", "catalogue",
        "--evidence-root", ".", "--evidence", "version.txt:7:11", *extra,
        "--model", "quote-model", "--api-key-env", "QUOTE_KEY", "--base-url", endpoint, "Which version?",
    )
    assert answer == "Noted." and len(posts) == 1
    return posts[0]["body"]


def _compare_in_host(turn_id, revision):
    from dataclasses import asdict
    import json

    from plaino.file_citations import compare_submitted_file_quote
    from plaino.store import TurnStore

    with TurnStore("quotes.sqlite", read_only=True) as store:
        row, = store.recovery_page("chat", limit=1, max_effects=2, max_bytes=100_000)["rows"]
    result = compare_submitted_file_quote(
        row, session_id="chat", turn_id=turn_id, item_index=1,
        allowed_root=".", path="version.txt", revision=revision, start=7, end=11,
        max_items=3, max_envelope_bytes=4096, max_selected_bytes=4,
    )
    print(json.dumps({"matches": result.matches, **asdict(result)}))


def test_installed_cli_quote_and_live_file_diverge(tmp_path, installed_cli, provider):
    _, target = installed_cli
    version = tmp_path / "version.txt"
    state = tmp_path / "quotes.sqlite"
    original = b"python=3.13\n"
    version.write_bytes(original)
    body = _publish(target, tmp_path, provider)
    assert body["instructions"] == "Check versions." and body["stream"] is True
    evidence, question = body["input"]
    assert question["content"][0]["text"] == "Which version?"
    source = {"scope": tmp_path.resolve().as_uri(), "key": "version.txt", "role": "tool",
              "revision": _revision(original)}
    submitted = {"source": source, "start": 7, "end": 11, "text": "3.13"}
    assert json.loads(evidence["content"][0]["text"]) == {"kind": "evidence", **submitted}
    before = saved_state_snapshot(state)
    with closing(sqlite3.connect(state.as_uri() + "?mode=ro", uri=True)) as database:
        (turn_id,), = database.execute(
            "SELECT turn_id FROM events WHERE session_id='chat' AND kind='published'"
        )

    def compare(raw, text, matches):
        version.write_bytes(raw)
        program = inspect.getsource(_compare_in_host) + "\n_compare_in_host(*sys.argv[1:])"
        result = json.loads(_run_installed(target, tmp_path, program, turn_id, source["revision"]))
        assert result == {
            "matches": matches, "submitted": submitted,
            "current": {"source": {**source, "revision": _revision(raw)},
                        "start": 7, "end": 11, "text": text},
        }
        assert version.read_bytes() == raw
        assert saved_state_snapshot(state) == before
        assert len(provider[1]) == 1
        return result

    next_version = b"python=3.14\n"
    unchanged = compare(original + original, "3.13", True)
    changed = compare(next_version + original, "3.14", False)
    compare(original + next_version, "3.13", True)
    with closing(sqlite3.connect(state.as_uri() + "?mode=ro", uri=True)) as database:
        assert database.execute(
            "SELECT count(*) FROM events WHERE session_id='chat' AND kind='published'"
        ).fetchone() == (1,)
    print(f"unchanged-range={unchanged['current']['text']}")
    print(f"changed-range={changed['submitted']['text']}->{changed['current']['text']}")


def _compare_sessions_in_host(first_turn, second_turn, original, current):
    from dataclasses import asdict
    import json
    from unittest.mock import patch

    from plaino.file_citations import compare_submitted_file_quote
    from plaino.file_tools import ScopedFiles
    from plaino.store import TurnStore

    class HostLabel(str):
        def __eq__(self, other):
            return self.casefold() == other.casefold()

        def __ne__(self, other):
            return not self == other

        def __str__(self):
            return self.lower()

    with TurnStore("citations.sqlite", read_only=True) as store:
        rows = {}
        for session in ("ci", "CI"):
            rows[session], = store.recovery_page(session, limit=1, max_effects=2, max_bytes=100_000)["rows"]

    def compare(row, session, turn, revision):
        return compare_submitted_file_quote(
            row, session_id=session, turn_id=turn, item_index=1,
            allowed_root=".", path="version.txt", revision=revision, start=7, end=11,
            max_items=3, max_envelope_bytes=4096, max_selected_bytes=4,
        )

    changed_turn = first_turn.upper()
    assert changed_turn != first_turn
    results = {}
    with (
        patch.object(ScopedFiles, "inspect_file", autospec=True, side_effect=ScopedFiles.inspect_file) as inspections,
        patch.object(ScopedFiles, "_open", autospec=True, side_effect=ScopedFiles._open) as opens,
    ):
        for label in (str, HostLabel):
            for session, turn in ((label("CI"), first_turn), ("ci", label(changed_turn))):
                try:
                    result = compare(rows["ci"], session, turn, original)
                except ValueError:
                    continue
                raise AssertionError(f"accepted {session!r}, {turn!r}: {result}")
        assert inspections.call_count == opens.call_count == 0
        for session, turn, revision in (("ci", first_turn, original), ("CI", second_turn, current)):
            plain = compare(rows[session], session, turn, revision)
            wrapped = compare(rows[session], HostLabel(session), HostLabel(turn), revision)
            assert plain == wrapped and plain.matches == wrapped.matches
            results[session] = {"matches": plain.matches, **asdict(plain)}
        assert inspections.call_count == 4 and opens.call_count > 0
    print(json.dumps(results))


def test_installed_compare_only_literal_session_and_turn(tmp_path, installed_cli, provider):
    _, target = installed_cli
    endpoint, posts, replies = provider
    version = tmp_path / "version.txt"
    state = tmp_path / "citations.sqlite"
    original = b"python=3.13\n"
    current = b"python=3.14\n"
    first_question = "Which version did ci start with?"
    second_question = "Which version is selected for CI?"
    second_answer = "CI selected 3.14."
    follow_up = "What does CI run?"

    def ask(session, question, reply, *evidence):
        replies.append(sse_reply(sse_wire(stream_events(reply))))
        program = "import runpy; runpy.run_module('plaino.cli', run_name='__main__')"
        if session == "ci":
            program = ("import uuid\ngenerate = uuid.uuid4\n"
                       "uuid.uuid4 = lambda: uuid.UUID('a' + generate().hex[1:])\n" + program)
        answer = _run_installed(
            target, tmp_path, program, "--durable-stream", "--state", state.name, "--session-id", session,
            "--governing-state", "rules.sqlite", "--project-scope", "catalogue", *evidence,
            "--model", "quote-model", "--api-key-env", "QUOTE_KEY", "--base-url", endpoint, question,
        )
        assert answer == reply
        return answer

    def passage(raw):
        source = {"scope": tmp_path.resolve().as_uri(), "key": version.name, "role": "tool",
                  "revision": _revision(raw)}
        return {"source": source, "start": 7, "end": 11, "text": raw[7:11].decode()}

    for session, raw, question, reply in (("ci", original, first_question, "ci started with 3.13."),
                                          ("CI", current, second_question, second_answer)):
        rule = "Use Python " + passage(raw)["text"]
        setup = inspect.getsource(adopt_cli_rule) + "\nadopt_cli_rule('rules.sqlite', sys.argv[1])"
        _run_installed(target, tmp_path, setup, rule)
        version.write_bytes(raw)
        ask(session, question, reply, "--evidence-root", ".", "--evidence", "version.txt:7:11",
            "--max-evidence-bytes", "4")
        body = posts[-1]["body"]
        assert body["instructions"] == rule
        evidence, prompt = body["input"]
        assert json.loads(evidence["content"][0]["text"]) == {"kind": "evidence", **passage(raw)}
        assert prompt["content"][0]["text"] == question

    before = saved_state_snapshot(state)
    with closing(sqlite3.connect(state.as_uri() + "?mode=ro", uri=True)) as database:
        turns = dict(database.execute("SELECT session_id, turn_id FROM events WHERE kind='published'"))
    program = inspect.getsource(_compare_sessions_in_host) + "\n_compare_sessions_in_host(*sys.argv[1:])"
    results = json.loads(_run_installed(target, tmp_path, program, turns["ci"], turns["CI"],
                                        _revision(original), _revision(current)))
    assert results == {
        "ci": {"matches": False, "submitted": passage(original), "current": passage(current)},
        "CI": {"matches": True, "submitted": passage(current), "current": passage(current)},
    }
    assert saved_state_snapshot(state) == before
    assert version.read_bytes() == current
    assert [post["path"] for post in posts] == ["/v1/responses"] * 2
    print("wrong session and turn rejected; " + "; ".join(
        f"{session}={result['submitted']['text']}->{result['current']['text']}"
        for session, result in results.items()
    ))

    answer = ask("CI", follow_up, "CI runs 3.14.")
    assert [post["path"] for post in posts] == ["/v1/responses"] * 3
    assert posts[2]["body"] == {
        "model": "quote-model", "stream": True, "instructions": "Use Python 3.14",
        "input": [{"role": role, "content": [{"type": "input_text", "text": text}]}
                  for role, text in (("user", second_question), ("assistant", second_answer), ("user", follow_up))],
    }
    with closing(sqlite3.connect(state.as_uri() + "?mode=ro", uri=True)) as database:
        assert dict(database.execute(
            "SELECT session_id, count(*) FROM events WHERE kind='published' GROUP BY session_id"
        )) == {"ci": 1, "CI": 2}
        assert database.execute(
            "SELECT json_extract(request_json,'$.request.instructions') FROM turns "
            "WHERE session_id='CI' ORDER BY rowid DESC LIMIT 1"
        ).fetchone() == ("Use Python 3.14",)
    assert version.read_bytes() == current
    print(answer)


@pytest.fixture
def publication(tmp_path, installed_cli, provider):
    raw = "\U0001f40d\r\nver=3.13\n".encode()
    version = tmp_path / "version.txt"
    version.write_bytes(raw)
    scope = tmp_path.resolve().as_uri()
    source = Source(scope, "version.txt", _revision(raw), "user")
    archive = EvidenceStore(tmp_path / "archive.sqlite", allowed_scopes=[scope])
    archive.archive([Record(source, raw.decode())])
    pin = json.dumps({**asdict(source), "start": 7, "end": 11})
    _publish(installed_cli[1], tmp_path, provider, "--evidence-archive", "archive.sqlite",
             "--evidence-scope", scope, "--archive-evidence", pin)
    with TurnStore(tmp_path / "quotes.sqlite", read_only=True) as store:
        row, = store.recovery_page("chat", limit=1, max_effects=2, max_bytes=100_000)["rows"]
    options = dict(session_id="chat", turn_id=row["turn_id"], item_index=1, allowed_root=tmp_path,
                   path="version.txt", revision=_revision(raw), start=7, end=11)
    return row, options, version


def test_only_the_approved_file_occurrence_can_open_a_source(publication, monkeypatch, tmp_path):
    row, options, version = publication
    other = tmp_path / "other"
    other.mkdir()
    (other / version.name).write_bytes(version.read_bytes())
    (tmp_path / "other.txt").write_bytes(version.read_bytes())

    def forbidden(*args):
        pytest.fail("opened a source before validating the submitted quote")

    monkeypatch.setattr(ScopedFiles, "_open", forbidden)
    for mismatch in (
        {"session_id": None}, {"turn_id": 12},
        {"session_id": "elsewhere"}, {"turn_id": "other"}, {"item_index": 0},
        {"item_index": 2}, {"item_index": 3}, {"allowed_root": other},
        {"path": "other.txt"}, {"path": "../version.txt"}, {"revision": _revision(b"different")},
        {"start": 7.0}, {"end": True}, {"start": 8}, {"end": 6}, {"end": 7},
        {"max_selected_bytes": 3}, {"max_envelope_bytes": 20}, {"max_items": 3},
    ):
        with pytest.raises(ValueError):
            compare_submitted_file_quote(row, **{**options, **mismatch})
    malformed = deepcopy(row)
    malformed["request"]["context"]["provenance"][1]["start"] = 7.0
    with pytest.raises(ValueError):
        compare_submitted_file_quote(malformed, **options)


def _link_directory(link, target):
    if os.name == "nt":
        import _winapi
        _winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target, target_is_directory=True)


def _redirect_project(project, release):
    project.rename(project.with_name("previous"))
    _link_directory(project, release)


def test_project_switch_during_setup_rejected_before_inspection(tmp_path, installed_cli, provider, monkeypatch):
    project = tmp_path / "project"
    release = tmp_path / "release"
    project.mkdir()
    release.mkdir()
    original = b"python=3.13\n"
    (project / "version.txt").write_bytes(original)
    (release / "version.txt").write_bytes(b"python=8.88\n")
    _publish(installed_cli[1], project, provider)
    with TurnStore(project / "quotes.sqlite", read_only=True) as store:
        row, = store.recovery_page("chat", limit=1, max_effects=2, max_bytes=100_000)["rows"]

    configure = ScopedFiles.__init__
    inspect_file = ScopedFiles.inspect_file
    inspections = []

    def switch_project(files, allowed_root, **limits):
        _redirect_project(project, release)
        configure(files, allowed_root, **limits)

    def record_inspection(files, path):
        inspections.append(path)
        return inspect_file(files, path)

    monkeypatch.setattr(ScopedFiles, "__init__", switch_project)
    monkeypatch.setattr(ScopedFiles, "inspect_file", record_inspection)
    with pytest.raises(ValueError, match="approved file quote"):
        result = compare_submitted_file_quote(
            row, session_id="chat", turn_id=row["turn_id"], item_index=1, allowed_root=project,
            path="version.txt", revision=_revision(original), start=7, end=11,
        )
        pytest.fail(f"returned a quote from the switched project: {result.current.text}")
    assert project.samefile(release)
    assert inspections == []


@pytest.fixture
def nested_publication(tmp_path, installed_cli, provider):
    project = tmp_path / "catalogue"
    root = project / "data"
    release = tmp_path / "release"
    root.mkdir(parents=True)
    (release / "data").mkdir(parents=True)
    original = b"python=3.13\n"
    (root / "version.txt").write_bytes(original)
    (release / "data" / "version.txt").write_bytes(b"python=3.14\n")
    _publish(installed_cli[1], root, provider)
    with TurnStore(root / "quotes.sqlite", read_only=True) as store:
        row, = store.recovery_page("chat", limit=1, max_effects=2, max_bytes=100_000)["rows"]
    return project, release, row, original


def test_same_name_rotation_after_first_resolution(nested_publication, tmp_path, monkeypatch):
    project, release, row, original = nested_publication
    selected = tmp_path / "selected"
    previous = tmp_path / "previous"
    _link_directory(selected, project / "data")
    initial = selected.stat()
    resolve = Path.resolve
    inspect_file = ScopedFiles.inspect_file
    read_file = ScopedFiles.read_file
    calls = []

    def rotate_after_resolution(path, *, strict=False):
        resolved = resolve(path, strict=strict)
        if path == selected and not previous.exists():
            project.rename(previous)
            selected.rename(tmp_path / "old-link")
            _link_directory(selected, previous / "data")
            release.rename(project)
        return resolved

    def record_inspection(files, path):
        calls.append("inspect")
        return inspect_file(files, path)

    def record_read(files, *args, **kwargs):
        calls.append("read")
        return read_file(files, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", rotate_after_resolution)
    monkeypatch.setattr(ScopedFiles, "inspect_file", record_inspection)
    monkeypatch.setattr(ScopedFiles, "read_file", record_read)
    with pytest.raises(ValueError, match="approved file quote"):
        result = compare_submitted_file_quote(
            row, session_id="chat", turn_id=row["turn_id"], item_index=1, allowed_root=selected,
            path="version.txt", revision=_revision(original), start=7, end=11,
        )
        pytest.fail(f"returned {result} after directory rotation; calls={calls}")
    assert os.path.samestat(initial, selected.stat())
    assert selected.samefile(previous / "data")
    assert (selected / "version.txt").read_bytes() == original
    assert (project / "data" / "version.txt").read_bytes() == b"python=3.14\n"
    assert calls == []


@pytest.mark.parametrize("change", ["redirect", "replace", "remove"])
def test_nested_root_changes_during_configuration(tmp_path, nested_publication, monkeypatch, change):
    project, release, row, original = nested_publication
    root = project / "data"

    configure = ScopedFiles.__init__
    resolve = Path.resolve
    inspect_file = ScopedFiles.inspect_file
    inspections = []

    def switch_after_resolution(path, *, strict=False):
        resolved = resolve(path, strict=strict)
        if change == "redirect":
            _redirect_project(project, release)
        elif change == "replace":
            project.rename(tmp_path / "previous")
            release.rename(project)
        return resolved

    def configure_during_change(files, allowed_root, **limits):
        with monkeypatch.context() as timing:
            timing.setattr(Path, "resolve", switch_after_resolution)
            configure(files, allowed_root, **limits)
        if change == "remove":
            project.rename(tmp_path / "previous")

    def record_inspection(files, path):
        inspections.append(path)
        return inspect_file(files, path)

    monkeypatch.setattr(ScopedFiles, "__init__", configure_during_change)
    monkeypatch.setattr(ScopedFiles, "inspect_file", record_inspection)
    with pytest.raises(ValueError, match="approved file quote"):
        result = compare_submitted_file_quote(
            row, session_id="chat", turn_id=row["turn_id"], item_index=1, allowed_root=root,
            path="version.txt", revision=_revision(original), start=7, end=11,
        )
        pytest.fail(f"returned a result after changing the containing project: {result}")
    assert (tmp_path / "previous" / "data" / "version.txt").read_bytes() == original
    assert inspections == []


def test_edit_after_inspection_returns_only_stale_revision(publication, monkeypatch):
    row, options, version = publication
    inspect_file = ScopedFiles.inspect_file

    def edit_after_inspection(files, path):
        inspected = inspect_file(files, path)
        version.write_bytes(version.read_bytes().replace(b"3.13", b"3.14"))
        return inspected

    monkeypatch.setattr(ScopedFiles, "inspect_file", edit_after_inspection)
    with patch.object(ScopedFiles, "_open", autospec=True, side_effect=ScopedFiles._open) as opens:
        result = compare_submitted_file_quote(row, **options)
    assert opens.call_count == 2
    assert set(result) == {"error"}
    assert set(result["error"]) == {"code", "message"}
    assert result["error"]["code"] == "stale_revision"


def test_live_character_range_and_byte_limits_are_independent(publication):
    row, options, version = publication
    before = deepcopy(row)
    version.write_bytes("\U0001f40d\r\nver=3.1\u00e9\n".encode())
    result = compare_submitted_file_quote(row, **options, max_selected_bytes=5)
    assert not result.matches and (result.submitted.text, result.current.text) == ("3.13", "3.1\u00e9")
    oversized = compare_submitted_file_quote(row, **options, max_selected_bytes=4)
    assert oversized["error"]["code"] == "read_too_large"
    limited = compare_submitted_file_quote(row, **options, max_source_bytes=10)
    assert limited["error"]["code"] == "source_too_large"
    version.write_bytes(b"python=3")
    assert compare_submitted_file_quote(row, **options)["error"]["code"] == "invalid_range"
    version.unlink()
    assert compare_submitted_file_quote(row, **options)["error"]["code"] == "not_found"
    assert row == before
