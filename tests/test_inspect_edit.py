"""Exercise the installed reader against real local previews and durable attempts."""

from copy import deepcopy
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

if __name__ == "__main__":
    sys.path.insert(0, sys.argv[1])
else:
    import pytest
    from test_cli import installed_cli

from plaino.inspect_edit import main
from plaino.patch_tools import LocalPatchProvider, patch_turn_observer, register_patch_tools
from plaino.session import ToolObservations, TurnRunner
from plaino.store import TurnStore
from plaino.tools import ToolRegistry


def _pending(root, *, repeats=1, conflicting=False, prefix=0):
    target = root / "note.txt"
    target.write_bytes(b"original-private\n")
    patch = LocalPatchProvider(root)
    source = patch.inspect_edit_file("note.txt")["source"]
    request = {"operation_id": "change-1", "path": "note.txt", "identity": source["identity"],
               "revision": source["revision"], "edits": [{"start": 0, "end": 16,
                   "expected": "original-private", "replacement": "proposed-private"}]}
    preview = patch.preview_edit(**request)
    assert preview["status"] == "preview"
    initial = {"model": "scripted-offline", "input": [{"role": "user", "content": "private prompt"}]}
    calls, outputs = [], []
    for index in range(repeats):
        arguments = deepcopy(request)
        if conflicting and index:
            arguments["edits"][0]["replacement"] = "conflicting-private"
        calls.append({"type": "function_call", "status": "completed", "name": "preview_edit",
                      "call_id": f"preview-{index}", "arguments": json.dumps(arguments)})
        plan = patch.preview_edit(**arguments)
        outputs.append({"type": "function_call_output", "call_id": f"preview-{index}",
                        "output": json.dumps(plan)})
    apply = {"type": "function_call", "status": "completed", "name": "apply_edit",
             "call_id": "apply-1", "arguments": json.dumps(request)}
    with TurnStore(root / "edit.sqlite") as store:
        store.create_session("edit")
        for index in range(prefix):
            store.begin_turn("edit", f"unrelated-{index}", {"private": "unrelated-private"})
            store.record_attempt(f"unrelated-{index}", f"unrelated-effect-{index}", {
                "type": "function_call", "call_id": f"unrelated-call-{index}",
                "name": "unrelated", "arguments": '{"private":"unrelated-private"}'})
        store.begin_turn("edit", "selected", initial)
        model = {"type": "model_request", "name": "responses.create", "call_id": "selected:model:0",
                 "arguments": initial}
        store.record_attempt("selected", "first-model", model)
        store.record_observation("selected", "first-model", {"type": "model_response", "response": {
            "id": "response-preview", "status": "completed", "output": calls}})
        for index, (call, output) in enumerate(zip(calls, outputs, strict=True)):
            store.record_attempt("selected", f"preview-effect-{index}", call)
            store.record_observation("selected", f"preview-effect-{index}", output)
        follow = {"model": "scripted-offline", "previous_response_id": "response-preview", "input": outputs}
        store.record_attempt("selected", "second-model", dict(model, call_id="selected:model:1", arguments=follow))
        store.record_observation("selected", "second-model", {"type": "model_response", "response": {
            "id": "response-apply", "status": "completed", "output": [apply]}})
        store.record_attempt("selected", "pending-apply", apply)
    return target


def _crash_pending(root):
    (root / "note.txt").write_bytes(b"original-private\n")
    patch = LocalPatchProvider(root)
    source = patch.inspect_edit_file("note.txt")["source"]
    request = {"operation_id": "change-1", "path": "note.txt", "identity": source["identity"],
               "revision": source["revision"], "edits": [{"start": 0, "end": 16,
                   "expected": "original-private", "replacement": "proposed-private"}]}

    class ScriptedClient:
        rounds = 0

        def create(self, payload):
            self.rounds += 1
            assert self.rounds <= 2
            kind = "preview" if self.rounds == 1 else "apply"
            if self.rounds == 2:
                output, = payload["input"]
                assert json.loads(output["output"])["status"] == "preview"
            return {"id": "response-" + kind, "status": "completed", "output": [{
                "type": "function_call", "status": "completed", "name": kind + "_edit",
                "call_id": kind + "-1", "arguments": json.dumps(request)}]}

    class InterruptedTools(ToolRegistry):
        def dispatch(self, call):
            if call["name"] == "apply_edit":
                row, = store.recovery_page("edit", limit=1, max_effects=4, max_bytes=65536)["rows"]
                assert row["effects"][-1]["status"] == "unknown"
                print(json.dumps({"turn_id": row["turn_id"], "installed": str(Path(sys.modules["plaino"].__file__))}),
                      flush=True)
                os._exit(73)
            return super().dispatch(call)

    observations = ToolObservations()
    tools = InterruptedTools(observe=patch_turn_observer(observations))
    register_patch_tools(tools, patch)
    with TurnStore(root / "edit.sqlite") as store:
        store.create_session("edit")
        TurnRunner(ScriptedClient(), tools=tools, store=store, tool_observations=observations).run(
            "edit", "Preview, then apply the reviewed edit", model="scripted-offline", max_tool_rounds=2)
    raise AssertionError("Missed the pending apply crash window")


if __name__ == "__main__":
    assert Path(sys.modules["plaino"].__file__).resolve().parent == Path(sys.argv[1]) / "plaino"
    _crash_pending(Path(sys.argv[2]))


def _args(root):
    return ["--state", str(root / "edit.sqlite"), "--root", str(root),
            "--session-id", "edit", "--turn-id", "selected"]


def _snapshot(root):
    return {str(path.relative_to(root)): (path.read_bytes(), path.stat().st_mtime_ns, path.stat().st_ino)
            for path in root.rglob("*") if path.is_file()}


def _forbid(*args, **kwargs):
    raise AssertionError("Inspection must not send or apply")


def test_plain_report_and_json_keep_pending_fence(tmp_path, monkeypatch, capsys):
    _pending(tmp_path)
    monkeypatch.setattr(socket.socket, "connect", _forbid)
    monkeypatch.setattr(LocalPatchProvider, "apply_edit", _forbid)
    before = _snapshot(tmp_path)
    assert main(_args(tmp_path)) == 0
    text = capsys.readouterr().out
    assert 'Target: "note.txt"' in text and "Observation (original)" in text
    assert "Still unknown" in text and "Matching bytes do not prove causation" in text
    assert main([*_args(tmp_path), "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["effect_id"] == "pending-apply" and report["preview_call_id"] == "preview-0"
    assert report["comparison"]["observed_state"] == "original"
    assert "private" not in text + json.dumps(report)
    assert _snapshot(tmp_path) == before
    with TurnStore(tmp_path / "edit.sqlite", read_only=True) as store:
        row, = store.recover("edit")
        assert row["status"] == "needs_reconciliation" and row["effects"][-1]["result"] is None
        assert store.messages("edit") == []


@pytest.mark.parametrize("extra", [
    ["--session-id", "foreign"], ["--turn-id", "foreign"], ["--turn-position", "999"],
    ["--effect-id", "foreign"], ["--preview-effect-id", "foreign"],
    ["--max-effects", "3"], ["--max-bytes", "8"], ["--max-file-bytes", "8"],
])
def test_refusals_are_private_and_read_only(tmp_path, capsys, monkeypatch, extra):
    _pending(tmp_path)
    monkeypatch.setattr(socket.socket, "connect", _forbid)
    monkeypatch.setattr(LocalPatchProvider, "apply_edit", _forbid)
    before = _snapshot(tmp_path)
    assert main([*_args(tmp_path), *extra]) == 2
    captured = capsys.readouterr()
    assert captured.out == "" and "Inspection refused" in captured.err
    assert "private" not in captured.err and "Traceback" not in captured.err
    assert _snapshot(tmp_path) == before


def test_ambiguous_previews_require_exact_choice_without_latest_default(tmp_path, capsys):
    _pending(tmp_path, repeats=2)
    before = _snapshot(tmp_path)
    assert main(_args(tmp_path)) == 2
    text = capsys.readouterr().err
    assert "Several retained previews" in text
    assert '"preview-effect-0"' in text and '"preview-effect-1"' in text and "private" not in text
    for identity in ("preview-effect-0", "preview-effect-1"):
        assert main([*_args(tmp_path), "--preview-effect-id", identity, "--json"]) == 0
        assert json.loads(capsys.readouterr().out)["preview_effect_id"] == identity
    assert _snapshot(tmp_path) == before


def test_replaced_original_bytes_are_not_reported_as_changed_contents(tmp_path, capsys):
    target = _pending(tmp_path)
    original = target.read_bytes()
    original_identity = target.stat().st_ino
    replacement = tmp_path / "replacement.txt"
    replacement.write_bytes(original)
    replacement.replace(target)
    assert target.read_bytes() == original and target.stat().st_ino != original_identity
    before = _snapshot(tmp_path)
    assert main(_args(tmp_path)) == 0
    text = capsys.readouterr().out
    assert "Observation (other)" in text and "identity or revision changed" in text
    assert "Still unknown" in text and "private" not in text
    assert main([*_args(tmp_path), "--json"]) == 0
    comparison = json.loads(capsys.readouterr().out)["comparison"]
    assert comparison["source"]["revision"] == comparison["old_revision"]
    assert comparison["source"]["identity"] != comparison["original_identity"]
    assert _snapshot(tmp_path) == before


def test_observed_apply_is_refused_before_file_comparison(tmp_path, capsys, monkeypatch):
    _pending(tmp_path)
    with TurnStore(tmp_path / "edit.sqlite") as store:
        store.record_observation("selected", "pending-apply", {
            "type": "function_call_output", "call_id": "apply-1",
            "output": json.dumps({"status": "cancelled"})})
    before = _snapshot(tmp_path)
    monkeypatch.setattr(LocalPatchProvider, "compare_edit", _forbid)
    assert main([*_args(tmp_path), "--turn-position", "1"]) == 2
    captured = capsys.readouterr()
    assert captured.out == "" and "pending direct apply" in captured.err
    assert "private" not in captured.err
    assert _snapshot(tmp_path) == before


def test_conflicting_preview_is_not_resolved_by_selecting_one(tmp_path, capsys):
    _pending(tmp_path, repeats=2, conflicting=True)
    before = _snapshot(tmp_path)
    assert main([*_args(tmp_path), "--preview-effect-id", "preview-effect-0"]) == 2
    assert "Inspection refused" in capsys.readouterr().err
    assert _snapshot(tmp_path) == before


def test_bounded_discovery_requires_position_not_a_different_turn(tmp_path, capsys):
    _pending(tmp_path, prefix=100)
    before = _snapshot(tmp_path)
    assert main(_args(tmp_path)) == 2
    assert "discovery reached its bound" in capsys.readouterr().err
    assert main([*_args(tmp_path), "--turn-position", "101", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["turn_id"] == "selected"
    assert _snapshot(tmp_path) == before


def test_unavailable_target_and_wrong_root_do_not_expand_trust(tmp_path, capsys):
    target = _pending(tmp_path)
    narrow = tmp_path / "narrow"
    narrow.mkdir()
    before = _snapshot(tmp_path)
    assert main([*_args(tmp_path), "--root", str(narrow), "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["target"] == "note.txt" and report["comparison"]["status"] == "unknown"
    assert _snapshot(tmp_path) == before
    target.unlink()
    before = _snapshot(tmp_path)
    assert main(_args(tmp_path)) == 0
    assert "Observation (unknown)" in capsys.readouterr().out
    assert _snapshot(tmp_path) == before


def test_missing_journal_is_not_created(tmp_path, capsys):
    assert main(_args(tmp_path)) == 2
    assert "Inspection refused" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


def test_missing_preview_is_refused_without_reconstruction(tmp_path, capsys):
    with TurnStore(tmp_path / "edit.sqlite") as store:
        store.create_session("edit")
        store.begin_turn("edit", "selected", {"model": "fixture", "input": []})
        store.record_attempt("selected", "pending-apply", {"type": "function_call", "name": "apply_edit",
            "call_id": "apply-1", "arguments": '{"private":"unrelated-private"}'})
    before = _snapshot(tmp_path)
    assert main(_args(tmp_path)) == 2
    assert "No selected retained successful preview" in capsys.readouterr().err
    assert _snapshot(tmp_path) == before


def test_exact_older_turn_is_not_replaced_by_newer_pending_work(tmp_path, capsys):
    _pending(tmp_path)
    with TurnStore(tmp_path / "edit.sqlite") as store:
        store.begin_turn("edit", "newer", {"private": "unrelated-private"})
        store.record_attempt("newer", "newer-effect", {"name": "unrelated", "call_id": "newer-call",
                             "arguments": "{}"})
    before = _snapshot(tmp_path)
    assert main([*_args(tmp_path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["turn_id"] == "selected"
    assert main([*_args(tmp_path), "--turn-position", "2"]) == 2
    assert "exact session and turn" in capsys.readouterr().err
    assert _snapshot(tmp_path) == before


def test_installed_command_observes_external_changes_without_work(tmp_path, installed_cli):
    _, installed = installed_cli
    setup = subprocess.run([sys.executable, "-I", "-S", "-B", "-W", "error", str(Path(__file__).resolve()),
                            str(installed), str(tmp_path)], cwd=tmp_path, capture_output=True,
                           text=True, timeout=30)
    assert setup.returncode == 73 and setup.stderr == "", setup.stdout + setup.stderr
    identity = json.loads(setup.stdout)
    assert Path(identity["installed"]).resolve().parent == installed / "plaino"
    guard = tmp_path / "guard"
    guard.mkdir()
    (guard / "sitecustomize.py").write_text(
        "import sys\ndef audit(event, args):\n"
        "    if event.startswith('socket.'): raise AssertionError('Unexpected network activity')\n"
        "sys.addaudithook(audit)\n", encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join((str(guard), str(installed))), "PYTHONDONTWRITEBYTECODE": "1"}
    target = tmp_path / "note.txt"

    def inspect(*extra):
        return subprocess.run([sys.executable, "-B", "-W", "error", "-m", "plaino.inspect_edit",
                               *_args(tmp_path), "--turn-id", identity["turn_id"], *extra],
                              cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30)

    for raw, expected in ((None, "original"), (b"proposed-private\n", "expected"), (b"outside-private\n", "other")):
        if raw is not None:
            target.write_bytes(raw)
        before = _snapshot(tmp_path)
        human = inspect()
        assert human.returncode == 0 and human.stderr == "", human.stdout + human.stderr
        assert f"Observation ({expected})" in human.stdout
        assert "Still unknown" in human.stdout and "Nothing was executed or settled" in human.stdout
        assert "private" not in human.stdout
        process = inspect("--json")
        assert process.returncode == 0 and process.stderr == "", process.stdout + process.stderr
        report = json.loads(process.stdout)
        assert report["comparison"]["observed_state"] == expected
        assert report["target"] == "note.txt" and "private" not in process.stdout
        assert _snapshot(tmp_path) == before
        print(f"installed command: {expected}; unchanged target and journal; no socket activity")
    for extra in (("--session-id", "foreign"), ("--turn-id", "foreign"),
                  ("--effect-id", "foreign"), ("--preview-effect-id", "foreign"),
                  ("--turn-position", "999"), ("--max-bytes", "8")):
        before = _snapshot(tmp_path)
        refusal = inspect(*extra)
        assert refusal.returncode == 2 and refusal.stdout == "", refusal.stdout + refusal.stderr
        assert "Inspection refused" in refusal.stderr and "private" not in refusal.stderr
        assert _snapshot(tmp_path) == before
    target.unlink()
    before = _snapshot(tmp_path)
    unavailable = inspect()
    assert unavailable.returncode == 0 and unavailable.stderr == "", unavailable.stdout + unavailable.stderr
    assert "Observation (unknown)" in unavailable.stdout and "Still unknown" in unavailable.stdout
    assert _snapshot(tmp_path) == before
    print("installed command: foreign references refused; missing target unknown; journal unchanged")
    with TurnStore(tmp_path / "edit.sqlite", read_only=True) as store:
        row, = store.recover("edit")
        assert row["status"] == "needs_reconciliation" and row["effects"][-1]["result"] is None
        assert len(row["effects"]) == 4 and store.messages("edit") == []
    ambiguous = tmp_path / "ambiguous"
    ambiguous.mkdir()
    _pending(ambiguous, repeats=2)
    before = _snapshot(tmp_path)
    selection = [*_args(ambiguous), "--json"]
    refusal = inspect(*selection)
    assert refusal.returncode == 2 and refusal.stdout == "", refusal.stdout + refusal.stderr
    assert "Several retained previews" in refusal.stderr and "private" not in refusal.stderr
    chosen = inspect(*selection, "--preview-effect-id", "preview-effect-0")
    assert chosen.returncode == 0 and chosen.stderr == "", chosen.stdout + chosen.stderr
    report = json.loads(chosen.stdout)
    assert report["turn_id"] == "selected" and report["preview_effect_id"] == "preview-effect-0"
    assert report["comparison"]["observed_state"] == "original" and "private" not in chosen.stdout
    assert _snapshot(tmp_path) == before
    print("installed command: ambiguous previews refused; exact preview selection accepted; no mutation")
