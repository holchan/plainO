"""Real filesystem oracles; provider fixtures prove substitution, not model skill."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
from threading import Event

import pytest

from plaino.patch_tools import LocalPatchProvider, register_patch_tools
from plaino.store import TurnStore
from plaino.tools import ToolRegistry


def revision(raw):
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def edit(start=0, end=3, expected="red", replacement="blue"):
    return dict(start=start, end=end, expected=expected, replacement=replacement)


@pytest.fixture
def file(tmp_path):
    target = tmp_path / "notes.txt"
    target.write_bytes(b"red\r\ngreen\nred")
    return target


def request(provider, operation_id="change-1", path="notes.txt", edits=None):
    source = provider.inspect_edit_file(path)["source"]
    return dict(operation_id=operation_id, path=path, identity=source["identity"],
                revision=source["revision"], edits=[edit()] if edits is None else edits)


def dispatch(registry, name, call_id, **arguments):
    output = registry.dispatch(dict(name=name, call_id=call_id, arguments=json.dumps(arguments)))
    assert output["type"] == "function_call_output"
    assert output["call_id"] == call_id
    return json.loads(output["output"])


def assert_clean(file, expected):
    assert file.read_bytes() == expected
    assert sorted(p.name for p in file.parent.iterdir()) == [file.name]


def test_preview_then_explicit_apply_preserves_literal_bytes_and_returns_actual_edits(file):
    provider = LocalPatchProvider(file.parent)
    edits = [edit(11, 14, "red", "amber"), edit()]
    arguments = request(provider, edits=edits)
    original_stat = file.stat()
    preview = provider.preview_edit(**arguments)
    expected = b"blue\r\ngreen\namber"
    assert preview == dict(operation_id="change-1", path="notes.txt",
                           identity=arguments["identity"],
                           old_revision=revision(b"red\r\ngreen\nred"), new_revision=revision(expected),
                           edits=[edits[1], edits[0]], applied_edits=[], requires_readback=False,
                           status="preview", text="blue\r\ngreen\namber")
    assert provider.compare_edit(arguments, preview)["observed_state"] == "original"
    assert file.stat().st_mtime_ns == original_stat.st_mtime_ns
    assert_clean(file, b"red\r\ngreen\nred")
    applied = provider.apply_edit(**arguments)
    assert applied["status"] == "applied"
    assert applied["applied_edits"] == [edits[1], edits[0]]
    assert applied["old_revision"] == revision(b"red\r\ngreen\nred")
    assert applied["new_revision"] == applied["observed_source"]["revision"] == revision(expected)
    assert applied["observed_source"]["identity"] != arguments["identity"]
    assert applied["requires_readback"] is False
    assert_clean(file, expected)
    # New instance and real file reads cross the publication boundary.
    assert LocalPatchProvider(file.parent).inspect_edit_file("notes.txt")["source"] == applied["observed_source"]
    readback = provider.readback_edit("change-1")
    assert readback["observed_state"] == "expected"
    assert readback["attempt"] == applied
    applied["applied_edits"][0]["replacement"] = "mutated response"
    assert provider.readback_edit("change-1")["attempt"]["applied_edits"][0]["replacement"] == "blue"


@pytest.mark.parametrize("raw,changes,expected", [
    (b"\xef\xbb\xbfcaf\xc3\xa9\r\nlast", [edit(4, 5, "\u00e9", "\U0001f642")],
     b"\xef\xbb\xbfcaf\xf0\x9f\x99\x82\r\nlast"),
    (b"e\xcc\x81\r\nZ\n", [edit(0, 2, "e\u0301", "\u00e9")], b"\xc3\xa9\r\nZ\n"),
    (b"", [edit(0, 0, "", "first\r\n")], b"first\r\n"),
    (b"red", [edit(replacement="")], b""),
    (b"red", [edit(3, 3, "", "!")], b"red!"),
    (b"red", [edit(replacement="red")], b"red"),
])
def test_utf8_bom_combining_characters_newlines_insertions_and_deletions(tmp_path, raw, changes, expected):
    file = tmp_path / "notes.txt"
    file.write_bytes(raw)
    provider = LocalPatchProvider(tmp_path)
    arguments = request(provider, edits=changes)
    preview = provider.preview_edit(**arguments)
    assert preview["text"].encode("utf-8") == expected
    assert provider.compare_edit(arguments, preview)["observed_state"] == (
        "expected" if raw == expected else "original")
    result = provider.apply_edit(**arguments)
    assert result["status"] == "applied"
    assert result["new_revision"] == revision(expected)
    assert LocalPatchProvider(tmp_path).compare_edit(arguments, preview)["observed_state"] == "expected"
    assert_clean(file, expected)


@pytest.mark.parametrize("changes,code", [
    ([edit(expected="RED")], "invalid_range"),
    ([edit(), edit(5, 10, "wrong", "other")], "invalid_range"),
    ([edit(-1, 0, "", "x")], "invalid_range"),
    ([edit(3, 1, "", "x")], "invalid_range"),
    ([edit(14, 15, "", "x")], "invalid_range"),
    ([edit(), edit(1, 3, "ed", "x")], "overlapping_edits"),
    ([edit(), edit()], "overlapping_edits"),
    ([edit(0, 0, "", "a"), edit(0, 0, "", "b")], "overlapping_edits"),
    ([edit(0, 0, "", "a"), edit()], "overlapping_edits"),
    ([edit(True, 3)], "invalid_arguments"),
    ([dict(edit(), extra="silent")], "invalid_arguments"),
    ([edit(replacement="\ud800")], "invalid_encoding"),
    ([], "invalid_arguments"),
])
def test_every_precondition_is_checked_before_any_target_write(file, changes, code):
    provider = LocalPatchProvider(file.parent)
    arguments = request(provider, edits=changes)
    original = file.read_bytes()
    before = file.stat()
    assert provider.preview_edit(**arguments)["error"]["code"] == code
    result = provider.apply_edit(**arguments)
    assert result["error"]["code"] == code
    assert result.get("applied_edits", []) == []
    assert file.stat().st_mtime_ns == before.st_mtime_ns
    assert_clean(file, original)


def test_same_text_at_multiple_locations_uses_explicit_offsets_without_fuzzy_matching(file):
    provider = LocalPatchProvider(file.parent)
    arguments = request(provider, edits=[edit(11, 14)])
    assert provider.apply_edit(**arguments)["status"] == "applied"
    assert_clean(file, b"red\r\ngreen\nblue")


def test_stale_revision_and_identity_are_independent_preconditions(file):
    provider = LocalPatchProvider(file.parent)
    arguments = request(provider)
    file.write_bytes(b"changed content")
    assert provider.apply_edit(**arguments)["error"]["code"] == "stale_revision"
    assert_clean(file, b"changed content")
    current = request(provider, operation_id="identity-check")
    replacement = file.parent / "replacement"
    replacement.write_bytes(b"changed content")
    os.replace(replacement, file)
    assert provider.preview_edit(**current)["error"]["code"] == "stale_identity"
    assert provider.apply_edit(**current)["error"]["code"] == "stale_identity"
    assert_clean(file, b"changed content")


@pytest.mark.parametrize("path", ["../outside.txt", "/outside.txt", "nested/../../outside.txt",
                                      "C:/outside.txt", "notes.txt:stream", "nested\\notes.txt",
                                      "./notes.txt", "notes.txt.", "CON", ".plaino-patch.lock/file"])
def test_outside_root_and_aliased_paths_are_rejected(file, tmp_path, path):
    provider = LocalPatchProvider(file.parent)
    arguments = request(provider)
    arguments["path"] = path
    assert provider.inspect_edit_file(path)["error"]["code"] == "invalid_path"
    assert provider.preview_edit(**arguments)["error"]["code"] == "invalid_path"
    assert provider.apply_edit(**arguments)["error"]["code"] == "invalid_path"
    assert_clean(file, b"red\r\ngreen\nred")


def test_directory_links_cannot_select_an_outside_file(tmp_path):
    root, outside = tmp_path / "root", tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    file = outside / "notes.txt"
    file.write_bytes(b"red")
    link = root / "link"
    if os.name == "nt":
        created = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(outside)],
                                 capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)
        assert created.returncode == 0, created.stderr
    else:
        link.symlink_to(outside, target_is_directory=True)
    try:
        provider = LocalPatchProvider(root)
        arguments = request(LocalPatchProvider(outside))
        preview = LocalPatchProvider(outside).preview_edit(**arguments)
        arguments["path"] = "link/notes.txt"
        preview["path"] = arguments["path"]
        assert provider.inspect_edit_file(arguments["path"])["status"] == "rejected"
        assert provider.compare_edit(arguments, preview)["status"] == "unknown"
        assert provider.apply_edit(**arguments)["status"] == "rejected"
        assert file.read_bytes() == b"red"
        assert sorted(p.name for p in root.iterdir()) == ["link"]
    finally:
        if os.name == "nt":
            link.rmdir()
        else:
            link.unlink()


def test_root_identity_is_revalidated(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    file = root / "notes.txt"
    file.write_bytes(b"red")
    provider = LocalPatchProvider(root)
    arguments = request(provider)
    preview = provider.preview_edit(**arguments)
    root.rename(tmp_path / "moved-root")
    root.mkdir()
    file.write_bytes(b"new root")
    assert provider.apply_edit(**arguments)["error"]["code"] == "root_changed"
    assert provider.compare_edit(arguments, preview)["error"]["code"] == "root_changed"
    assert file.read_bytes() == b"new root"
    assert (tmp_path / "moved-root" / "notes.txt").read_bytes() == b"red"


def test_nested_file_and_regular_mode_are_preserved(tmp_path):
    (tmp_path / "nested").mkdir()
    file = tmp_path / "nested" / "notes.txt"
    file.write_bytes(b"red")
    file.chmod(0o644 if os.name == "nt" else 0o640)
    before = stat.S_IMODE(file.stat().st_mode)
    provider = LocalPatchProvider(tmp_path)
    assert provider.apply_edit(**request(provider, path="nested/notes.txt"))["status"] == "applied"
    assert file.read_bytes() == b"blue"
    assert stat.S_IMODE(file.stat().st_mode) == before


@pytest.mark.skipif(os.name != "nt", reason="Windows read-only attribute semantics")
def test_windows_readonly_target_rejects_without_leaking_stages_or_changing_permissions(file):
    provider = LocalPatchProvider(file.parent)
    original_mode = file.stat().st_mode
    file.chmod(stat.S_IREAD)
    try:
        before = file.stat()
        assert before.st_file_attributes & stat.FILE_ATTRIBUTE_READONLY
        for operation_id in ("readonly-1", "readonly-2"):
            arguments = request(provider, operation_id=operation_id)
            assert provider.preview_edit(**arguments)["text"] == "blue\r\ngreen\nred"
            result = provider.apply_edit(**arguments)
            readback = provider.readback_edit(operation_id)
            assert readback["observed_state"] == "original"
            assert readback["source"]["identity"] == arguments["identity"]
            assert file.stat().st_file_attributes == before.st_file_attributes
            assert file.stat().st_mtime_ns == before.st_mtime_ns
            assert_clean(file, b"red\r\ngreen\nred")
            assert result["status"] == "rejected"
            assert result["error"]["code"] == "read_only_target"
            assert result["applied_edits"] == []
            assert result["requires_readback"] is False
            assert readback["attempt"] == result
    finally:
        file.chmod(original_mode)
        # Also clean the known broken implementation's read-only stage if this
        # regression fails, so pytest can remove its real temporary workspace.
        for stage in file.parent.glob(".plaino-patch-*.tmp"):
            stage.chmod(stat.S_IWRITE)
            stage.unlink()
    assert provider.apply_edit(**request(provider, operation_id="now-writable"))["status"] == "applied"
    assert_clean(file, b"blue\r\ngreen\nred")


@pytest.mark.parametrize("limits,changes,code", [
    ({"max_source_bytes": 5}, [edit()], "source_too_large"),
    ({"max_result_bytes": 4}, [edit()], "source_too_large"),
    ({"max_edits": 1}, [edit(), edit(11, 14)], "invalid_arguments"),
])
def test_configured_limits_leave_target_bytes_unchanged(file, limits, changes, code):
    arguments = request(LocalPatchProvider(file.parent), edits=changes)
    provider = LocalPatchProvider(file.parent, **limits)
    assert provider.preview_edit(**arguments)["error"]["code"] == code
    assert provider.apply_edit(**arguments)["error"]["code"] == code
    assert_clean(file, b"red\r\ngreen\nred")


@pytest.mark.parametrize("method,character", [
    ("preview_edit", "\U0001f680"),
    ("apply_edit", "a"),
])
def test_oversized_replacement_encoding_has_bounded_peak_in_fresh_process(tmp_path, method, character):
    script = r'''
import json
import sys
import tracemalloc
from plaino.patch_tools import LocalPatchProvider

provider = LocalPatchProvider(sys.argv[1], max_result_bytes=16)
replacement = sys.argv[3] * 2_000_000
tracemalloc.start()
before, _ = tracemalloc.get_traced_memory()
result = getattr(provider, sys.argv[2])(
    operation_id="oversized-preview", path="absent.txt", identity="1:1",
    revision="sha256:" + "0" * 64,
    edits=[dict(start=0, end=0, expected="", replacement=replacement)])
_, peak = tracemalloc.get_traced_memory()
tracemalloc.stop()
print(json.dumps(dict(result=result, peak_additional=peak - before,
                      readback=provider.readback_edit("oversized-preview"))))
'''
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
    process = subprocess.run([sys.executable, "-B", "-c", script, str(tmp_path), method, character],
                             capture_output=True, text=True, encoding="utf-8", env=env, timeout=15,
                             creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
    assert process.returncode == 0, process.stderr
    observed = json.loads(process.stdout)
    assert observed["result"]["status"] == "rejected"
    assert observed["result"]["error"]["code"] == "source_too_large"
    assert observed["peak_additional"] < 512 * 1024, observed
    assert observed["readback"]["error"]["code"] == "operation_unknown"
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("changes", [
    [edit(replacement="\U0001f680" * 20_000)],
    [edit(replacement="a" * 20_000)],
    [edit(0, 0, "", "\U0001f680\U0001f680"), edit(1, 1, "", "abcdef"), edit(2, 2, "", "\U0001f680")],
])
def test_replacement_overflow_rejects_before_copy_filesystem_or_attempt(file, monkeypatch, changes):
    provider = LocalPatchProvider(file.parent, max_result_bytes=16, max_operations=1)
    arguments = request(provider, edits=changes)

    def forbidden(*args, **kwargs):
        pytest.fail("oversized request must reject before copying or filesystem preparation")

    with monkeypatch.context() as patch:
        patch.setattr("plaino.patch_tools.deepcopy", forbidden)
        for boundary in ("_directories", "_writer", "_stage"):
            patch.setattr(provider, boundary, forbidden)
        for method in (provider.preview_edit, provider.apply_edit):
            result = method(**arguments)
            assert result["status"] == "rejected"
            assert result["error"]["code"] == "source_too_large"
            assert provider.readback_edit(arguments["operation_id"])["error"]["code"] == "operation_unknown"
    assert_clean(file, b"red\r\ngreen\nred")
    # Admission rejection neither consumes the ID nor fills retained-attempt capacity.
    assert provider.apply_edit(**request(provider))["status"] == "applied"
    assert_clean(file, b"blue\r\ngreen\nred")


def test_invalid_encoding_precedes_overflow_within_each_edit_but_not_across_edits(file):
    provider = LocalPatchProvider(file.parent, max_result_bytes=16)
    for replacement in ("\ud800", "\U0001f680" * 20_000 + "\udfff"):
        arguments = request(provider, edits=[edit(replacement=replacement)])
        for method in (provider.preview_edit, provider.apply_edit):
            result = method(**arguments)
            assert result == {"status": "rejected", "error": {
                "code": "invalid_encoding",
                "message": "Source and replacement text must be valid UTF-8 without normalization."}}
        assert provider.readback_edit(arguments["operation_id"])["error"]["code"] == "operation_unknown"
        assert_clean(file, b"red\r\ngreen\nred")
    # Finish validating the current edit's expected text before reporting its overflow.
    arguments = request(provider, edits=[edit(expected="\ud800", replacement="x" * 17)])
    for method in (provider.preview_edit, provider.apply_edit):
        assert method(**arguments)["error"]["code"] == "invalid_encoding"
    # A complete overflowing edit rejects before examining a later invalid edit.
    arguments = request(provider, edits=[edit(replacement="x" * 17), edit(replacement="\ud800")])
    for method in (provider.preview_edit, provider.apply_edit):
        assert method(**arguments)["error"]["code"] == "source_too_large"
    assert_clean(file, b"red\r\ngreen\nred")


def test_exact_utf8_replacement_allowance_preserves_literal_bytes(file):
    replacement = "\ufeffA\r\n\ne\u0301\U0001f680"
    expected = b"\xef\xbb\xbfA\r\n\ne\xcc\x81\xf0\x9f\x9a\x80"
    # Cross multiple accounting chunks; expected bytes are an independent literal oracle.
    replacement *= 5_000
    expected *= 5_000
    arguments = request(LocalPatchProvider(file.parent), edits=[edit(0, 14, "red\r\ngreen\nred", replacement)])
    too_small = LocalPatchProvider(file.parent, max_result_bytes=len(expected) - 1)
    for method in (too_small.preview_edit, too_small.apply_edit):
        assert method(**arguments)["error"]["code"] == "source_too_large"
    assert too_small.readback_edit(arguments["operation_id"])["error"]["code"] == "operation_unknown"
    assert_clean(file, b"red\r\ngreen\nred")
    exact = LocalPatchProvider(file.parent, max_result_bytes=len(expected))
    assert exact.preview_edit(**arguments)["text"].encode("utf-8") == expected
    assert_clean(file, b"red\r\ngreen\nred")
    applied = exact.apply_edit(**arguments)
    assert applied["status"] == "applied"
    assert applied["new_revision"] == revision(expected)
    assert exact.readback_edit(arguments["operation_id"])["observed_state"] == "expected"
    assert_clean(file, expected)


def test_non_utf8_and_missing_sources_fail_visibly(tmp_path):
    file = tmp_path / "notes.txt"
    file.write_bytes(b"\xff\xfe")
    provider = LocalPatchProvider(tmp_path)
    assert provider.inspect_edit_file("notes.txt")["error"]["code"] == "invalid_encoding"
    assert provider.inspect_edit_file("missing.txt")["error"]["code"] == "file_unavailable"
    assert_clean(file, b"\xff\xfe")


@pytest.mark.parametrize("boundary", ["write", "fsync"])
def test_stage_failure_never_publishes_a_partial_file(file, monkeypatch, boundary):
    provider = LocalPatchProvider(file.parent)
    arguments = request(provider)
    real_write = os.write
    writes = []

    def fail_write(fd, data):
        if not writes:
            writes.append(real_write(fd, data[:2]))
            return writes[-1]
        raise OSError("injected stage failure")

    def fail_sync(fd):
        raise OSError("injected flush failure")

    monkeypatch.setattr(os, "write" if boundary == "write" else "fsync",
                        fail_write if boundary == "write" else fail_sync)
    result = provider.apply_edit(**arguments)
    assert result["status"] == "rejected"
    assert result["error"]["code"] == "file_unavailable"
    assert result["applied_edits"] == []
    assert result["requires_readback"] is False
    assert_clean(file, b"red\r\ngreen\nred")


@pytest.mark.parametrize("change_identity", [False, True])
def test_change_between_preparation_and_publication_is_a_conflict(file, monkeypatch, change_identity):
    provider = LocalPatchProvider(file.parent)
    arguments = request(provider)
    real_sync = os.fsync
    replacement = b"external edit"

    def change_after_stage(fd):
        real_sync(fd)
        if change_identity:
            other = file.parent / "external"
            other.write_bytes(replacement)
            os.replace(other, file)
        else:
            file.write_bytes(replacement)

    monkeypatch.setattr(os, "fsync", change_after_stage)
    result = provider.apply_edit(**arguments)
    assert result["error"]["code"] == "source_changed"
    assert result["status"] == "rejected"
    assert result["applied_edits"] == []
    assert_clean(file, replacement)


@pytest.mark.parametrize("actual_replace", [False, True])
def test_lost_replacement_ack_requires_readback_and_blocks_continuation(file, monkeypatch, actual_replace):
    provider = LocalPatchProvider(file.parent)
    arguments = request(provider)
    real_replace = os.replace
    attempts = []

    def lost_ack(*args, **kwargs):
        attempts.append(1)
        if actual_replace:
            real_replace(*args, **kwargs)
        raise OSError("injected ambiguous publication")

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", lost_ack)
        result = provider.apply_edit(**arguments)
        assert result["status"] == "unknown"
        assert result["applied_edits"] is None
        assert result["requires_readback"] is True
        assert provider.apply_edit(**arguments)["error"]["code"] == "operation_consumed"
        changed = {**arguments, "edits": [edit(replacement="purple")]}
        assert provider.apply_edit(**changed)["error"]["code"] == "operation_conflict"
        continuation = request(provider, operation_id="continuation")
        assert provider.apply_edit(**continuation)["error"]["code"] == "readback_required"
        assert len(attempts) == 1
    expected = b"blue\r\ngreen\nred" if actual_replace else b"red\r\ngreen\nred"
    assert_clean(file, expected)
    observed = provider.readback_edit("change-1")
    assert observed["observed_state"] == ("expected" if actual_replace else "original")
    assert observed["attempt"]["status"] == "unknown"  # observation does not rewrite history
    assert observed["requires_readback"] is False
    assert provider.apply_edit(**arguments)["requires_readback"] is False
    next_edits = [edit(0, 4, "blue", "amber")] if actual_replace else [edit(replacement="amber")]
    assert provider.apply_edit(**request(provider, "after-readback", edits=next_edits))["status"] == "applied"
    assert_clean(file, b"amber\r\ngreen\nred")


def test_restart_comparison_reopens_json_without_writes_or_settling_unknown(file, monkeypatch):
    original = b"red\r\ncaf\xc3\xa9 e\xcc\x81 \xf0\x9f\x9a\x80\nred"
    expected = b"blue\r\ncaf\xc3\xa9 e\xcc\x81 \xf0\x9f\x9a\x80\nred"
    file.write_bytes(original)
    provider = LocalPatchProvider(file.parent)
    arguments = request(provider)
    preview = provider.preview_edit(**arguments)
    retained = file.parent / "plan.json"
    retained.write_text(json.dumps(dict(request=arguments, preview=preview), ensure_ascii=False), encoding="utf-8")
    database = file.parent / "turns.sqlite"
    with TurnStore(database) as store:
        store.create_session("chat")
        store.begin_turn("chat", "turn", {"request": arguments, "preview": preview})
        store.record_attempt("turn", "effect", dict(call_id="apply", name="apply_edit", arguments=arguments))
    replace = os.replace
    publications = []

    def lost_ack(*args, **kwargs):
        publications.append(1)
        replace(*args, **kwargs)
        raise OSError("lost acknowledgement")

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", lost_ack)
        unknown = provider.apply_edit(**arguments)
    assert unknown["status"] == "unknown"
    assert provider.compare_edit(arguments, preview)["observed_state"] == "expected"
    assert provider.apply_edit(**{**arguments, "operation_id": "blocked"})["error"]["code"] == "readback_required"
    assert provider.apply_edit(**arguments)["requires_readback"] is True
    assert publications == [1]
    del provider
    before = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in file.parent.iterdir()}
    script = r'''
import json, os, sys
from pathlib import Path
from plaino.patch_tools import LocalPatchProvider
from plaino.store import TurnStore

def no_writes(event, args):
    if event in {"os.mkdir", "os.remove", "os.rmdir", "os.rename", "os.chmod", "os.truncate"}:
        raise AssertionError("unexpected filesystem mutation: " + event)
    if event == "open" and args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND):
        raise AssertionError("unexpected writable open")

sys.addaudithook(no_writes)
root = Path(sys.argv[1])
evidence = json.loads((root / "plan.json").read_text(encoding="utf-8"))
provider = LocalPatchProvider(root)
before = provider.readback_edit("change-1")
comparison = provider.compare_edit(**evidence)
with TurnStore(root / "turns.sqlite", read_only=True) as store:
    recovery = store.recover("chat")
print(json.dumps(dict(before=before, comparison=comparison,
                     after=provider.readback_edit("change-1"), recovery=recovery)))
'''
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
    process = subprocess.run([sys.executable, "-B", "-c", script, str(file.parent)],
                             capture_output=True, text=True, encoding="utf-8", env=env, timeout=15,
                             creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
    assert process.returncode == 0, process.stderr
    observed = json.loads(process.stdout)
    assert observed["before"]["error"]["code"] == observed["after"]["error"]["code"] == "operation_unknown"
    comparison = observed["comparison"]
    info = file.stat()
    assert comparison == dict(status="comparison", operation_id="change-1", path="notes.txt",
                              original_identity=arguments["identity"], old_revision=revision(original),
                              new_revision=revision(expected), observed_state="expected",
                              source=dict(path="notes.txt", identity=f"{info.st_dev}:{info.st_ino}",
                                          revision=revision(expected), encoding="utf-8", bytes=len(expected),
                                          characters=len("blue\r\ncaf\u00e9 e\u0301 \U0001f680\nred")))
    assert file.read_bytes() == expected
    assert observed["recovery"][0]["status"] == "needs_reconciliation"
    assert observed["recovery"][0]["effects"][0]["status"] == "unknown"
    with TurnStore(database, read_only=True) as store:
        assert store.events("chat")[-1]["type"] == "attempt"
    assert {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in file.parent.iterdir()} == before


def test_comparison_distinguishes_original_replacement_and_independent_planned_bytes(file):
    provider = LocalPatchProvider(file.parent)
    arguments = request(provider)
    preview = provider.preview_edit(**arguments)
    retained = deepcopy((arguments, preview))
    fresh = LocalPatchProvider(file.parent)
    assert fresh.compare_edit(arguments, preview)["observed_state"] == "original"
    replacement = file.parent / "replacement"
    replacement.write_bytes(file.read_bytes())
    os.replace(replacement, file)
    assert fresh.compare_edit(arguments, preview)["observed_state"] == "other"
    file.write_bytes(b"third revision")
    assert fresh.compare_edit(arguments, preview)["observed_state"] == "other"
    # Another writer can produce planned bytes without this operation ever running.
    file.write_bytes(b"blue\r\ngreen\nred")
    observation = fresh.compare_edit(arguments, preview)
    assert observation["observed_state"] == "expected"
    observation["source"]["revision"] = "caller mutation"
    assert fresh.compare_edit(arguments, preview)["source"]["revision"] == revision(file.read_bytes())
    assert fresh.readback_edit("change-1")["error"]["code"] == "operation_unknown"
    assert (arguments, preview) == retained
    assert_clean(file, b"blue\r\ngreen\nred")


def test_noop_comparison_prefers_expected_even_with_replaced_identity(file):
    provider = LocalPatchProvider(file.parent)
    arguments = request(provider, edits=[edit(replacement="red")])
    preview = provider.preview_edit(**arguments)
    assert preview["old_revision"] == preview["new_revision"] == revision(file.read_bytes())
    assert provider.compare_edit(arguments, preview)["observed_state"] == "expected"
    replacement = file.parent / "replacement"
    replacement.write_bytes(file.read_bytes())
    os.replace(replacement, file)
    compared = provider.compare_edit(arguments, preview)
    assert compared["source"]["identity"] != arguments["identity"]
    assert compared["observed_state"] == "expected"
    assert_clean(file, b"red\r\ngreen\nred")


def test_comparison_admits_retained_plan_before_filesystem_access(file, monkeypatch):
    provider = LocalPatchProvider(file.parent)
    arguments = request(provider)
    preview = provider.preview_edit(**arguments)
    cases = []
    for field, value in (("operation_id", "different"), ("path", "other.txt"), ("identity", "1:2"),
                         ("old_revision", revision(b"other")), ("new_revision", "sha256:bad"),
                         ("new_revision", revision(b"wrong result")), ("status", "applied"),
                         ("applied_edits", [edit()]), ("requires_readback", True),
                         ("text", "not the pinned result")):
        cases.append((arguments, {**preview, field: value}, {}, "invalid_plan"))
    cases.extend([
        ({**arguments, "identity": "1:" + "2" * 129}, preview, {}, "invalid_arguments"),
        ({**arguments, "path": "../outside"}, preview, {}, "invalid_path"),
        (arguments, {**preview, "text": "x\udfff"}, {}, "invalid_encoding"),
        (arguments, {**preview, "text": "x" * 100}, {"max_result_bytes": 20}, "source_too_large"),
        (arguments, preview, {"max_source_bytes": 5}, "source_too_large"),
        (arguments, preview, {"max_result_bytes": 3}, "source_too_large"),
        (arguments, {**preview, "edits": [edit(replacement="other")]}, {}, "invalid_plan"),
        ({**arguments, "edits": [edit(expected="\ud800")]}, preview, {}, "invalid_encoding"),
        ({**arguments, "edits": [edit(), edit()]}, preview, {"max_edits": 1}, "invalid_arguments"),
        ({}, preview, {}, "invalid_plan"),
        (arguments, None, {}, "invalid_plan"),
        (arguments, {key: value for key, value in preview.items() if key != "identity"}, {}, "invalid_plan"),
    ])
    # Consistently changed bindings still need valid ranges and an original hash.
    for changes, code in (([edit(-1, 3)], "invalid_range"),
                          ([edit(), edit()], "overlapping_edits"),
                          ([edit(expected="tan")], "invalid_plan")):
        cases.append(({**arguments, "edits": changes}, {**preview, "edits": changes}, {}, code))

    def forbidden(*args, **kwargs):
        pytest.fail("invalid retained plan must reject before filesystem access")

    for retained_request, retained_preview, limits, code in cases:
        before = deepcopy((retained_request, retained_preview))
        fresh = LocalPatchProvider(file.parent, **limits)
        monkeypatch.setattr(fresh, "_directories", forbidden)
        assert fresh.compare_edit(retained_request, retained_preview)["error"]["code"] == code
        assert (retained_request, retained_preview) == before
        assert fresh.readback_edit("change-1")["error"]["code"] == "operation_unknown"
    assert_clean(file, b"red\r\ngreen\nred")


def test_comparison_uses_safe_bounded_reads_without_writer_or_stage(file, monkeypatch):
    provider = LocalPatchProvider(file.parent, max_source_bytes=14, max_result_bytes=15)
    arguments = request(provider)
    preview = provider.preview_edit(**arguments)

    def forbidden(*args, **kwargs):
        pytest.fail("comparison must not enter a write boundary")

    for boundary in ("_writer", "_stage", "_replace"):
        monkeypatch.setattr(provider, boundary, forbidden)
    lock = file.parent / ".plaino-patch.lock"
    lock.mkdir()
    assert provider.compare_edit(arguments, preview)["observed_state"] == "original"
    assert lock.is_dir()  # no stale-lock adoption or removal
    lock.rmdir()
    for raw, code in ((b"x" * 16, "source_too_large"), (b"\xff", "invalid_encoding")):
        file.write_bytes(raw)
        observed = provider.compare_edit(arguments, preview)
        assert observed["status"] == "unknown"
        assert observed["error"]["code"] == code
        assert_clean(file, raw)
    file.unlink()
    assert provider.compare_edit(arguments, preview)["error"]["code"] == "file_unavailable"
    assert list(file.parent.iterdir()) == []
    file.mkdir()
    assert provider.compare_edit(arguments, preview)["error"]["code"] == "unsafe_path"
    assert list(file.iterdir()) == []
    file.rmdir()


def test_failed_readback_keeps_unknown_until_real_read_succeeds(file, monkeypatch):
    provider = LocalPatchProvider(file.parent)
    arguments = request(provider)
    real_replace, real_read = os.replace, os.read
    published = False

    def replace(*args, **kwargs):
        nonlocal published
        real_replace(*args, **kwargs)
        published = True

    def read(fd, count):
        if published:
            raise OSError("injected readback failure")
        return real_read(fd, count)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", replace)
        patch.setattr(os, "read", read)
        result = provider.apply_edit(**arguments)
        assert result["status"] == "unknown"
        assert result["applied_edits"] is None
        assert provider.readback_edit("change-1")["requires_readback"] is True
        assert provider.apply_edit(**{**arguments, "operation_id": "blocked"})["error"]["code"] == "readback_required"
    assert_clean(file, b"blue\r\ngreen\nred")
    assert provider.readback_edit("change-1")["observed_state"] == "expected"


def test_uncontrolled_change_after_replacement_reports_unknown_and_observed_conflict(file, monkeypatch):
    provider = LocalPatchProvider(file.parent)
    real_replace = os.replace

    def replace_then_change(*args, **kwargs):
        real_replace(*args, **kwargs)
        file.write_bytes(b"later external writer")

    monkeypatch.setattr(os, "replace", replace_then_change)
    result = provider.apply_edit(**request(provider))
    assert result["status"] == "unknown"
    assert result["observed_source"]["revision"] == revision(b"later external writer")
    assert result["applied_edits"] is None
    assert provider.readback_edit("change-1")["observed_state"] == "other"
    assert_clean(file, b"later external writer")


def test_uncontrolled_final_gap_is_not_claimed_as_compare_and_set(file, monkeypatch):
    provider = LocalPatchProvider(file.parent)
    real_replace = os.replace
    overwritten = []

    def intervene_at_replace(*args, **kwargs):
        file.write_bytes(b"uncontrolled final-gap edit")
        overwritten.append(file.read_bytes())
        real_replace(*args, **kwargs)

    monkeypatch.setattr(os, "replace", intervene_at_replace)
    result = provider.apply_edit(**request(provider))
    assert overwritten == [b"uncontrolled final-gap edit"]
    assert result["status"] == "applied"  # actual readback, not an exclusivity claim
    assert_clean(file, b"blue\r\ngreen\nred")


def test_root_writer_lock_is_shared_by_another_process(file, monkeypatch):
    provider = LocalPatchProvider(file.parent)
    arguments = request(provider)
    staged, release = Event(), Event()
    real_sync = os.fsync

    def hold_stage(fd):
        real_sync(fd)
        staged.set()
        assert release.wait(15), "test must release staged writer"

    monkeypatch.setattr(os, "fsync", hold_stage)
    with ThreadPoolExecutor(max_workers=1) as pool:
        running = pool.submit(provider.apply_edit, **arguments)
        try:
            assert staged.wait(5), "writer did not stage"
            script = ("import json,sys; from plaino.patch_tools import LocalPatchProvider; "
                      "p=LocalPatchProvider(sys.argv[1]); print(json.dumps(p.apply_edit(**json.loads(sys.argv[2]))))")
            env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
            process = subprocess.run([sys.executable, "-B", "-c", script, str(file.parent), json.dumps(arguments)],
                                     capture_output=True, text=True, env=env, timeout=10,
                                     creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            assert process.returncode == 0, process.stderr
            assert json.loads(process.stdout)["error"]["code"] == "busy"
            assert file.read_bytes() == b"red\r\ngreen\nred"
        finally:
            release.set()
        assert running.result(timeout=5)["status"] == "applied"
    assert_clean(file, b"blue\r\ngreen\nred")


def test_abandoned_lock_is_visible_and_not_silently_stolen(file):
    provider = LocalPatchProvider(file.parent)
    arguments = request(provider)
    lock = file.parent / ".plaino-patch.lock"
    lock.mkdir()
    try:
        assert provider.preview_edit(**arguments)["status"] == "preview"
        assert provider.apply_edit(**arguments)["error"]["code"] == "busy"
        assert lock.is_dir()
        assert file.read_bytes() == b"red\r\ngreen\nred"
    finally:
        lock.rmdir()


def test_retention_is_bounded_and_restarts_need_caller_owned_evidence(file):
    provider = LocalPatchProvider(file.parent, max_operations=1)
    arguments = request(provider)
    assert provider.apply_edit(**arguments)["status"] == "applied"
    assert provider.apply_edit(**{**arguments, "operation_id": "second"})["error"]["code"] == "operation_limit"
    assert LocalPatchProvider(file.parent).readback_edit("change-1")["error"]["code"] == "operation_unknown"
    assert_clean(file, b"blue\r\ngreen\nred")


def test_registration_and_preview_do_not_write_or_authorize(file, monkeypatch):
    provider = LocalPatchProvider(file.parent)
    arguments = request(provider)
    events = []
    registry = ToolRegistry(observe=events.append)

    def forbidden(*args, **kwargs):
        pytest.fail("registration/preview must not write or read contents during registration")

    with monkeypatch.context() as patch:
        patch.setattr(os, "read", forbidden)
        patch.setattr(os, "write", forbidden)
        patch.setattr(os, "mkdir", forbidden)
        patch.setattr(os, "replace", forbidden)
        register_patch_tools(registry, provider)
        assert [spec["name"] for spec in registry.specifications()] == [
            "inspect_edit_file", "preview_edit", "apply_edit", "readback_edit"]
        assert events == []
    with monkeypatch.context() as patch:
        patch.setattr(os, "write", forbidden)
        patch.setattr(os, "mkdir", forbidden)
        patch.setattr(os, "replace", forbidden)
        assert dispatch(registry, "preview_edit", "preview-call", **arguments)["status"] == "preview"
    assert_clean(file, b"red\r\ngreen\nred")
    source = dispatch(registry, "inspect_edit_file", "inspect-call", path="notes.txt")["source"]
    assert source["revision"] == revision(file.read_bytes())
    applied = dispatch(registry, "apply_edit", "authorized-call", **arguments)
    assert applied["operation_id"] == "change-1"
    assert applied["status"] == "applied"
    assert dispatch(registry, "apply_edit", "new-call-same-operation", **arguments)["error"]["code"] == "operation_consumed"
    assert dispatch(registry, "readback_edit", "readback-call", operation_id="change-1")["observed_state"] == "expected"
    assert all(event["handler_started"] for event in events if event["phase"] == "completed")
    assert_clean(file, b"blue\r\ngreen\nred")


@pytest.mark.parametrize("collision", ["inspect_edit_file", "preview_edit", "apply_edit", "readback_edit"])
def test_registration_collision_publishes_none_of_the_batch(file, collision):
    registry = ToolRegistry()
    registry.register(collision, "Existing tool", {"type": "object"}, lambda: "original")
    before = registry.specifications()
    with pytest.raises(ValueError, match="already registered"):
        register_patch_tools(registry, LocalPatchProvider(file.parent))
    assert registry.specifications() == before
    assert dispatch(registry, collision, "original-call") == "original"
    assert_clean(file, b"red\r\ngreen\nred")


class FixtureProvider:
    """Scripted second backend: records routing; it makes no filesystem claim."""

    def __init__(self):
        self.calls = []

    def inspect_edit_file(self, path):
        self.calls.append(("inspect", path))
        return {"status": "inspected", "source": {"path": path, "identity": "fixture:1", "revision": "fixture:r1"}}

    def preview_edit(self, operation_id, path, identity, revision, edits):
        self.calls.append(("preview", operation_id, path, identity, revision, deepcopy(edits)))
        return {"status": "preview", "operation_id": operation_id, "applied_edits": []}

    def apply_edit(self, operation_id, path, identity, revision, edits):
        self.calls.append(("apply", operation_id, path, identity, revision, deepcopy(edits)))
        return {"status": "applied", "operation_id": operation_id, "old_revision": revision,
                "new_revision": "fixture:r2", "applied_edits": deepcopy(edits), "requires_readback": False}

    def readback_edit(self, operation_id):
        self.calls.append(("readback", operation_id))
        return {"status": "readback", "operation_id": operation_id, "observed_state": "expected"}


def test_provider_substitution_keeps_real_registry_schema_identity_and_explicit_dispatch(file):
    fixture = FixtureProvider()
    tools, local = ToolRegistry(), ToolRegistry()
    register_patch_tools(tools, fixture)
    register_patch_tools(local, LocalPatchProvider(file.parent))
    assert fixture.calls == []
    assert tools.specifications() == local.specifications()
    source = dispatch(tools, "inspect_edit_file", "inspect", path="document")["source"]
    arguments = dict(operation_id="stable-op", path="document", identity=source["identity"],
                     revision=source["revision"], edits=[edit()])
    proposal = dict(name="apply_edit", call_id="proposed", arguments=json.dumps(arguments))
    assert proposal["name"] == "apply_edit"
    assert [call[0] for call in fixture.calls] == ["inspect"]
    assert dispatch(tools, "preview_edit", "preview", **arguments)["operation_id"] == "stable-op"
    assert [call[0] for call in fixture.calls] == ["inspect", "preview"]
    result = dispatch(tools, "apply_edit", "explicitly-authorized", **arguments)
    assert result == dict(status="applied", operation_id="stable-op", old_revision="fixture:r1",
                          new_revision="fixture:r2", applied_edits=[edit()], requires_readback=False)
    assert fixture.calls[-1] == ("apply", "stable-op", "document", "fixture:1", "fixture:r1", [edit()])
    assert dispatch(tools, "readback_edit", "reconcile", operation_id="stable-op")["operation_id"] == "stable-op"
    assert_clean(file, b"red\r\ngreen\nred")


def test_registry_validation_rejects_incomplete_range_before_provider_entry():
    fixture, registry = FixtureProvider(), ToolRegistry()
    register_patch_tools(registry, fixture)
    result = dispatch(registry, "apply_edit", "invalid", operation_id="op", path="document",
                      identity="fixture:1", revision="fixture:r1", edits=[{"replacement": "silent"}])
    assert result["error"]["code"] == "invalid_arguments"
    assert fixture.calls == []


def test_guide_examples_run_in_order_against_a_real_scratch_file(file, monkeypatch):
    guide = (Path(__file__).resolve().parents[1] / "docs" / "patch-tools.md").read_text(encoding="utf-8")
    examples = re.findall(r"```python\n(.*?)```", guide, re.S)
    assert len(examples) == 2, "exercise every documented Python example"
    monkeypatch.chdir(file.parent)
    scope = {}
    for example in examples:
        exec(compile(example, "patch-tools guide", "exec"), scope)
    # The first example applies blue; the second only previews amber.
    assert_clean(file, b"blue\r\ngreen\nred")
