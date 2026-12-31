"""Verified edit passages and installed governed chat through real boundaries."""

from contextlib import closing, contextmanager
from copy import deepcopy
from dataclasses import asdict, replace
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import threading

import pytest

from plaino.context import Record, Source
from plaino.edit_citations import select_applied_change


def revision(text):
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def evidence(old="CI\r\nPython 3.13\r\nowner=team", new="release\r\nPython 3.14\r\nowner=team", edits=None):
    before = Record(Source("past", "version.txt", revision(old), "tool"), old)
    after = Record(Source("past", "version.txt", revision(new), "tool"), new)
    edits = edits if edits is not None else [
        {"start": 0, "end": 2, "expected": "CI", "replacement": "release"},
        {"start": 11, "end": 15, "expected": "3.13", "replacement": "3.14"},
    ]
    receipt = {"operation_id": "release-edit", "path": "version.txt", "status": "applied",
               "old_revision": before.source.revision, "new_revision": after.source.revision,
               "edits": edits, "applied_edits": deepcopy(edits), "requires_readback": False,
               "observed_source": {"path": "version.txt", "identity": "1:2", "encoding": "utf-8",
                                   "revision": after.source.revision, "bytes": len(new.encode("utf-8")),
                                   "characters": len(new)}}
    return before, after, receipt


def choose(before, after, receipt, **options):
    return select_applied_change(before, after, receipt, **{
        "operation_id": "release-edit", "edit_index": 1, "max_edits": 2,
        "max_source_bytes": 4096, "max_selected_bytes": 8, **options,
    })


def test_shifted_range_is_literal_and_selection_performs_no_io(monkeypatch):
    originals = evidence()

    def forbidden(*args, **kwargs):
        raise AssertionError("selection performed I/O")

    monkeypatch.setattr("builtins.open", forbidden)
    monkeypatch.setattr(os, "open", forbidden)
    before, after = choose(*originals)
    assert (before.start, before.end, before.text) == (11, 15, "3.13")
    assert (after.start, after.end, after.text) == (16, 20, "3.14")
    assert before.source == originals[0].source and after.source == originals[1].source
    assert originals[1].text[11:15] == "thon"
    with pytest.raises(ValueError, match="selected byte"):
        choose(*originals, max_selected_bytes=7)
    source_bytes = sum(len(record.text.encode("utf-8")) for record in originals[:2])
    assert choose(*originals, max_source_bytes=source_bytes) == (before, after)
    with pytest.raises(ValueError, match="source byte"):
        choose(*originals, max_source_bytes=source_bytes - 1)


@pytest.mark.parametrize("old,new,edits,index,expected", [
    ("x x x", "long x long", [(0, 1, "x", "long"), (4, 5, "x", "long")], 1,
     (4, 5, "x", 7, 11, "long")),
    ("\ufeffé\r\nx x", "\ufeff🙂é\r\nx e\u0301", [(1, 2, "é", "🙂é"), (6, 7, "x", "e\u0301")], 1,
     (6, 7, "x", 7, 9, "e\u0301")),
    ("aba", "!!ab", [(0, 0, "", "!!"), (2, 3, "a", "")], 1, (2, 3, "a", 4, 4, "")),
    ("aba", "!!ab", [(0, 0, "", "!!"), (2, 3, "a", "")], 0, (0, 0, "", 0, 2, "!!")),
    ("x", "", [(0, 1, "x", "")], 0, (0, 1, "x", 0, 0, "")),
    ("", "x", [(0, 0, "", "x")], 0, (0, 0, "", 0, 1, "x")),
    ("", "", [(0, 0, "", "")], 0, (0, 0, "", 0, 0, "")),
])
def test_character_offsets_empty_sides_and_repeated_replacements(old, new, edits, index, expected):
    changes = [dict(zip(("start", "end", "expected", "replacement"), edit)) for edit in edits]
    before, after = choose(*evidence(old, new, changes), edit_index=index)
    assert (before.start, before.end, before.text, after.start, after.end, after.text) == expected
    selected_bytes = len(before.text.encode("utf-8")) + len(after.text.encode("utf-8"))
    assert choose(*evidence(old, new, changes), edit_index=index,
                  max_selected_bytes=selected_bytes) == (before, after)
    if selected_bytes:
        with pytest.raises(ValueError):
            choose(*evidence(old, new, changes), edit_index=index,
                   max_selected_bytes=selected_bytes - 1)


@pytest.mark.parametrize("path,value", [
    (("status",), "preview"), (("status",), "unknown"), (("status",), "rejected"),
    (("operation_id",), "other"), (("operation_id",), " "), (("requires_readback",), True),
    (("requires_readback",), 0), (("error",), {"code": "stale_revision"}),
    (("path",), "other.txt"), (("old_revision",), "sha256:" + "0" * 64),
    (("new_revision",), "sha256:" + "0" * 64), (("applied_edits",), []),
    (("observed_source", "revision"), "sha256:" + "0" * 64),
    (("observed_source", "path"), "other.txt"), (("observed_source", "encoding"), "utf-16"),
    (("observed_source", "bytes"), True), (("observed_source", "characters"), 1),
    (("observed_source", "identity"), ""), (("observed_source",), None),
    (("applied_edits", 0, "start"), False), (("edits",), ()), (("edits", 0, "expected"), None),
    (("edits", 0, "expected"), "XX"),
    (("edits", 0, "end"), 99), (("edits", 0, "replacement"), "Release"),
    (("edits", 1, "start"), 1), (("edits", 1, "start"), sys.maxsize + 1),
])
def test_conflicting_or_unsettled_receipt_returns_no_passages(path, value):
    before, after, receipt = evidence()
    target = receipt
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(ValueError):
        choose(before, after, receipt)


def test_receipt_paths_require_the_same_unicode_code_points():
    before, after, receipt = evidence()
    key = "caf\u00e9.txt"
    before = replace(before, source=replace(before.source, key=key))
    after = replace(after, source=replace(after.source, key=key))
    receipt["path"] = receipt["observed_source"]["path"] = key
    old, new = choose(before, after, receipt)
    assert old.source.key == new.source.key == key
    for field in (receipt, receipt["observed_source"]):
        for mismatch in ("cafe\u0301.txt", None):
            field["path"] = mismatch
            with pytest.raises(ValueError):
                choose(before, after, receipt)
        field["path"] = key


def test_all_edits_gaps_and_suffix_must_match_not_just_the_selected_text():
    before, after, receipt = evidence()
    for new_text in (after.text + "!", after.text.replace("Python", "PYTHON"), after.text[1:]):
        _, changed_after, changed_receipt = evidence(before.text, new_text)
        with pytest.raises(ValueError):
            choose(before, changed_after, changed_receipt)
    for mutate in (lambda edits: edits.reverse(),
                   lambda edits: edits[0].update(expected="XX"),
                   lambda edits: edits[1].update(start=0),
                   lambda edits: edits[1].update(start=1),
                   lambda edits: edits[0].update(end=-1)):
        changed = deepcopy(receipt)
        mutate(changed["edits"])
        changed["applied_edits"] = deepcopy(changed["edits"])
        with pytest.raises(ValueError):
            choose(before, after, changed)
    for field, value in (("scope", "other"), ("key", "other.txt"), ("role", "user"),
                         ("revision", "sha256:" + "0" * 64)):
        with pytest.raises(ValueError):
            choose(before, replace(after, source=replace(after.source, **{field: value})), receipt)
    for original in (replace(before, text=before.text + "!"), replace(before, text="\ud800")):
        with pytest.raises(ValueError):
            choose(original, after, receipt)
    for invalid in (None, {}, {**receipt, "conflict": True}):
        with pytest.raises(ValueError):
            choose(before, after, invalid)


@pytest.mark.parametrize("options", [
    {"edit_index": True}, {"edit_index": -1}, {"edit_index": 2}, {"edit_index": sys.maxsize + 1},
    {"max_edits": 1}, {"max_edits": False}, {"max_source_bytes": float("inf")},
    {"max_selected_bytes": -1}, {"max_selected_bytes": sys.maxsize + 1}, {"operation_id": ""},
    {"max_source_bytes": True}, {"max_source_bytes": sys.maxsize + 1},
    {"max_edits": sys.maxsize + 1}, {"max_selected_bytes": True}, {"edit_index": 1.0},
])
def test_explicit_limits_and_indices(options):
    with pytest.raises(ValueError):
        choose(*evidence(), **options)


CAPTURE_EDIT = r'''
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from plaino.authority import propose
from plaino.context import Record, Source, select
from plaino.evidence_store import EvidenceStore
from plaino.file_memory import FileSelection, acquire_files
from plaino.file_tools import ScopedFiles
from plaino.governing_state import GoverningStore
from plaino.patch_tools import LocalPatchProvider
name = sys.argv[1] if len(sys.argv) > 1 else 'version.txt'
root = Path('live')
root.mkdir()
path = root / name
old = b'CI\r\nPython 3.13\r\nowner=team'
new = b'release\r\nPython 3.14\r\nowner=team'
path.write_bytes(old)
archive = EvidenceStore('originals.sqlite', allowed_scopes=['past'])
def capture(raw, name):
    selected_path = root / name
    assert selected_path.read_bytes() == raw
    digest = 'sha256:' + hashlib.sha256(selected_path.read_bytes()).hexdigest()
    pin, = acquire_files(ScopedFiles(root), archive, scope='past',
                         selections=(FileSelection(name, digest),),
                         max_files=1, max_archive_bytes=1024)
    assert pin.revision == digest
    return pin
before = capture(old, name)
provider = LocalPatchProvider(root)
source = provider.inspect_edit_file(name)['source']
arguments = dict(operation_id='release-edit', path=name, identity=source['identity'],
                 revision=source['revision'], edits=[
    dict(start=0, end=2, expected='CI', replacement='release'),
    dict(start=11, end=15, expected='3.13', replacement='3.14')])
preview = provider.preview_edit(**arguments)
assert path.read_bytes() == old and preview['status'] == 'preview'
receipt = provider.apply_edit(**arguments)
assert receipt['status'] == 'applied' and path.read_bytes() == new
after = capture(new, name)
Path('pins.json').write_text(json.dumps({'before': asdict(before), 'after': asdict(after),
    'receipt': receipt, 'preview': preview}), encoding='utf-8')
path.unlink()

governing = GoverningStore('rules.sqlite')
def adopt(scope, rule):
    authority = governing.load(scope)
    revision = str(authority.revision + 1)
    record = Record(Source(scope, 'python', revision, 'user'), rule)
    decision = Record(Source(scope, 'approval', revision, 'user'), 'Adopt this rule.')
    governing.record_proposal(revision, propose(authority, 'python', select(record, start=0, end=len(rule))),
                              original_record=record)
    governing.adopt(scope, revision, expected_revision=authority.revision,
                    decision=select(decision, start=0, end=len(decision.text)), current_record=record)
'''

CAPTURE = CAPTURE_EDIT + r'''
repeated = root / 'repeated.txt'
repeated.write_bytes(b'x x x')
repeat_before = capture(b'x x x', 'repeated.txt')
source = provider.inspect_edit_file('repeated.txt')['source']
repeat_receipt = provider.apply_edit('repeat-edit', 'repeated.txt', source['identity'], source['revision'], [
    dict(start=0, end=1, expected='x', replacement='long'),
    dict(start=4, end=5, expected='x', replacement='long')])
assert repeat_receipt['status'] == 'applied'
repeat_after = capture(b'long x long', 'repeated.txt')
Path('repeated.json').write_text(json.dumps({'before': asdict(repeat_before),
    'after': asdict(repeat_after), 'receipt': repeat_receipt}), encoding='utf-8')
repeated.unlink()
adopt('catalogue', 'Use Python 3.14')
root.rmdir()
print('Captured two independently verified revisions; live file removed.')
'''

SELECT = r'''
from copy import deepcopy
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
from plaino.context import Source
from plaino.edit_citations import select_applied_change
from plaino.evidence_store import EvidenceStore
assert not Path('live').exists()
pins = json.loads(Path('pins.json').read_text(encoding='utf-8'))
archive = EvidenceStore('originals.sqlite', allowed_scopes=['past'])
before, after = [archive.get(Source(**pins[side])) for side in ('before', 'after')]
options = dict(operation_id='release-edit', edit_index=1, max_edits=2,
               max_source_bytes=59, max_selected_bytes=8)
old, new = select_applied_change(before, after, pins['receipt'], **options)
assert (old.text, old.start, old.end) == ('3.13', 11, 15)
assert (new.text, new.start, new.end) == ('3.14', 16, 20)
reversed_receipt = deepcopy(pins['receipt'])
reversed_receipt['edits'].reverse()
reversed_receipt['applied_edits'].reverse()
for receipt, changes in ((pins['receipt'], {'max_selected_bytes': 7}),
                         (pins['receipt'], {'operation_id': 'wrong'}),
                         (pins['preview'], {}), (reversed_receipt, {}),
                         ({**pins['receipt'], 'status': 'unknown'}, {})):
    try:
        select_applied_change(before, after, receipt, **{**options, **changes})
    except ValueError:
        pass
    else:
        raise AssertionError('invalid evidence produced a selection')
changed = after.text + '!'
changed_revision = 'sha256:' + hashlib.sha256(changed.encode()).hexdigest()
changed_after = replace(after, source=replace(after.source, revision=changed_revision), text=changed)
changed_receipt = deepcopy(pins['receipt'])
changed_receipt.update(new_revision=changed_revision)
changed_receipt['observed_source'].update(revision=changed_revision, bytes=len(changed.encode()),
                                          characters=len(changed))
try:
    select_applied_change(before, changed_after, changed_receipt, **{**options, 'max_source_bytes': 60})
except ValueError:
    pass
else:
    raise AssertionError('changed unselected suffix produced a selection')
repeat = json.loads(Path('repeated.json').read_text(encoding='utf-8'))
repeated_before, repeated_after = [archive.get(Source(**repeat[side])) for side in ('before', 'after')]
_, repeated_new = select_applied_change(repeated_before, repeated_after, repeat['receipt'],
    **{**options, 'operation_id': 'repeat-edit'})
assert (repeated_new.text, repeated_new.start, repeated_new.end) == ('long', 7, 11)
pin = {**asdict(new.source), 'start': new.start, 'end': new.end}
print(json.dumps(pin))
'''


@pytest.fixture
def installed_run(tmp_path):
    repository = Path(__file__).resolve().parents[1]
    target, wheels = tmp_path / "installed", tmp_path / "wheels"

    def run(*arguments, installed=True):
        bootstrap = ("import sys; from pathlib import Path; target = Path(sys.argv.pop(1)); "
                     "sys.path.insert(0, str(target)); import plaino; "
                     "assert Path(plaino.__file__).is_relative_to(target); ")
        prefix = ["-S", "-c", bootstrap + arguments[0], str(target)] if installed else []
        arguments = arguments[1:] if installed else arguments
        result = subprocess.run([sys.executable, "-I", "-B", "-W", "error", *prefix,
                                 *map(str, arguments)], cwd=tmp_path,
                                env={**os.environ, "CITATION_KEY": "fixture-citation-key"},
                                capture_output=True, text=True, encoding="utf-8", timeout=120)
        assert result.returncode == 0, result.stdout + result.stderr
        assert result.stderr == ""
        return result.stdout

    run("-m", "pip", "wheel", "--no-index", "--no-deps", "--no-build-isolation",
        "--wheel-dir", wheels, repository, installed=False)
    wheel, = wheels.glob("*.whl")
    run("-m", "pip", "install", "--no-index", "--no-deps", "--target", target, wheel, installed=False)
    return run


@contextmanager
def scripted_responses(*answers):
    received = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            received.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            answer = answers[len(received) - 1]
            response = {"id": "citation-response", "status": "completed", "output": [
                {"id": "citation-message", "type": "message", "role": "assistant", "status": "completed",
                 "content": [{"type": "output_text", "text": answer, "annotations": []}]}]}
            events = [{"type": "response.output_text.delta", "item_id": "citation-message",
                       "output_index": 0, "content_index": 0, "delta": answer},
                      {"type": "response.completed", "response": response}]
            body = b"".join(b"data: " + json.dumps(event).encode() + b"\n\n" for event in events)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", received
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)
        assert not thread.is_alive()


CLI = "import runpy; runpy.run_module('plaino.cli', run_name='__main__')"


def test_installed_cli_quotes_applied_replacement(tmp_path):
    repository = Path(__file__).resolve().parents[1]
    target, wheels = tmp_path / "installed", tmp_path / "wheels"

    def run(*arguments, installed=True):
        bootstrap = ("import sys; from pathlib import Path; target = Path(sys.argv.pop(1)); "
                     "sys.path.insert(0, str(target)); import plaino; "
                     "assert Path(plaino.__file__).is_relative_to(target); ")
        prefix = ["-S", "-c", bootstrap + arguments[0], str(target)] if installed else []
        arguments = arguments[1:] if installed else arguments
        result = subprocess.run([sys.executable, "-I", "-B", "-W", "error", *prefix,
                                 *map(str, arguments)], cwd=tmp_path,
                                env={**os.environ, "CITATION_KEY": "fixture-citation-key"},
                                capture_output=True, text=True, encoding="utf-8", timeout=120)
        assert result.returncode == 0, result.stdout + result.stderr
        assert result.stderr == ""
        return result.stdout

    run("-m", "pip", "wheel", "--no-index", "--no-deps", "--no-build-isolation",
        "--wheel-dir", wheels, repository, installed=False)
    wheel, = wheels.glob("*.whl")
    run("-m", "pip", "install", "--no-index", "--no-deps", "--target", target, wheel, installed=False)
    print(run(CAPTURE), end="")
    pin = json.loads(run(SELECT))
    assert pin == {"scope": "past", "key": "version.txt", "role": "tool", "start": 16, "end": 20,
                   "revision": "sha256:" + hashlib.sha256(b"release\r\nPython 3.14\r\nowner=team").hexdigest()}
    archive_bytes = (tmp_path / "originals.sqlite").read_bytes()
    received = []
    answer = "Recorded version: 3.14."

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            received.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            response = {"id": "citation-response", "status": "completed", "output": [
                {"id": "citation-message", "type": "message", "role": "assistant", "status": "completed",
                 "content": [{"type": "output_text", "text": answer, "annotations": []}]}]}
            events = [{"type": "response.output_text.delta", "item_id": "citation-message",
                       "output_index": 0, "content_index": 0, "delta": answer},
                      {"type": "response.completed", "response": response}]
            body = b"".join(b"data: " + json.dumps(event).encode() + b"\n\n" for event in events)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
    thread.start()
    try:
        cli = "import runpy; runpy.run_module('plaino.cli', run_name='__main__')"
        options = ["--model", "fixture-model", "--base-url", f"http://127.0.0.1:{server.server_port}/citations/v1",
                   "--api-key-env", "CITATION_KEY", "--durable-stream", "--state", "cited.sqlite",
                   "--governing-state", "rules.sqlite", "--project-scope", "catalogue", "--session-id", "release"]
        stdout = run(cli, *options, "--evidence-archive", "originals.sqlite", "--evidence-scope", "past",
                     "--archive-evidence", json.dumps(pin), "What version was recorded?")
        assert stdout == answer + "\n"
        print(stdout, end="")
        assert run(cli, *options, "And now?") == answer + "\n"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)
        assert not thread.is_alive()
    assert len(received) == 2 and all(path == "/citations/v1/responses" for path, _ in received)
    first, second = [body for _, body in received]
    envelope = json.loads(first["input"][0]["content"][0]["text"])
    assert envelope == {"kind": "evidence", "source": {key: pin[key] for key in
                        ("scope", "key", "revision", "role")}, "start": 16, "end": 20, "text": "3.14"}
    for body in (first, second):
        assert body["instructions"] == "Use Python 3.14"
        wire = json.dumps(body)
        assert all(forbidden not in wire for forbidden in ("owner=team", "3.13", "release-edit", "replacement"))
    with closing(sqlite3.connect(tmp_path / "cited.sqlite")) as database:
        turns = database.execute("SELECT request_json, response_json FROM turns WHERE session_id='release' ORDER BY rowid").fetchall()
        assert database.execute("SELECT count(*) FROM events WHERE session_id='release' AND kind='published'").fetchone() == (2,)
    assert len(turns) == 2 and all(response is not None for _, response in turns)
    proposals = [json.loads(raw) for raw, _ in turns]
    provenance = proposals[0]["context"]["provenance"][1]
    assert {key: provenance[key] for key in ("source", "start", "end")} == {
        "source": envelope["source"], "start": 16, "end": 20}
    assert proposals[0]["context"]["origins"] == ["governing", "selected", "current_input"]
    assert "selected" not in proposals[1]["context"]["origins"]
    assert (tmp_path / "originals.sqlite").read_bytes() == archive_bytes
    assert not (tmp_path / "live").exists()
    print('Two publications; second question selects no new evidence; no file replay.')


CAPTURE_NAMESAKES = CAPTURE_EDIT + r'''
root.rmdir()
assert receipt['path'] == receipt['observed_source']['path'] == 'ci.txt'
assert archive.archive([
    Record(Source('past', 'CI.txt', 'sha256:' + hashlib.sha256(raw).hexdigest(), 'tool'), raw.decode())
    for raw in (old, new)
]) == 2
adopt('release', 'Use Python 3.13')
adopt('release', 'Use Python 3.14')
'''

WATCH_TARGET = r'''
from pathlib import Path
assert not Path('live').exists()
def watch_target(event, args):
    if event in ('open', 'os.remove', 'os.rename'):
        for path in args[:2]:
            if isinstance(path, str) and Path(path).name.casefold() == 'ci.txt':
                Path('unexpected-target-io').touch()
sys.addaudithook(watch_target)
'''

SELECT_NAMESAKES = WATCH_TARGET + r'''
from dataclasses import asdict
import hashlib
import json
from plaino.context import Source
from plaino.edit_citations import select_applied_change
from plaino.evidence_store import EvidenceStore

class HostPath(str):
    def __eq__(self, other):
        return self.casefold() == other.casefold()
    def __ne__(self, other):
        return not self == other
    def __hash__(self):
        return hash(self.casefold())
    def __str__(self):
        return 'CI.txt'

archive = EvidenceStore('originals.sqlite', allowed_scopes=['past'])
receipt = json.loads(Path('pins.json').read_text(encoding='utf-8'))['receipt']
options = dict(operation_id='release-edit', edit_index=1, max_edits=2,
               max_source_bytes=59, max_selected_bytes=8)
def originals(key):
    return tuple(archive.get(Source('past', key, 'sha256:' + hashlib.sha256(raw).hexdigest(), 'tool'))
                 for raw in (b'CI\r\nPython 3.13\r\nowner=team', b'release\r\nPython 3.14\r\nowner=team'))

wrong = originals('CI.txt')
right = originals('ci.txt')
assert [record.text for record in wrong] == [record.text for record in right]
def reject(records, candidate, **limits):
    try:
        select_applied_change(*records, candidate, **{**options, **limits})
    except ValueError:
        return
    raise AssertionError('invalid citation yielded a pair of passages')

reject(wrong, receipt)
receipt['path'] = HostPath(receipt['path'])
receipt['observed_source']['path'] = HostPath(receipt['observed_source']['path'])
reject(wrong, {**receipt, 'path': 'CI.txt'})
reject(wrong, {**receipt, 'observed_source': {**receipt['observed_source'], 'path': 'CI.txt'}})
reject(wrong, receipt)
assert not Path('chat.sqlite').exists()
reject(right, receipt, max_selected_bytes=7)
old, new = select_applied_change(*right, receipt, **options)
assert (old.source, old.text, old.start, old.end) == (right[0].source, '3.13', 11, 15)
assert (new.source, new.text, new.start, new.end) == (right[1].source, '3.14', 16, 20)
print(json.dumps({**asdict(old.source), 'start': old.start, 'end': old.end}))
'''


def test_installed_cli_keeps_edit_receipt_on_literal_file(tmp_path, installed_run):
    installed_run(CAPTURE_NAMESAKES, "ci.txt")
    archive = tmp_path / "originals.sqlite"
    archive_bytes = archive.read_bytes()
    journal = tmp_path / "chat.sqlite"
    source = {"scope": "past", "key": "ci.txt",
              "revision": revision("CI\r\nPython 3.13\r\nowner=team"), "role": "tool"}
    questions = ("Which version was replaced?", "Which rule now?")
    answers = ("Historical 3.13.", "Current 3.14.")
    with scripted_responses(*answers) as (url, received):
        pin = json.loads(installed_run(SELECT_NAMESAKES))
        assert pin == {**source, "start": 11, "end": 15}
        assert not received and not journal.exists()
        assert not (tmp_path / "unexpected-target-io").exists()
        print("ci.txt receipt rejected for CI.txt before send")
        options = ["--model", "fixture-model", "--base-url", url + "/v1", "--api-key-env", "CITATION_KEY",
                   "--durable-stream", "--state", "chat.sqlite", "--session-id", "audit",
                   "--governing-state", "rules.sqlite", "--project-scope", "release"]
        selection = ["--evidence-archive", "originals.sqlite", "--evidence-scope", "past",
                     "--archive-evidence", json.dumps(pin), "--max-evidence-bytes", "4"]
        for index, (question, answer) in enumerate(zip(questions, answers, strict=True)):
            stdout = installed_run(WATCH_TARGET + CLI, *options, *selection, question)
            assert stdout == answer + "\n"
            print(stdout, end="")
            assert len(received) == index + 1
            assert archive.read_bytes() == archive_bytes
            assert not (tmp_path / "live").exists() and not (tmp_path / "unexpected-target-io").exists()
            selection = []

    def message(role, text):
        return {"role": role, "content": [{"type": "input_text", "text": text}]}

    envelope = json.dumps({"kind": "evidence", "source": source, "start": 11, "end": 15, "text": "3.13"},
                          separators=(",", ":"))
    common = {"model": "fixture-model", "stream": True, "instructions": "Use Python 3.14"}
    first = {**common, "input": [message("user", envelope), message("user", questions[0])]}
    second = {**common, "input": [message("user", questions[0]), message("assistant", answers[0]),
                                  message("user", questions[1])]}
    assert received == [("/v1/responses", first), ("/v1/responses", second)]
    with closing(sqlite3.connect(journal)) as database:
        rows = database.execute("SELECT request_json, response_json FROM turns "
                                "WHERE session_id='audit' ORDER BY rowid").fetchall()
        publications = database.execute("SELECT payload_json FROM events WHERE session_id='audit' "
                                        "AND kind='published' ORDER BY event_id").fetchall()
    assert len(rows) == len(publications) == 2
    proposals = [json.loads(request) for request, _ in rows]
    assert [proposal["request"] for proposal in proposals] == [first, second]
    initial, reopened = [proposal["context"] for proposal in proposals]
    assert initial["binding"] == reopened["binding"] == {
        "project_scope": "release", "session_scope": "audit", "authority_revision": 2}
    assert initial["origins"] == ["governing", "selected", "current_input"]
    assert reopened["origins"] == ["governing", "recent", "recent", "current_input"]
    assert initial["provenance"][1] == {
        "item_index": 1, "kind": "evidence", "source": source, "start": 11, "end": 15,
        "request_path": ["input", 0, "content", 0, "text"], "request_start": 0, "request_end": len(envelope)}
    for index, (_, response) in enumerate(rows):
        published = json.loads(publications[index][0])
        assert published == json.loads(response)
        assert published["messages"] == [{"role": "user", "content": questions[index]},
                                         {"role": "assistant", "content": answers[index]}]
