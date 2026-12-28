"""Confirm literal evidence across two pinned originals before governed chat."""

from contextlib import closing
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys

import pytest

from plaino.context import Passage, Record, Source, select
from plaino.context_selection import (
    AmbiguousQuoteError, QuoteNotFoundError, StaleSourceError, locate_quote_in_revision,
)
from plaino.governing_state import GoverningStore
from test_cli import KEY, installed_cli, provider, sse_reply, sse_wire, stream_events


def digest(text):
    return sha256(text.encode("utf-8")).hexdigest()


def pins(original, target):
    return dict(original_sha256=digest(original.text), target_sha256=digest(target.text),
                max_source_bytes=16384, max_selected_bytes=128)


class CaseInsensitive(str):
    def __eq__(self, other):
        return self.casefold() == other.casefold()

    def __ne__(self, other):
        return not self == other

    def __hash__(self):
        return hash(self.casefold())

    def __str__(self):
        return self.casefold()


def test_reviewed_text_is_literal_before_charging_its_bytes():
    original = Record(Source("notes", "key", "one", "user"), "k")
    target = Record(replace(original.source, revision="two"), "\u212a")
    quote = Passage(original.source, 0, 1, CaseInsensitive("\u212a"))
    with pytest.raises(StaleSourceError):
        locate_quote_in_revision(quote, original, target,
                                 **(pins(original, target) | dict(max_selected_bytes=1)))


@pytest.mark.parametrize("field", ["scope", "key", "role", "revision"])
def test_quote_source_identity_uses_literal_labels(field):
    original = Record(Source("notes", "key", "one", "user"), "ok")
    target = Record(replace(original.source, revision="two"), "ok")
    value = getattr(original.source, field)
    quote = Passage(replace(original.source, **{field: CaseInsensitive(value.upper())}), 0, 2, "ok")
    with pytest.raises(StaleSourceError):
        locate_quote_in_revision(quote, original, target, **pins(original, target))


@pytest.mark.parametrize("field", ["scope", "key", "role"])
def test_target_source_identity_uses_literal_labels(field):
    original = Record(Source("notes", "key", "one", "user"), "ok")
    value = getattr(original.source, field)
    target = Record(replace(original.source, revision="two", **{field: CaseInsensitive(value.upper())}), "ok")
    with pytest.raises(ValueError):
        locate_quote_in_revision(select(original, start=0, end=2), original, target, **pins(original, target))


def test_literal_snapshots_preserve_case_distinct_revisions_and_valid_subclasses():
    original = Record(Source(*(CaseInsensitive(value) for value in ("NOTES", "KEY", "A", "USER"))),
                      CaseInsensitive("OK"))
    target = Record(replace(original.source, revision=CaseInsensitive("a")), CaseInsensitive("!OK"))
    quote = Passage(original.source, 0, 2, CaseInsensitive("OK"))
    moved = locate_quote_in_revision(quote, original, target,
                                     **(pins(original, target) | dict(max_source_bytes=5, max_selected_bytes=2)))
    assert moved == Passage(Source("NOTES", "KEY", "a", "USER"), 1, 3, "OK")
    assert all(type(getattr(moved.source, field)) is str for field in ("scope", "key", "revision", "role"))
    assert type(moved.text) is str
    assert str.__str__(quote.text) == "OK" and quote.source is original.source


def test_literal_unicode_character_offsets_and_exact_utf8_limits():
    words = "\U0001f680\r\n\u00e9"
    original = Record(Source("notes", "key", "9", "assistant"), words + "|" + words)
    target = Record(replace(original.source, revision="1"), "\U0001f30d:" + words + "!")
    reviewed = select(original, start=5, end=9)
    limits = pins(original, target) | dict(max_source_bytes=31, max_selected_bytes=8)
    assert locate_quote_in_revision(reviewed, original, target, **limits) == Passage(target.source, 2, 6, words)
    assert reviewed == Passage(original.source, 5, 9, words)
    for name in ("max_source_bytes", "max_selected_bytes"):
        for invalid in (limits[name] - 1, True, -1, float("inf")):
            with pytest.raises(ValueError, match=name):
                locate_quote_in_revision(reviewed, original, target, **(limits | {name: invalid}))
    for changed in (words.replace("\r", ""), words.replace("\u00e9", "e\u0301")):
        other = replace(target, text=changed)
        with pytest.raises(QuoteNotFoundError):
            locate_quote_in_revision(reviewed, original, other, **pins(original, other))


def test_overlapping_matches_reject_even_an_exact_old_offset():
    original = Record(Source("notes", "key", "first", "user"), "aba")
    target = Record(replace(original.source, revision="second"), "ababa")
    with pytest.raises(AmbiguousQuoteError):
        locate_quote_in_revision(select(original, start=0, end=3), original, target, **pins(original, target))


def test_only_the_reviewed_range_and_same_speaker_can_move():
    source = Source("private-scope", "private-key", "private-revision", "user")
    original = Record(source, "secret:alpha")
    target = Record(replace(source, revision="other"), "alpha")
    quote = select(original, start=7, end=12)
    options = pins(original, target)
    for invalid, category in (
        (select(original, start=0, end=0), ValueError),
        (Passage(source, 8, 13, "alpha"), ValueError),
        (Passage(source, 0, 5, "alpha"), StaleSourceError),
        (replace(quote, source=replace(source, role="tool")), StaleSourceError),
        (replace(quote, source=target.source), StaleSourceError),
    ):
        with pytest.raises(category) as caught:
            locate_quote_in_revision(invalid, original, target, **options)
        assert not any(value in str(caught.value) for value in ("secret", "private-", "alpha"))
    for change in (dict(scope="elsewhere"), dict(key="other"), dict(role="tool"),
                   dict(revision=source.revision), dict(revision="private-\ud800")):
        other = replace(target, source=replace(target.source, **change))
        with pytest.raises(ValueError) as caught:
            locate_quote_in_revision(quote, original, other, **options)
        assert "private-" not in str(caught.value)


def test_both_complete_digests_are_required_before_search():
    original = Record(Source("notes", "key", "one", "tool"), "reviewed|private-tail")
    target = Record(replace(original.source, revision="two"), "reviewed|reviewed|private-tail")
    quote = select(original, start=0, end=8)
    options = pins(original, target)
    for field in ("original_sha256", "target_sha256"):
        for invalid in (None, "F" * 64, "a" * 63):
            with pytest.raises(ValueError, match="digest"):
                locate_quote_in_revision(quote, original, target, **(options | {field: invalid}))
    for before, after in ((replace(original, text=original.text + "!"), target),
                          (original, replace(target, text=target.text + "!"))):
        with pytest.raises(StaleSourceError) as caught:
            locate_quote_in_revision(quote, before, after, **options)
        for private in ("private-tail", "reviewed", options["original_sha256"], options["target_sha256"]):
            assert private not in str(caught.value)
    with pytest.raises(ValueError, match="valid UTF-8"):
        locate_quote_in_revision(quote, original, replace(target, text="reviewed\ud800"), **options)


CAPTURE = '''
from dataclasses import asdict
from hashlib import sha256
from plaino.authority import propose
from plaino.context import Record, Source, select
from plaino.file_memory import FileSelection, acquire_files
from plaino.file_tools import ScopedFiles
from plaino.governing_state import GoverningStore

rules = GoverningStore("rules.sqlite")
receipts = []
for text in json.loads(sys.argv[1]):
    raw = text.encode("utf-8")
    Path("notes.txt").write_bytes(raw)
    digest = sha256(raw).hexdigest()
    pin, = acquire_files(ScopedFiles("."), archive, scope="release-notes",
                         selections=(FileSelection("notes.txt", "sha256:" + digest),),
                         max_files=1, max_archive_bytes=1024)
    receipts.append({"source": asdict(pin), "digest": digest})
    if len(receipts) == 1:
        reviewed = select(archive.get(pin), start=0, end=15)
Path("notes.txt").unlink()
for revision, text in enumerate(("Use Python 3.13", "Use Python 3.14")):
    rule = Record(Source("project", "python", str(revision), "user"), text)
    approval = Record(Source("project", "approval", str(revision), "user"), "Adopt")
    proposal = propose(rules.load("project"), "python", select(rule, start=0, end=len(text)))
    rules.record_proposal(str(revision), proposal, original_record=rule)
    rules.adopt("project", str(revision), expected_revision=revision, current_record=rule,
                decision=select(approval, start=0, end=5))
print(json.dumps([asdict(reviewed), receipts]))
'''


REOPEN = '''
from dataclasses import asdict, replace
from plaino.context import Passage, Source
from plaino.context_selection import AmbiguousQuoteError, StaleSourceError, locate_quote_in_revision

retained, receipts = json.loads(sys.argv[1])
reviewed = Passage(**(retained | {"source": Source(**retained["source"])}))
original, target, repeated = [archive.get(Source(**receipt["source"])) for receipt in receipts]
def locate(candidate, receipt):
    return locate_quote_in_revision(reviewed, original, candidate,
                                    original_sha256=receipts[0]["digest"], target_sha256=receipt["digest"],
                                    max_source_bytes=256, max_selected_bytes=15)
'''


def test_installed_relocate_quote_then_governed_cli(tmp_path, installed_cli, provider):
    _, target = installed_cli
    base_url, posts, replies = provider
    root = Path(__file__).resolve().parents[1]
    assert not tmp_path.resolve().is_relative_to(root)
    assert not target.resolve().is_relative_to(root)
    bootstrap = f"import sys, runpy, json\nfrom pathlib import Path\nsys.path.insert(0, {str(target)!r})\n"
    bootstrap += '''
from plaino import context_selection
assert Path(context_selection.__file__).resolve().is_relative_to(Path(sys.path[0]).resolve())
'''
    open_archive = '''
from plaino.evidence_store import EvidenceStore
archive = EvidenceStore("archive.sqlite", allowed_scopes=("release-notes",))
'''

    def installed(script, *args):
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-W", "error", "-c", bootstrap + script, *args],
            cwd=tmp_path, env={**os.environ, "CHAT_KEY": KEY}, capture_output=True, encoding="utf-8", timeout=30,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert result.stderr == ""
        return result.stdout

    words = "Use Python 3.13"
    texts = [words + "\r\nold tail", "Note:\r\n" + words + "\r\nnew tail", words + "\r\n" + words]
    sources = [dict(scope="release-notes", key="notes.txt", revision="sha256:" + digest(text), role="tool")
               for text in texts]
    saved = installed(open_archive + CAPTURE, json.dumps(texts))
    assert json.loads(saved) == [
        dict(source=sources[0], start=0, end=15, text=words),
        [dict(source=source, digest=digest(text)) for source, text in zip(sources, texts, strict=True)],
    ]
    assert not (tmp_path / "notes.txt").exists()
    rules = tmp_path / "rules.sqlite"
    archive = tmp_path / "archive.sqlite"
    before = (archive.read_bytes(), rules.read_bytes())
    assert installed(open_archive + REOPEN + '''
class CaseInsensitive(str):
    def __eq__(self, other):
        return self.casefold() == other.casefold()
    def __ne__(self, other):
        return not self == other

bad_quote = Passage(original.source, 0, 1, CaseInsensitive("\\u212a"))
short_original = replace(original, text="k")
short_target = replace(target, text="\\u212a")
from hashlib import sha256
def digest(text):
    return sha256(text.encode("utf-8")).hexdigest()
try:
    locate_quote_in_revision(bad_quote, short_original, short_target,
                            original_sha256=digest("k"), target_sha256=digest("\\u212a"),
                            max_source_bytes=4, max_selected_bytes=1)
except StaleSourceError:
    pass
else:
    raise AssertionError("nonliteral quotation accepted")
for field in ("scope", "key", "revision", "role"):
    wrong_source = replace(original.source, **{field: CaseInsensitive(getattr(original.source, field).upper())})
    wrong_quote = replace(reviewed, source=wrong_source)
    try:
        locate_quote_in_revision(wrong_quote, original, target,
                                original_sha256=receipts[0]["digest"], target_sha256=receipts[1]["digest"],
                                max_source_bytes=256, max_selected_bytes=15)
    except StaleSourceError:
        pass
    else:
        raise AssertionError("nonliteral source accepted")
print("literal text and source pins rejected")
''', saved).strip() == "literal text and source pins rejected"
    assert not posts and not (tmp_path / ".state").exists()
    assert (archive.read_bytes(), rules.read_bytes()) == before
    moved = json.loads(installed(open_archive + REOPEN + '''
print(json.dumps(asdict(locate(target, receipts[1]))))
''', saved))
    assert moved == dict(source=sources[1], start=7, end=22, text=words)
    assert not posts and not (tmp_path / ".state").exists()
    assert (archive.read_bytes(), rules.read_bytes()) == before

    confirmed = dict(**moved["source"], start=moved["start"], end=moved["end"])
    question = "Which Python versions were historical and current?"
    answer = "Historical 3.13; current 3.14"
    replies.append(sse_reply(sse_wire(stream_events(answer))))
    state = tmp_path / ".state" / "relocated.sqlite"
    state.parent.mkdir()
    result = installed(
        "runpy.run_module('plaino.cli', run_name='__main__')", "--durable-stream", "--state", ".state/relocated.sqlite",
        "--session-id", "release", "--model", "fixture", "--api-key-env", "CHAT_KEY",
        "--base-url", base_url.removesuffix("/v1") + "/relocated/v1",
        "--governing-state", "rules.sqlite", "--project-scope", "project",
        "--evidence-archive", "archive.sqlite", "--evidence-scope", "release-notes",
        "--archive-evidence", json.dumps(confirmed), question,
    )
    assert result == answer + "\n"
    print(result, end="")
    assert [post["path"] for post in posts] == ["/relocated/v1/responses"]
    envelope = json.dumps(dict(kind="evidence", source=sources[1], start=7, end=22, text=words),
                          separators=(",", ":"))
    assert posts[0]["body"] == {
        "model": "fixture", "stream": True, "instructions": "Use Python 3.14",
        "input": [{"role": "user", "content": [{"type": "input_text", "text": text}]}
                  for text in (envelope, question)],
    }
    with closing(sqlite3.connect(state)) as database:
        (request,), = database.execute("SELECT request_json FROM turns WHERE session_id='release'")
    journal = json.loads(request)
    assert journal["request"] == posts[0]["body"]
    assert journal["context"]["origins"] == ["governing", "selected", "current_input"]
    assert journal["context"]["provenance"][1] == {
        "item_index": 1, "kind": "evidence", "source": sources[1], "start": 7, "end": 22,
        "request_path": ["input", 0, "content", 0, "text"], "request_start": 0, "request_end": len(envelope),
    }

    databases = (archive, rules, state)
    snapshot = [path.read_bytes() for path in databases]
    assert installed(open_archive + REOPEN + '''
changed = replace(target, text=target.text.replace("new tail", "bad tail"))
assert changed != target
for candidate, receipt, category in ((repeated, receipts[2], AmbiguousQuoteError),
                                     (changed, receipts[1], StaleSourceError)):
    try:
        locate(candidate, receipt)
    except category:
        print(category.__name__)
    else:
        raise AssertionError("unexpected selection")
''', saved).splitlines() == ["AmbiguousQuoteError", "StaleSourceError"]
    assert len(posts) == 1
    assert [path.read_bytes() for path in databases] == snapshot
    assert (archive.read_bytes(), rules.read_bytes()) == before
    with closing(sqlite3.connect(archive)) as database:
        assert set(database.execute(
            "SELECT scope, source_key, revision, role, original_text FROM plaino_evidence_records"
        )) == {(*source.values(), text) for source, text in zip(sources, texts, strict=True)}
    current = GoverningStore(rules, read_only=True).load("project")
    assert [entry.proposal.passage.text for entry in current.history] == [words, "Use Python 3.14"]
    assert [item.text for item in current.instructions] == ["Use Python 3.14"]
