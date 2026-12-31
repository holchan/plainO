from contextlib import closing
from dataclasses import asdict
import gc
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import tempfile
import venv
import warnings

import pytest

from plaino.cancellation import CancellationRequested, CancellationToken
from plaino.file_tools import ScopedFiles
from plaino.grant_store import GrantStore
from plaino.search_tools import (
    ProviderUnavailable, ScopedSearch, SearchRequest, SearchSources, StandardSearchProvider,
    register_search_tools,
)
from plaino.store import TurnStore
from plaino.tools import ToolRegistry
from test_cli import completed, installed_cli, provider as responses_server


LIMITS = {"max_files": 100, "max_bytes": 4096, "max_results": 100}


def revision(raw):
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def dispatch(registry, name, call_id="call", **arguments):
    result = registry.dispatch({"name": name, "call_id": call_id,
                                "arguments": json.dumps(arguments)})
    assert result["call_id"] == call_id
    return json.loads(result["output"])


class RegexFixtureProvider:
    """Independent test engine using the same real scoped access, without a model."""

    def execute(self, sources, request):
        results = []
        seen = set()
        anchor = request.after_match
        for candidate in sources.paths():
            path = candidate["path"]
            seen.add(path)
            if request.operation == "file_discovery":
                found = [candidate] if re.search(re.escape(request.query), path) else []
            else:
                snapshot = sources.read(path)
                if snapshot is None:
                    if "max_bytes" in sources.reasons:
                        break
                    continue
                found = ({"source": snapshot["source"], "start": match.start(),
                          "end": match.end(), "text": match.group()}
                         for match in re.finditer(re.escape(request.query), snapshot["text"],
                                                  re.IGNORECASE if request.ignore_case else 0))
            for result in found:
                if anchor:
                    if (path, result["source"]["revision"], result["start"], result["end"]) == anchor:
                        anchor = None
                    continue
                if len(results) >= request.max_results:
                    sources.reasons.add("max_results")
                    break
                results.append(result)
            if anchor and path == anchor[0]:
                sources.issue(path, "stale_match")
                break
            if "max_results" in sources.reasons:
                break
        if not sources.reasons and all(issue["code"] == "binary_file" for issue in sources.issues):
            for path, _ in request.expected_revisions:
                if path not in seen:
                    sources.issue(path, "source_changed")
        return sources.outcome(results)


@pytest.fixture(params=[StandardSearchProvider, RegexFixtureProvider], ids=["standard", "regex-fixture"])
def provider(request):
    return request.param()


@pytest.fixture(params=[False, True], ids=["direct", "registry"])
def invoke(tmp_path, provider, request):
    registry = ToolRegistry()
    search = register_search_tools(registry, allowed_root=tmp_path, provider=provider)
    sequence = 0

    def call(name="search_text", **arguments):
        nonlocal sequence
        sequence += 1
        values = {**LIMITS, **arguments}
        if request.param:
            return dispatch(registry, name, str(sequence), **values)
        return getattr(search, name)(**values)

    return call


@pytest.mark.parametrize("registered", [False, True], ids=["direct", "registry"])
def test_exact_one_entry_completes_with_pinned_evidence(tmp_path, provider, registered, monkeypatch):
    file = tmp_path / "only.txt"
    file.write_bytes(b"hit")
    before = file.stat()
    root = tmp_path.stat()
    pin = "sha256:63d04dee7c50f6fb120287649c32b5e32d4e8e4fc90a9083adc98f9baac63691"
    registry = ToolRegistry()

    def forbidden(*args):
        pytest.fail("idle registration or discovery accessed source contents")

    with monkeypatch.context() as patch:
        patch.setattr(os, "scandir", forbidden)
        patch.setattr(os, "read", forbidden)
        search = register_search_tools(registry, allowed_root=tmp_path, provider=provider, max_entries=1)
        assert [spec["name"] for spec in registry.specifications()] == ["discover_files", "search_text"]

    sequence = 0

    def call(name, **arguments):
        nonlocal sequence
        sequence += 1
        limits = {"max_files": 1, "max_bytes": 3, "max_results": 1}
        if registered:
            return dispatch(registry, name, str(sequence), **limits, **arguments)
        return getattr(search, name)(**limits, **arguments)

    expected = {
        "kind": "text_search", "status": "complete", "limits_reached": [], "issues": [],
        "files_considered": 1, "bytes_read": 3, "entries_considered": 1,
        "results": [{"source": {
            "path": "only.txt", "scope": f"{root.st_dev}:{root.st_ino}",
            "identity": f"{before.st_dev}:{before.st_ino}", "revision": pin,
            "encoding": "utf-8", "bytes": 3, "characters": 3,
        }, "start": 0, "end": 3, "text": "hit"}],
    }
    assert call("search_text", query="hit", expected_revisions={"only.txt": pin}) == expected
    assert call("search_text", query="hit", expected_revisions={"only.txt": pin}) == expected
    with monkeypatch.context() as patch:
        patch.setattr(os, "read", forbidden)
        discovered = call("discover_files", query="only")
    assert discovered == {
        "kind": "file_discovery", "status": "complete", "limits_reached": [], "issues": [],
        "files_considered": 1, "bytes_read": 0, "entries_considered": 1,
        "results": [{"path": "only.txt", "scope": f"{root.st_dev}:{root.st_ino}",
                     "identity": f"{before.st_dev}:{before.st_ino}", "bytes": 3,
                     "revision": None, "content_inspected": False}],
    }
    after = file.stat()
    assert file.read_bytes() == b"hit"
    assert (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns) == (
        before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns,
    )


def test_after_match_rechecks_ordered_nonoverlapping_hits_across_files(tmp_path, invoke):
    (tmp_path / "a.txt").write_bytes(b"aa aa")
    raw = "\U0001f642\r\nAaAaAa".encode()
    file = tmp_path / "b.txt"
    file.write_bytes(raw)
    (tmp_path / "c.txt").write_bytes(b"aA")
    anchor = {"path": file.name, "revision": revision(raw), "start": 5, "end": 7}
    options = dict(query="aa", ignore_case=True, expected_revisions={file.name: revision(raw)},
                   after_match=anchor, max_results=1, max_files=3, max_bytes=5 + len(raw) + 2)
    page = invoke(**options)
    assert page["status"] == "truncated" and page["limits_reached"] == ["max_results"]
    assert (page["files_considered"], page["bytes_read"]) == (3, 5 + len(raw) + 2)
    hit, = page["results"]
    assert (hit["source"]["path"], hit["start"], hit["end"], hit["text"]) == ("b.txt", 7, 9, "Aa")
    anchor.update(start=7, end=9)
    last = invoke(**options)
    assert last["status"] == "complete" and last["limits_reached"] == []
    final, = last["results"]
    assert (final["source"]["path"], final["start"], final["text"]) == ("c.txt", 0, "aA")
    exhausted = invoke(**{**options, "after_match": dict(path="c.txt", revision=revision(b"aA"), start=0, end=2),
                          "expected_revisions": {"c.txt": revision(b"aA")}})
    assert exhausted["status"] == "complete" and exhausted["results"] == []
    for start, end, mode in [(4, 6, True), (5, 8, True), (5, 7, False), (9, 11, True)]:
        anchor.update(start=start, end=end)
        rejected = invoke(**{**options, "ignore_case": mode})
        assert rejected["status"] == "stale" and rejected["results"] == []
        assert rejected["issues"] == [{"path": file.name, "code": "stale_match"}]
    anchor.update(start=5, end=7)
    file.write_bytes(raw.replace(b"Aa", b"aa"))
    stale = invoke(**options)
    assert stale["status"] == "stale" and stale["results"] == []
    assert stale["issues"] == [{"path": file.name, "code": "stale_revision"}]


def test_after_match_validation_and_detached_provider_request(tmp_path):
    requests = []

    class Capture:
        def execute(self, sources, request):
            requests.append(request)
            return {"custom": True}

    registry = ToolRegistry()
    search = register_search_tools(registry, allowed_root=tmp_path, provider=Capture())
    anchor = {"path": "src/x", "revision": revision(b"x"), "start": 0, "end": 1}
    pins = {"src/x": anchor["revision"]}
    options = dict(query="x", path="src", expected_revisions=pins, after_match=anchor, **LIMITS)
    changes = [
        {"expected_revisions": {}}, {"expected_revisions": {"src/x": revision(b"y")}},
        {"path": "other"}, {"exclude": ["src/*"]}, {"include": ["*.py"]},
        {"after_match": []}, {"after_match": {"path": "src/x"}},
        *({"after_match": {**anchor, **fields}} for fields in [
            {"start": False}, {"end": 1.0}, {"start": -1}, {"end": 0}, {"start": 2},
            {"path": "../x"}, {"revision": None}, {"text": "x"},
        ]),
    ]
    for index, change in enumerate(changes):
        invalid = {**options, **change}
        assert search.search_text(**invalid)["error"]["code"] == "invalid_arguments"
        assert dispatch(registry, "search_text", str(index), **invalid)["error"]["code"] == "invalid_arguments"
    assert dispatch(registry, "discover_files", "discovery", query="x", after_match=anchor,
                    **LIMITS)["error"]["code"] == "invalid_arguments"
    assert not requests
    assert search.search_text(**options) == dispatch(registry, "search_text", **options) == {"custom": True}
    anchor.clear()
    pins.clear()
    assert [request.after_match for request in requests] == [("src/x", revision(b"x"), 0, 1)] * 2
    assert all(request.expected_revisions == (("src/x", revision(b"x")),) for request in requests)


def test_after_match_never_restarts_on_incomplete_scan_or_missing_anchor(tmp_path, monkeypatch):
    for name in ("a", "b", "c"):
        (tmp_path / name).write_bytes(b"hit")
    pin = revision(b"hit")
    anchor = {"path": "b", "revision": pin, "start": 0, "end": 3}
    options = dict(query="hit", after_match=anchor, expected_revisions={"b": pin},
                   max_files=3, max_bytes=9, max_results=1)
    for change, entries, files, charged, reason in [
        ({"max_files": 1}, 3, 1, 3, "max_files"), ({"max_bytes": 5}, 3, 2, 3, "max_bytes"),
        ({}, 2, 0, 0, "max_entries"),
    ]:
        page = ScopedSearch(tmp_path, max_entries=entries).search_text(**{**options, **change})
        assert page["status"] == "truncated" and page["limits_reached"] == [reason]
        assert page["results"] == page["issues"] == []
        assert (page["entries_considered"], page["files_considered"], page["bytes_read"]) == (entries, files, charged)
    token = CancellationToken()
    real_read = os.read

    def interrupt(fd, size):
        data = real_read(fd, size)
        token.request("stop before anchor")
        return data

    def deny(fd, size):
        raise PermissionError

    with monkeypatch.context() as patch:
        patch.setattr(os, "read", interrupt)
        with pytest.raises(CancellationRequested, match="stop before anchor"):
            ScopedSearch(tmp_path, cancellation=token).search_text(**options)
        patch.setattr(os, "read", deny)
        denied = ScopedSearch(tmp_path).search_text(**options)
        assert denied["status"] == "unavailable" and denied["results"] == []
        assert {"path": "b", "code": "source_unavailable"} in denied["issues"]
    (tmp_path / "b").unlink()
    missing = ScopedSearch(tmp_path).search_text(**options)
    assert missing["status"] == "stale" and missing["results"] == []
    assert missing["issues"] == [{"path": "b", "code": "source_changed"}]


def test_after_match_preserves_stale_precedence_and_binary_exclusion(tmp_path):
    (tmp_path / "a").write_bytes(b"new")
    (tmp_path / "b").write_bytes(b"hit\x00")
    (tmp_path / "c").write_bytes(b"hit")
    pin = revision(b"hit\x00")
    anchor = dict(path="b", revision=pin, start=0, end=3)
    search = ScopedSearch(tmp_path)
    limited = search.search_text("hit", 3, 6, 1, expected_revisions={"a": revision(b"old"), "b": pin},
                                 after_match=anchor)
    assert limited["status"] == "stale" and limited["limits_reached"] == ["max_bytes"]
    assert limited["issues"] == [{"path": "a", "code": "stale_revision"}] and limited["results"] == []
    binary = search.search_text("hit", 3, 10, 1, expected_revisions={"b": pin}, after_match=anchor)
    assert binary["status"] == "stale" and binary["results"] == []
    assert binary["issues"] == [{"path": "b", "code": "binary_file"}, {"path": "b", "code": "stale_match"}]


def test_literal_unicode_ranges_order_revisions_and_file_selection(tmp_path, invoke):
    # Deliberately create sources in a different order from lexical path order.
    (tmp_path / "z.txt").write_bytes(b"not selected")
    (tmp_path / "notes").mkdir()
    raw = "\ufeffA\U0001f642e\u0301\r\n\U0001f642e\u0301".encode("utf-8")
    (tmp_path / "notes" / "résumé.txt").write_bytes(raw)
    (tmp_path / "a.txt").write_bytes(b"a+b a+b")
    result = invoke(query="\U0001f642e\u0301", include=["*.txt"], exclude=["z.*"])
    assert result["status"] == "complete"
    assert [(m["source"]["path"], m["start"], m["end"], m["text"]) for m in result["results"]] == [
        ("notes/résumé.txt", 2, 5, "\U0001f642e\u0301"),
        ("notes/résumé.txt", 7, 10, "\U0001f642e\u0301"),
    ]
    source = result["results"][0]["source"]
    info = (tmp_path / "notes" / "résumé.txt").stat()
    assert source == {"path": "notes/résumé.txt", "scope": f"{tmp_path.stat().st_dev}:{tmp_path.stat().st_ino}",
                      "identity": f"{info.st_dev}:{info.st_ino}", "revision": revision(raw),
                      "encoding": "utf-8", "bytes": len(raw), "characters": 10}
    assert result["bytes_read"] == len(raw) + 7
    for match in result["results"]:
        evidence = ScopedFiles(tmp_path).read_file(source["path"], source["revision"],
                                                   match["start"], match["end"], 7)
        assert evidence["kind"] == "evidence" and evidence["text"] == match["text"]
    literal = invoke(query="a+b")
    assert [(m["start"], m["end"]) for m in literal["results"]] == [(0, 3), (4, 7)]


def test_ignore_case_preserves_literal_original_ranges_and_pinned_reentry(tmp_path, invoke):
    raw = b"Falcon falcon FALCON a+b A+B"
    file = tmp_path / "Falcon.txt"
    file.write_bytes(raw)
    pin = "sha256:" + hashlib.sha256(raw).hexdigest()
    for query, expected in [
        ("falcon", [(0, 6, "Falcon"), (7, 13, "falcon"), (14, 20, "FALCON")]),
        ("a+b", [(21, 24, "a+b"), (25, 28, "A+B")]),
    ]:
        default = invoke(query=query)
        assert invoke(query=query, ignore_case=False) == default
        assert [(m["start"], m["end"], m["text"]) for m in default["results"]] == [
            (7, 13, "falcon") if query == "falcon" else (21, 24, "a+b"),
        ]
        result = invoke(query=query, ignore_case=True, max_results=len(expected),
                        expected_revisions={"Falcon.txt": pin})
        assert result["status"] == "complete" and result["limits_reached"] == []
        assert result["bytes_read"] == len(raw)
        assert [(m["start"], m["end"], m["text"]) for m in result["results"]] == expected
        for match in result["results"]:
            assert match["source"]["revision"] == pin
            evidence = ScopedFiles(tmp_path).read_file(
                "Falcon.txt", pin, match["start"], match["end"], 32,
            )
            assert evidence["kind"] == "evidence" and evidence["text"] == match["text"]
        bounded = invoke(query=query, ignore_case=True, max_results=1)
        assert bounded["status"] == "truncated"
        assert bounded["limits_reached"] == ["max_results"]
        assert bounded["results"] == result["results"][:1]
    # Content matching never changes filename discovery or filter semantics.
    assert invoke("discover_files", query="falcon")["results"] == []
    assert invoke(query="falcon", ignore_case=True, include=["falcon.*"])["results"] == []
    assert invoke(query="falcon", ignore_case=True, exclude=["Falcon.*"])["results"] == []
    file.write_bytes(b"replacement FALCON")
    stale = invoke(query="falcon", ignore_case=True, expected_revisions={"Falcon.txt": pin})
    assert stale["status"] == "stale" and stale["results"] == []
    assert stale["issues"] == [{"path": "Falcon.txt", "code": "stale_revision"}]


def test_ignore_case_unicode_uses_original_character_coordinates_without_normalization(tmp_path, invoke):
    raw = "\U0001f642\u00c9 \u00e9 E\u0301 e\u0301 \u0130 \u0131 \u017f \u212a \u00df SS AaAAA".encode("utf-8")
    (tmp_path / "unicode.txt").write_bytes(raw)
    pin = "sha256:" + hashlib.sha256(raw).hexdigest()
    # Independent expectations include Unicode regex equivalences, but neither
    # canonical normalization nor expanding casefold (sharp s -> ss).
    for query, expected in [
        ("\u00e9", [(1, 2, "\u00c9"), (3, 4, "\u00e9")]),
        ("e\u0301", [(5, 7, "E\u0301"), (8, 10, "e\u0301")]),
        ("i", [(11, 12, "\u0130"), (13, 14, "\u0131")]),
        ("s", [(15, 16, "\u017f"), (21, 22, "S"), (22, 23, "S")]),
        ("k", [(17, 18, "\u212a")]),
        ("ss", [(21, 23, "SS")]),
        ("aa", [(24, 26, "Aa"), (26, 28, "AA")]),
    ]:
        outcome = invoke(query=query, ignore_case=True)
        assert outcome["status"] == "complete"
        assert [(m["start"], m["end"], m["text"]) for m in outcome["results"]] == expected
        for match in outcome["results"]:
            assert match["source"]["revision"] == pin
            selected = ScopedFiles(tmp_path).read_file(
                "unicode.txt", pin, match["start"], match["end"], 32,
            )
            assert selected["kind"] == "evidence" and selected["text"] == match["text"]


@pytest.mark.parametrize("registered", [False, True], ids=["direct", "registry"])
def test_ignore_case_context_retains_original_qualifiers_and_aggregate_utf8_budget(tmp_path, registered):
    text = "\u00c9 FALCON only; falcon never."
    raw = text.encode("utf-8")
    (tmp_path / "policy.txt").write_bytes(raw)
    registry = ToolRegistry()
    search = register_search_tools(registry, allowed_root=tmp_path)
    for budget in (len(raw) * 2, len(raw) * 2 - 1):
        arguments = {**LIMITS, "query": "falcon", "ignore_case": True,
                     "context_chars": 100, "max_context_bytes": budget}
        outcome = (dispatch(registry, "search_text", str(budget), **arguments) if registered
                   else search.search_text(**arguments))
        assert outcome["status"] == ("complete" if budget == len(raw) * 2 else "truncated")
        assert outcome["limits_reached"] == ([] if budget == len(raw) * 2 else ["max_context_bytes"])
        assert outcome["bytes_read"] == len(raw)
        assert [(m["start"], m["end"], m["text"]) for m in outcome["results"]] == [
            (2, 8, "FALCON"), (15, 21, "falcon"),
        ]
        for index, match in enumerate(outcome["results"]):
            assert match["source"]["revision"] == revision(raw)
            if index == 0 or budget == len(raw) * 2:
                assert match["context"] == {"start": 0, "end": 28, "text": text}
                selected = ScopedFiles(tmp_path).read_file("policy.txt", revision(raw), 0, 28, len(raw))
                assert selected["kind"] == "evidence" and selected["text"] == text
            else:
                assert "context" not in match


@pytest.mark.parametrize("registered", [False, True], ids=["direct", "registry"])
def test_context_preserves_qualifying_sentence_and_original_match(tmp_path, registered):
    raw = b"Use Falcon staging only; never production."
    (tmp_path / "policy.txt").write_bytes(raw)
    registry = ToolRegistry()
    search = register_search_tools(registry, allowed_root=tmp_path)
    sequence = 0

    def call(**options):
        nonlocal sequence
        sequence += 1
        if registered:
            return dispatch(registry, "search_text", str(sequence), query="Falcon", **LIMITS, **options)
        return search.search_text("Falcon", **LIMITS, **options)

    original = call()
    assert call(context_chars=0, max_context_bytes=0) == original
    assert call(context_chars=0, max_context_bytes=100) == original
    result = call(context_chars=100, max_context_bytes=42)
    assert result["status"] == "complete" and result["limits_reached"] == []
    match, = result["results"]
    context = match.pop("context")
    assert match == original["results"][0]
    assert (match["start"], match["end"], match["text"]) == (4, 10, "Falcon")
    assert match["source"]["revision"] == revision(raw)
    assert context == {"start": 0, "end": 42, "text": "Use Falcon staging only; never production."}
    selected = ScopedFiles(tmp_path).read_file(
        "policy.txt", match["source"]["revision"], context["start"], context["end"], 42,
    )
    assert selected["kind"] == "evidence" and selected["text"] == context["text"]
    assert result["bytes_read"] == 42


@pytest.mark.parametrize("registered", [False, True], ids=["direct", "registry"])
def test_context_unicode_intervals_overlap_budget_and_single_snapshot(tmp_path, monkeypatch, registered):
    raw = "\ufeffA\U0001f642e\u0301\r\n\U0001f642e\u0301".encode("utf-8")
    (tmp_path / "notes.txt").write_bytes(raw)
    registry = ToolRegistry()
    search = register_search_tools(registry, allowed_root=tmp_path)
    reads = []
    real_read = os.read

    def counted_read(fd, size):
        data = real_read(fd, size)
        reads.append(data)
        return data

    monkeypatch.setattr(os, "read", counted_read)

    def call(budget):
        reads.clear()
        arguments = {**LIMITS, "query": "\U0001f642e\u0301", "context_chars": 2,
                     "max_context_bytes": budget}
        result = (dispatch(registry, "search_text", str(budget), **arguments) if registered
                  else search.search_text(**arguments))
        assert reads == [raw]
        assert result["bytes_read"] == len(raw)
        return result

    exact = call(22)
    assert exact["status"] == "complete" and exact["limits_reached"] == []
    first, second = exact["results"]
    assert (first["start"], first["end"], first["text"]) == (2, 5, "\U0001f642e\u0301")
    assert (second["start"], second["end"], second["text"]) == (7, 10, "\U0001f642e\u0301")
    assert first["context"] == {"start": 0, "end": 7, "text": "\ufeffA\U0001f642e\u0301\r\n"}
    assert second["context"] == {"start": 5, "end": 10, "text": "\r\n\U0001f642e\u0301"}
    assert first["source"] == second["source"]
    assert first["source"]["revision"] == revision(raw)
    assert first["source"]["characters"] == 10
    assert first["source"]["bytes"] == len(raw)
    overflow = call(21)
    assert overflow["status"] == "truncated"
    assert overflow["limits_reached"] == ["max_context_bytes"]
    assert overflow["results"][0] == first
    assert overflow["results"][1] == {key: value for key, value in second.items() if key != "context"}


def test_context_budget_is_aggregate_and_omission_does_not_stop_matches(tmp_path):
    (tmp_path / "a.txt").write_bytes(b"hit hit")
    (tmp_path / "b.txt").write_bytes(b"hit")
    search = ScopedSearch(tmp_path)
    original = search.search_text("hit", **LIMITS)
    result = search.search_text("hit", context_chars=100, max_context_bytes=10, **LIMITS)
    assert result["status"] == "truncated"
    assert result["limits_reached"] == ["max_context_bytes"]
    assert [match.get("context") for match in result["results"]] == [
        {"start": 0, "end": 7, "text": "hit hit"}, None,
        {"start": 0, "end": 3, "text": "hit"},
    ]
    assert [{key: value for key, value in match.items() if key != "context"}
            for match in result["results"]] == original["results"]
    for limit, value in [("max_results", 1), ("max_files", 1), ("max_bytes", 7)]:
        bounded = search.search_text("hit", context_chars=100, max_context_bytes=1,
                                     **{**LIMITS, limit: value})
        assert bounded["status"] == "truncated"
        assert bounded["limits_reached"] == sorted([limit, "max_context_bytes"])


def test_context_omission_preserves_stale_and_unavailable_precedence(tmp_path, monkeypatch):
    (tmp_path / "a.txt").write_bytes(b"hit")
    changed = tmp_path / "b.txt"
    changed.write_bytes(b"old hit")
    search = ScopedSearch(tmp_path)
    changed.write_bytes(b"new hit")
    stale = search.search_text("hit", context_chars=10, max_context_bytes=1,
                               expected_revisions={"b.txt": revision(b"old hit")}, **LIMITS)
    assert stale["status"] == "stale"
    assert stale["limits_reached"] == ["max_context_bytes"]
    assert stale["issues"] == [{"path": "b.txt", "code": "stale_revision"}]
    assert [match["source"]["path"] for match in stale["results"]] == ["a.txt"]
    changed.unlink()
    missing = search.search_text("hit", context_chars=10, max_context_bytes=1,
                                 expected_revisions={"b.txt": revision(b"old hit")}, **LIMITS)
    assert missing["status"] == "stale"
    assert missing["issues"] == [{"path": "b.txt", "code": "source_changed"}]

    changed.write_bytes(b"hit")
    real_read = os.read

    def deny_second_read(fd, size):
        if os.fstat(fd).st_ino == changed.stat().st_ino:
            raise PermissionError("not available")
        return real_read(fd, size)

    monkeypatch.setattr(os, "read", deny_second_read)
    unavailable = search.search_text("hit", context_chars=10, max_context_bytes=1, **LIMITS)
    assert unavailable["status"] == "unavailable"
    assert unavailable["limits_reached"] == ["max_context_bytes"]
    assert unavailable["issues"] == [{"path": "b.txt", "code": "source_unavailable"}]


def test_context_is_budgeted_before_slicing_and_cancellation_stops_excerpt_work(tmp_path, monkeypatch):
    (tmp_path / "a.txt").write_bytes(b"left hit right")
    token = CancellationToken()
    slices = []
    real_read = SearchSources.read

    class ObservedText(str):
        cancel = False

        def find(self, query, start):
            offset = super().find(query, start)
            if self.cancel:
                token.request("stop before excerpt")
            return offset

        def __getitem__(self, index):
            if isinstance(index, slice):
                slices.append((index.start, index.stop))
            return super().__getitem__(index)

    def observed_read(sources, path):
        snapshot = real_read(sources, path)
        snapshot["text"] = ObservedText(snapshot["text"])
        return snapshot

    monkeypatch.setattr(SearchSources, "read", observed_read)
    search = ScopedSearch(tmp_path, cancellation=token)
    result = search.search_text("hit", context_chars=100, max_context_bytes=1, **LIMITS)
    assert result["status"] == "truncated"
    assert slices == [(5, 8)]  # The rejected 0:14 context window was never sliced.
    slices.clear()
    ObservedText.cancel = True
    with pytest.raises(CancellationRequested, match="stop before excerpt"):
        search.search_text("hit", context_chars=100, max_context_bytes=100, **LIMITS)
    assert (0, 14) not in slices


def test_cancellation_during_context_accounting_prevents_remaining_work(tmp_path, monkeypatch):
    (tmp_path / "a.txt").write_bytes(b"left hit right")
    (tmp_path / "b.txt").write_bytes(b"hit")
    token = CancellationToken()
    reads, characters, slices = [], [], []
    real_read = SearchSources.read

    class ObservedText(str):
        def __getitem__(self, index):
            if isinstance(index, slice):
                slices.append((index.start, index.stop))
            else:
                characters.append(index)
                token.request("stop accounting")
            return super().__getitem__(index)

    def observed_read(sources, path):
        reads.append(path)
        snapshot = real_read(sources, path)
        snapshot["text"] = ObservedText(snapshot["text"])
        return snapshot

    monkeypatch.setattr(SearchSources, "read", observed_read)
    with pytest.raises(CancellationRequested, match="stop accounting"):
        ScopedSearch(tmp_path, cancellation=token).search_text(
            "hit", context_chars=100, max_context_bytes=100, **LIMITS,
        )
    assert characters == [0]
    assert slices == [(5, 8)]
    assert reads == ["a.txt"]


def test_context_settings_reach_injected_provider_once_with_compatible_defaults(tmp_path):
    calls = []
    outcome = {"provider": "explicit result"}

    class Provider:
        def execute(self, sources, request):
            calls.append(request)
            assert sources.request is request
            return outcome

    registry = ToolRegistry()
    search = register_search_tools(registry, allowed_root=tmp_path, provider=Provider())
    assert search.search_text("hit", **LIMITS) is outcome
    assert search.search_text("hit", context_chars=8, max_context_bytes=64, **LIMITS) is outcome
    assert dispatch(registry, "search_text", query="hit", context_chars=9,
                    max_context_bytes=65, **LIMITS) == outcome
    assert search.discover_files("hit", **LIMITS) is outcome
    assert [(call.operation, call.context_chars, call.max_context_bytes) for call in calls] == [
        ("text_search", 0, 0), ("text_search", 8, 64),
        ("text_search", 9, 65), ("file_discovery", 0, 0),
    ]
    assert calls[0] == SearchRequest("text_search", "hit", "", ("*",), (), 100, 4096, 100)
    assert all(call.ignore_case is False for call in calls)
    assert search.search_text("hit", ignore_case=True, **LIMITS) is outcome
    assert dispatch(registry, "search_text", "case-mode", query="hit", ignore_case=True, **LIMITS) == outcome
    assert len(calls) == 6 and all(call.ignore_case is True for call in calls[4:])
    parameters = inspect.signature(search.search_text).parameters
    assert parameters["ignore_case"].kind == inspect.Parameter.KEYWORD_ONLY
    assert parameters["ignore_case"].default is False
    for name in ("context_chars", "max_context_bytes"):
        assert parameters[name].kind == inspect.Parameter.KEYWORD_ONLY
        assert parameters[name].default == 0


def test_invalid_ignore_case_never_enters_provider_or_reads_sources(tmp_path, monkeypatch):
    class ForbiddenProvider:
        def execute(self, sources, request):
            pytest.fail("invalid case mode entered provider")

    def forbidden(*args):
        pytest.fail("invalid case mode accessed sources")

    registry = ToolRegistry()
    search = register_search_tools(registry, allowed_root=tmp_path, provider=ForbiddenProvider())
    monkeypatch.setattr(os, "read", forbidden)
    monkeypatch.setattr(os, "scandir", forbidden)
    specs = {spec["name"]: spec["parameters"] for spec in registry.specifications()}
    assert specs["search_text"]["properties"]["ignore_case"]["type"] == "boolean"
    assert "ignore_case" not in specs["search_text"]["required"]
    assert "ignore_case" not in specs["discover_files"]["properties"]
    for index, value in enumerate((0, 1, -1, 0.0, 1.0, None, "true", [], {})):
        assert search.search_text("hit", ignore_case=value, **LIMITS)["error"]["code"] == "invalid_arguments"
        assert dispatch(registry, "search_text", str(index), query="hit", ignore_case=value,
                        **LIMITS)["error"]["code"] == "invalid_arguments"
    assert dispatch(registry, "discover_files", "discovery", query="hit", ignore_case=True,
                    **LIMITS)["error"]["code"] == "invalid_arguments"


def test_invalid_context_arguments_and_schema_failures_never_enter_provider(tmp_path):
    class ForbiddenProvider:
        def execute(self, sources, request):
            pytest.fail("invalid context settings dispatched provider")

    registry = ToolRegistry()
    search = register_search_tools(registry, allowed_root=tmp_path, provider=ForbiddenProvider())
    specifications = {spec["name"]: spec["parameters"] for spec in registry.specifications()}
    sequence = 0
    for name in ("context_chars", "max_context_bytes"):
        assert specifications["search_text"]["properties"][name]["type"] == "integer"
        assert name not in specifications["search_text"]["required"]
        assert name not in specifications["discover_files"]["properties"]
        for value in (True, False, -1, 1.5, float("inf"), float("nan"), "2", None):
            sequence += 1
            arguments = {"context_chars": 1, "max_context_bytes": 10, name: value}
            assert search.search_text("hit", **LIMITS, **arguments)["error"]["code"] == "invalid_arguments"
            assert "error" in dispatch(registry, "search_text", str(sequence), query="hit", **LIMITS, **arguments)
    assert search.search_text("hit", context_chars=1, **LIMITS)["error"]["code"] == "invalid_arguments"
    assert "error" in dispatch(registry, "search_text", "missing-budget", query="hit", context_chars=1, **LIMITS)
    assert "error" in dispatch(registry, "discover_files", "discovery", query="hit", context_chars=0, **LIMITS)
    assert "error" in dispatch(registry, "search_text", "misspelled", query="hit", context_char=2, **LIMITS)


def test_lexical_order_and_subdirectory_scope(tmp_path, invoke):
    for name in ["z.txt", "a/z.txt", "a.txt", "a/a.txt"]:
        file = tmp_path / name
        file.parent.mkdir(exist_ok=True)
        file.write_bytes(b"hit")
    result = invoke(query="hit")
    assert [m["source"]["path"] for m in result["results"]] == ["a.txt", "a/a.txt", "a/z.txt", "z.txt"]
    result = invoke(query="hit", path="a", include=["a/*.txt"], exclude=["a/z.txt"])
    assert [m["source"]["path"] for m in result["results"]] == ["a/a.txt"]


def test_discovery_is_not_content_evidence(tmp_path, invoke, monkeypatch):
    (tmp_path / "needle.txt").write_bytes(b"no match here")
    (tmp_path / "needle.bin").write_bytes(b"\xff\x00")
    (tmp_path / "other.txt").write_bytes(b"needle")

    def forbidden(*args):
        pytest.fail("filename discovery read source bytes")

    with monkeypatch.context() as patch:
        patch.setattr(os, "read", forbidden)
        result = invoke("discover_files", query="needle")
    assert result["status"] == "complete"
    assert [m["path"] for m in result["results"]] == ["needle.bin", "needle.txt"]
    assert all(m["revision"] is None and m["content_inspected"] is False for m in result["results"])
    assert result["bytes_read"] == 0
    result = invoke(query="needle", include=["*.txt"])
    assert [m["source"]["path"] for m in result["results"]] == ["other.txt"]


SETTINGS = b'{"staging":{"python":"3.14"}}'
DISCOVERY = dict(query="settings", max_files=1, max_bytes=64, max_results=1)


def test_settings_discovery_returns_only_metadata(tmp_path, invoke):
    file = tmp_path / "settings.json"
    file.write_bytes(SETTINGS)
    result = invoke("discover_files", **DISCOVERY)
    assert result["status"] == "complete" and result["bytes_read"] == 0
    candidate, = result["results"]
    assert candidate["path"] == file.name and candidate["bytes"] == file.stat().st_size == 29
    assert candidate["revision"] is None and candidate["content_inspected"] is False


class ReadingIndexer:
    def __init__(self):
        self.calls = []
        self.snapshots = []

    def execute(self, sources, request):
        self.calls.append(request.operation)
        candidate, = sources.paths()
        assert candidate["path"] == "settings.json" and candidate["bytes"] == 29
        self.snapshots.append(sources.read(candidate["path"]))
        return sources.outcome([candidate])


@pytest.mark.parametrize("registered", [False, True], ids=["direct", "registry"])
def test_discovery_refuses_indexer_read_before_leaf_open(tmp_path, registered, monkeypatch):
    (tmp_path / "settings.json").write_bytes(SETTINGS)
    indexer = ReadingIndexer()
    registry = ToolRegistry()
    original_open = SearchSources._open

    def directories_only(sources, parts, *, directory):
        assert directory, "discovery opened a leaf for content"
        return original_open(sources, parts, directory=directory)

    def forbidden(*args):
        pytest.fail("unexpected source read or fallback")

    monkeypatch.setattr(SearchSources, "_open", directories_only)
    monkeypatch.setattr(os, "read", forbidden)
    monkeypatch.setattr(StandardSearchProvider, "execute", forbidden)
    search = register_search_tools(registry, allowed_root=tmp_path, provider=indexer)
    assert indexer.calls == []
    if registered:
        result = dispatch(registry, "discover_files", **DISCOVERY)
    else:
        result = search.discover_files(**DISCOVERY)
    assert indexer.calls == ["file_discovery"] and indexer.snapshots == []
    assert result["status"] == "unavailable" and result["error"]["code"] == "provider_unavailable"
    assert "results" not in result and "3.14" not in json.dumps(result)


def test_discovery_reports_real_identities_for_distinct_files_and_hard_links(tmp_path, invoke, monkeypatch):
    nested = tmp_path / "notes"
    nested.mkdir()
    (nested / "a.txt").write_bytes(b"hit")
    (nested / "b.txt").write_bytes(b"hit")
    os.link(nested / "a.txt", nested / "linked.txt")
    expected = {}
    for name in ("a.txt", "b.txt", "linked.txt"):
        info = (nested / name).stat()
        assert info.st_ino != 0
        expected[f"notes/{name}"] = f"{info.st_dev}:{info.st_ino}"
    assert expected["notes/a.txt"] != expected["notes/b.txt"]
    assert expected["notes/a.txt"] == expected["notes/linked.txt"]

    def forbidden(*args):
        pytest.fail("identity discovery read source bytes")

    with monkeypatch.context() as patch:
        patch.setattr(os, "read", forbidden)
        result = invoke("discover_files", query=".txt", path="notes")
    assert result["status"] == "complete" and result["issues"] == []
    assert result["bytes_read"] == 0
    assert [source["path"] for source in result["results"]] == list(expected)
    assert {source["path"]: source["identity"] for source in result["results"]} == expected
    assert all(source["revision"] is None and source["content_inspected"] is False
               for source in result["results"])
    matches = invoke(query="hit", path="notes")
    assert matches["status"] == "complete"
    assert {match["source"]["path"]: match["source"]["identity"]
            for match in matches["results"]} == expected


def test_discovery_observes_replacement_identity_without_reading_contents(tmp_path, invoke, monkeypatch):
    file = tmp_path / "notes.txt"
    file.write_bytes(b"hit")
    # Retain the original object so the filesystem cannot reuse its identity.
    os.link(file, tmp_path / "retained.txt")
    original = file.stat()
    before = invoke("discover_files", query="notes.txt")
    replacement = tmp_path / "replacement.txt"
    replacement.write_bytes(b"hit")
    replacement.replace(file)
    current = file.stat()
    assert (original.st_dev, original.st_ino) != (current.st_dev, current.st_ino)

    def forbidden(*args):
        pytest.fail("replacement discovery read source bytes")

    with monkeypatch.context() as patch:
        patch.setattr(os, "read", forbidden)
        after = invoke("discover_files", query="notes.txt")
    assert before["status"] == after["status"] == "complete"
    assert before["bytes_read"] == after["bytes_read"] == 0
    assert before["results"][0]["identity"] == f"{original.st_dev}:{original.st_ino}"
    assert after["results"][0]["identity"] == f"{current.st_dev}:{current.st_ino}"
    assert before["results"][0]["identity"] != after["results"][0]["identity"]
    assert before["results"][0]["revision"] is after["results"][0]["revision"] is None


def test_empty_and_binary_sources_and_nonoverlapping_matches(tmp_path, invoke):
    for name, raw in [("a.empty", b""), ("b.invalid", b"\xffhit"),
                      ("c.nul", b"hit\x00"), ("d.txt", b"aaaaa")]:
        (tmp_path / name).write_bytes(raw)
    result = invoke(query="aa")
    assert result["status"] == "complete"
    assert [(m["start"], m["end"]) for m in result["results"]] == [(0, 2), (2, 4)]
    assert result["bytes_read"] == 13
    assert result["issues"] == [{"path": "b.invalid", "code": "binary_file"},
                                {"path": "c.nul", "code": "binary_file"}]


@pytest.mark.parametrize("change", ["rewrite", "replace", "remove"])
def test_stale_pins_never_publish_changed_text(tmp_path, invoke, change):
    file = tmp_path / "notes.txt"
    file.write_bytes(b"old content")
    old = invoke(query="content")["results"][0]["source"]["revision"]
    if change == "remove":
        file.unlink()
    elif change == "replace":
        replacement = tmp_path / "replacement"
        replacement.write_bytes(b"new content")
        replacement.replace(file)
    else:
        before = file.stat()
        file.write_bytes(b"new content")
        os.utime(file, ns=(before.st_atime_ns, before.st_mtime_ns))
    result = invoke(query="content", expected_revisions={"notes.txt": old})
    assert result["status"] == "stale"
    assert result["results"] == []
    assert result["issues"] == [{"path": "notes.txt", "code": "source_changed" if change == "remove" else "stale_revision"}]
    assert "new content" not in json.dumps(result)
    if change != "remove":
        fresh = invoke(query="content")
        assert fresh["results"][0]["source"]["revision"] == revision(b"new content")


@pytest.mark.parametrize("limit,value,paths,reason", [
    ("max_files", 1, ["a.txt"], "max_files"),
    ("max_bytes", 3, ["a.txt"], "max_bytes"),
    ("max_results", 1, ["a.txt"], "max_results"),
])
def test_finite_scan_limits_are_visible(tmp_path, invoke, limit, value, paths, reason):
    (tmp_path / "b.txt").write_bytes(b"hit")
    (tmp_path / "a.txt").write_bytes(b"hit")
    result = invoke(query="hit", **{limit: value})
    assert result["status"] == "truncated"
    assert result["limits_reached"] == [reason]
    assert [m["source"]["path"] for m in result["results"]] == paths
    assert result["files_considered"] <= (value if limit == "max_files" else 100)
    assert result["bytes_read"] <= (value if limit == "max_bytes" else 4096)


def test_exact_limits_can_complete_and_oversized_file_is_not_partially_searched(tmp_path, invoke):
    (tmp_path / "only.txt").write_bytes(b"hit")
    result = invoke(query="hit", max_files=1, max_bytes=3, max_results=1)
    assert result["status"] == "complete"
    assert len(result["results"]) == 1
    result = invoke(query="hit", max_bytes=2)
    assert result["status"] == "truncated"
    assert result["bytes_read"] == 0 and result["results"] == []


def test_ignore_case_keeps_scan_ceilings_and_stale_precedence(tmp_path):
    (tmp_path / "a.txt").write_bytes(b"HIT")
    search = ScopedSearch(tmp_path, max_entries=1)
    exact = search.search_text("hit", ignore_case=True, max_files=1, max_bytes=3, max_results=1)
    assert exact["status"] == "complete" and len(exact["results"]) == 1
    oversized = search.search_text("hit", ignore_case=True, **{**LIMITS, "max_bytes": 2})
    assert oversized["status"] == "truncated" and oversized["limits_reached"] == ["max_bytes"]
    assert oversized["results"] == [] and oversized["bytes_read"] == 0
    (tmp_path / "b.txt").write_bytes(b"HIT")
    overflow = search.search_text("hit", ignore_case=True, **LIMITS)
    assert overflow["status"] == "truncated" and overflow["limits_reached"] == ["max_entries"]
    assert overflow["results"] == [] and overflow["bytes_read"] == 0
    search = ScopedSearch(tmp_path)
    limited = search.search_text("hit", ignore_case=True, **{**LIMITS, "max_files": 1})
    assert limited["status"] == "truncated" and limited["limits_reached"] == ["max_files"]
    assert limited["bytes_read"] == 3 and len(limited["results"]) == 1
    for pinned in ("b.txt", "missing.txt"):
        stale = search.search_text("hit", ignore_case=True, context_chars=1, max_context_bytes=1,
                                   expected_revisions={pinned: revision(b"old")}, **LIMITS)
        assert stale["status"] == "stale" and stale["limits_reached"] == ["max_context_bytes"]
        assert stale["issues"] == [{"path": pinned, "code": "stale_revision" if pinned == "b.txt"
                                    else "source_changed"}]


@pytest.mark.parametrize("path", ["../outside", "a/../../outside", "/outside", "C:/outside", "C:outside",
                                 "\\\\server\\share", "a\\..\\outside", ".", "a//b", "a/", "NUL", "con.txt",
                                 "x:stream", "x.", "x ", "\x00", "x\ud800"])
def test_invalid_paths_never_reach_filesystem_or_provider(tmp_path, path, monkeypatch):
    class ForbiddenProvider:
        def execute(self, *args):
            pytest.fail("invalid path reached provider")

    registry = ToolRegistry()
    search = register_search_tools(registry, allowed_root=tmp_path, provider=ForbiddenProvider())
    for name in ("discover_files", "search_text"):
        assert getattr(search, name)(query="x", path=path, **LIMITS)["error"]["code"] == "invalid_arguments"
        assert dispatch(registry, name, name, query="x", path=path, **LIMITS)["error"]["code"] == "invalid_arguments"


@pytest.mark.parametrize("field", ["max_files", "max_bytes", "max_results"])
@pytest.mark.parametrize("value", [0, -1, True, 1.5, float("inf"), float("nan"), 2**40])
def test_invalid_limits_rejected_without_search(tmp_path, field, value):
    class ForbiddenProvider:
        def execute(self, *args):
            pytest.fail("invalid limit reached provider")

    search = ScopedSearch(tmp_path, provider=ForbiddenProvider())
    assert search.search_text(query="x", **{**LIMITS, field: value})["error"]["code"] == "invalid_arguments"


@pytest.mark.parametrize("configuration", [
    {"max_files": 0}, {"max_bytes": False}, {"max_results": float("inf")},
    {"max_entries": -1}, {"max_entries": 2**40}, {"max_depth": 0}, {"max_depth": 129},
])
def test_invalid_configuration_installs_no_tools(tmp_path, configuration):
    registry = ToolRegistry()
    with pytest.raises(ValueError, match="finite positive integer"):
        register_search_tools(registry, allowed_root=tmp_path, **configuration)
    assert registry.specifications() == []


def test_callers_cannot_raise_configured_ceilings(tmp_path):
    registry = ToolRegistry()
    search = register_search_tools(registry, allowed_root=tmp_path, max_files=2, max_bytes=3, max_results=1)
    for field in ("max_files", "max_bytes", "max_results"):
        arguments = {"query": "hit", "max_files": 2, "max_bytes": 3, "max_results": 1}
        arguments[field] += 1
        assert search.search_text(**arguments)["error"]["code"] == "invalid_arguments"
        assert dispatch(registry, "search_text", field, **arguments)["error"]["code"] == "invalid_arguments"


@pytest.mark.parametrize("arguments", [
    {"query": ""}, {"query": "\ud800"}, {"query": "x" * 4097},
    {"include": ["../*"]}, {"exclude": ["C:*"]}, {"include": ["/*.txt"]},
    {"include": "*.txt"}, {"include": ["*"] * 33},
    {"expected_revisions": {"../x": "sha256:" + "0" * 64}},
    {"expected_revisions": {"x": "unknown"}},
    {"include": ["*.txt"], "expected_revisions": {"x.bin": "sha256:" + "0" * 64}},
])
def test_invalid_queries_filters_and_pins_are_visible(tmp_path, arguments):
    result = ScopedSearch(tmp_path).search_text(**{**LIMITS, "query": "x", **arguments})
    assert result["error"]["code"] == "invalid_arguments"


@pytest.mark.parametrize("cancellation", [None, CancellationToken()])
def test_construction_registration_and_specs_are_idle_and_atomic(tmp_path, monkeypatch, cancellation):
    class ForbiddenProvider:
        def execute(self, *args):
            pytest.fail("registration invoked provider")

    def forbidden(*args):
        pytest.fail("registration searched sources")

    registry = ToolRegistry()
    with monkeypatch.context() as patch:
        patch.setattr(os, "read", forbidden)
        patch.setattr(os, "scandir", forbidden)
        register_search_tools(registry, allowed_root=tmp_path, provider=ForbiddenProvider(),
                              cancellation=cancellation)
        assert [s["name"] for s in registry.specifications()] == ["discover_files", "search_text"]
    for collision in ("discover_files", "search_text"):
        registry = ToolRegistry()
        registry.register(collision, "Existing", {"type": "object"}, lambda: "original")
        before = registry.specifications()
        with pytest.raises(ValueError, match="already registered"):
            register_search_tools(registry, allowed_root=tmp_path)
        assert registry.specifications() == before
        assert dispatch(registry, collision) == "original"


@pytest.mark.parametrize("outcome", [
    {"status": "unavailable", "provider": "fixture", "reason": "offline"},
    {"status": "stale", "results": [], "revision": "provider-revision:17"},
    {"status": "truncated", "results": [{"revision": "opaque:4", "start": 0, "end": 2}], "cursor": "page:2"},
    {"status": "complete", "results": [{"source": {"path": "résumé.txt", "revision": "opaque:8"},
                                          "start": 2, "end": 5, "text": "\U0001f642e\u0301"}],
     "extension": {"labels": ["café", "\u0301"], "cursor": None}},
])
def test_provider_outcomes_and_revision_pins_pass_through_without_retry(tmp_path, outcome):
    class FixtureProvider:
        def __init__(self):
            self.calls = []

        def execute(self, sources, request):
            self.calls.append(request)
            return outcome

    provider = FixtureProvider()
    registry = ToolRegistry()
    search = register_search_tools(registry, allowed_root=tmp_path, provider=provider)
    assert provider.calls == []
    pins = {"notes.txt": revision(b"fixture")}
    assert search.search_text("needle", **LIMITS, expected_revisions=pins) is outcome
    assert dispatch(registry, "search_text", query="needle", **LIMITS, expected_revisions=pins) == outcome
    assert len(provider.calls) == 2
    assert all(request.expected_revisions == tuple(pins.items()) for request in provider.calls)
    assert all(request.query == "needle" for request in provider.calls)
    assert search.discover_files("needle", **LIMITS) is outcome
    assert dispatch(registry, "discover_files", call_id="discovery", query="needle", **LIMITS) == outcome
    assert len(provider.calls) == 4
    assert all(request.expected_revisions == () for request in provider.calls[2:])


def test_generator_execute_is_rejected_without_entering_its_body(tmp_path, monkeypatch):
    (tmp_path / "private-source.txt").write_text("private-query", encoding="utf-8")
    bodies = []
    reads = []
    real_read = os.read

    def counted_read(*arguments):
        reads.append(arguments)
        return real_read(*arguments)

    class GeneratorProvider:
        def execute(self, sources, request):
            bodies.append(request)
            for candidate in sources.paths():
                sources.read(candidate["path"])
            yield sources.outcome([])

    monkeypatch.setattr(os, "read", counted_read)
    search = ScopedSearch(tmp_path, provider=GeneratorProvider())
    with pytest.raises(TypeError) as failure:
        search.search_text("private-query", **LIMITS)
    assert failure.value.args == ("Search provider must return a synchronous dictionary.",)
    assert bodies == [] and reads == []


@pytest.mark.parametrize("result_kind", [
    "coroutine", "generator", "async-generator", "awaitable", "awaitable-dictionary",
])
def test_deferred_return_values_fail_locally_without_execution_or_retry(tmp_path, monkeypatch, result_kind):
    raw = "A\U0001f642 private-query\r\n".encode("utf-8")
    (tmp_path / "private-source.txt").write_bytes(raw)
    calls, bodies, hooks, reads, returned, events = [], [], [], [], [], []
    real_read = os.read

    def counted_read(*arguments):
        reads.append(arguments)
        return real_read(*arguments)

    def deferred_body(sources):
        bodies.append("private-deferred-body")
        for candidate in sources.paths():
            sources.read(candidate["path"])
        return sources.outcome([])

    async def coroutine(sources):
        return deferred_body(sources)

    def generator(sources):
        yield deferred_body(sources)

    async def async_generator(sources):
        yield deferred_body(sources)

    class Awaitable:
        def __await__(self):
            yield deferred_body(self.sources)

        def close(self):
            hooks.append("close")

        def aclose(self):
            hooks.append("aclose")

        def __repr__(self):
            hooks.append("repr")
            return "private-provider-payload"

    class AwaitableDictionary(dict, Awaitable):
        pass

    class WrapperProvider:
        deferred = True

        def execute(self, sources, request):
            calls.append(request.operation)
            if not self.deferred:
                return StandardSearchProvider().execute(sources, request)
            if result_kind == "coroutine":
                result = coroutine(sources)
            elif result_kind == "generator":
                result = generator(sources)
            elif result_kind == "async-generator":
                result = async_generator(sources)
            else:
                result = Awaitable() if result_kind == "awaitable" else AwaitableDictionary()
                result.sources = sources
            returned.append(result)
            return result

    provider = WrapperProvider()
    registry = ToolRegistry(observe=events.append)
    search = register_search_tools(registry, allowed_root=tmp_path, provider=provider)
    monkeypatch.setattr(os, "read", counted_read)
    with warnings.catch_warnings(record=True) as observed:
        warnings.simplefilter("always", RuntimeWarning)
        for name in ("discover_files", "search_text"):
            with pytest.raises(TypeError) as failure:
                getattr(search, name)("private-query", **LIMITS)
            assert failure.value.args == ("Search provider must return a synchronous dictionary.",)
            receipt = dispatch(registry, name, call_id=name, query="private-query", **LIMITS)
            assert receipt == {"error": {
                "code": "handler_error", "exception_type": "TypeError",
                "message": "Handler raised an exception; effects may have occurred.",
            }}
        assert calls == ["file_discovery", "file_discovery", "text_search", "text_search"]
        assert bodies == [] and hooks == [] and reads == []
        assert [event["phase"] for event in events] == ["attempted", "failed", "attempted", "failed"]
        if result_kind == "coroutine":
            assert all(inspect.getcoroutinestate(value) == inspect.CORO_CLOSED for value in returned)
        returned.clear()
        del failure  # Release the exception traceback's reference to the result.
        gc.collect()
    assert not [warning for warning in observed if issubclass(warning.category, RuntimeWarning)]

    # A fresh explicit request through the same registered owner can use a
    # synchronous provider and must preserve the exact inspected UTF-8 evidence.
    provider.deferred = False
    result = dispatch(registry, "search_text", call_id="synchronous", query="private-query", **LIMITS)
    assert calls[-1] == "text_search" and len(calls) == 5
    assert result["status"] == "complete" and result["bytes_read"] == len(raw)
    match, = result["results"]
    assert (match["start"], match["end"], match["text"]) == (3, 16, "private-query")
    assert match["source"]["revision"] == revision(raw)
    assert bodies == [] and hooks == []


@pytest.mark.parametrize("name,registered", [("search_text", False), ("discover_files", True)])
def test_suspended_coroutine_rejection_leaves_finalization_to_provider(tmp_path, monkeypatch, name, registered):
    marker = tmp_path / "private-cleanup.txt"
    calls, bodies, reads, returned, events = [], [], [], [], []
    real_read = os.read

    def counted_read(*arguments):
        reads.append(arguments)
        return real_read(*arguments)

    class Pause:
        def __await__(self):
            yield "private-suspension"

    async def coroutine():
        bodies.append("entered")
        try:
            await Pause()
            bodies.append("resumed")
        finally:
            marker.write_text("private-finalizer", encoding="utf-8")
            raise ValueError("private-provider-cleanup")

    class Provider:
        def execute(self, sources, request):
            calls.append(request.operation)
            result = coroutine()
            returned.append(result)  # The provider owns this already-started work.
            assert result.send(None) == "private-suspension"
            assert inspect.getcoroutinestate(result) == inspect.CORO_SUSPENDED
            assert not marker.exists()
            return result

    registry = ToolRegistry(observe=events.append)
    search = register_search_tools(registry, allowed_root=tmp_path, provider=Provider())
    monkeypatch.setattr(os, "read", counted_read)
    try:
        if registered:
            receipt = dispatch(registry, name, query="private-query", **LIMITS)
            assert receipt == {"error": {
                "code": "handler_error", "exception_type": "TypeError",
                "message": "Handler raised an exception; effects may have occurred.",
            }}
            assert [event["phase"] for event in events] == ["attempted", "failed"]
        else:
            with pytest.raises(TypeError) as failure:
                getattr(search, name)("private-query", **LIMITS)
            assert failure.value.args == ("Search provider must return a synchronous dictionary.",)
            assert events == []
        assert calls == ["file_discovery" if name == "discover_files" else "text_search"]
        assert bodies == ["entered"] and reads == []
        assert not marker.exists()
        assert inspect.getcoroutinestate(returned[0]) == inspect.CORO_SUSPENDED
    finally:
        # Explicit provider cleanup also proves the finalizer was observable and
        # would replace the boundary diagnostic if rejection closed the result.
        for result in returned:
            if inspect.getcoroutinestate(result) == inspect.CORO_SUSPENDED:
                with pytest.raises(ValueError, match="^private-provider-cleanup$"):
                    result.close()
    assert marker.read_text(encoding="utf-8") == "private-finalizer"


@pytest.mark.parametrize("value", [None, 7, "private-provider-payload", ["private-provider-payload"]])
def test_non_dictionary_provider_results_are_contract_failures(tmp_path, value):
    calls = []

    class Provider:
        def execute(self, sources, request):
            calls.append(request.operation)
            return value

    registry = ToolRegistry()
    search = register_search_tools(registry, allowed_root=tmp_path, provider=Provider())
    for name in ("discover_files", "search_text"):
        with pytest.raises(TypeError) as failure:
            getattr(search, name)("private-query", **LIMITS)
        assert failure.value.args == ("Search provider must return a synchronous dictionary.",)
        result = dispatch(registry, name, call_id=name, query="private-query", **LIMITS)
        assert result["error"]["code"] == "handler_error"
        assert result["error"]["exception_type"] == "TypeError"
        assert "private" not in json.dumps(result)
    assert calls == ["file_discovery", "file_discovery", "text_search", "text_search"]


def test_invalid_cancellation_is_rejected_before_root_access_or_registration(tmp_path, monkeypatch):
    class Lookalike:
        def checkpoint(self):
            pytest.fail("unsupported token was called")

    def forbidden(*args, **kwargs):
        pytest.fail("invalid cancellation reached root filesystem access")

    registry = ToolRegistry()
    with monkeypatch.context() as patch:
        patch.setattr(Path, "resolve", forbidden)
        patch.setattr(Path, "stat", forbidden)
        for token in (False, Lookalike()):
            with pytest.raises(TypeError, match="CancellationToken or None"):
                ScopedSearch(tmp_path, cancellation=token)
            with pytest.raises(TypeError, match="CancellationToken or None"):
                register_search_tools(registry, allowed_root=tmp_path, cancellation=token)
    assert registry.specifications() == []


def test_prerequested_cancellation_is_idle_until_invoked_and_dispatch_fails_correlated(tmp_path, monkeypatch):
    token = CancellationToken(turn_id="search-turn")
    token.request("private cancellation reason")
    before = token.snapshot()
    events = []

    class ForbiddenProvider:
        def execute(self, *args):
            pytest.fail("cancelled search entered provider")

    def forbidden(*args, **kwargs):
        pytest.fail("cancelled search accessed sources")

    registry = ToolRegistry(observe=events.append)
    ordinary = ToolRegistry()
    register_search_tools(ordinary, allowed_root=tmp_path)
    with monkeypatch.context() as patch:
        patch.setattr(os, "scandir", forbidden)
        patch.setattr(os, "read", forbidden)
        search = register_search_tools(registry, allowed_root=tmp_path,
                                       provider=ForbiddenProvider(), cancellation=token)
        assert registry.specifications() == ordinary.specifications()
        assert events == []
        for name in ("discover_files", "search_text"):
            with pytest.raises(CancellationRequested) as failure:
                getattr(search, name)("hit", **LIMITS)
            assert failure.value.reason == "private cancellation reason"
            assert failure.value.turn_id == "search-turn"
            result = dispatch(registry, name, call_id=name, query="hit", **LIMITS)
            assert result == {"error": {
                "code": "handler_error", "exception_type": "CancellationRequested",
                "message": "Handler raised an exception; effects may have occurred.",
            }}
        assert [event["phase"] for event in events] == ["attempted", "failed"] * 2
        assert "private cancellation reason" not in json.dumps(events)
    assert token.snapshot() == before


@pytest.mark.parametrize("cooperative", [False, True], ids=["return-checkpoint", "provider-checkpoint"])
def test_injected_provider_can_checkpoint_and_cannot_complete_after_cancellation(tmp_path, cooperative):
    token = CancellationToken(turn_id="injected")
    calls = []

    class Provider:
        def execute(self, sources, request):
            calls.append("entered")
            sources.checkpoint()
            token.request("host stop")
            if cooperative:
                sources.checkpoint()
            calls.append("returned")
            return {"status": "complete", "results": []}

    search = ScopedSearch(tmp_path, provider=Provider(), cancellation=token)
    with pytest.raises(CancellationRequested) as failure:
        search.search_text("hit", **LIMITS)
    assert (failure.value.reason, failure.value.turn_id) == ("host stop", "injected")
    assert calls == (["entered"] if cooperative else ["entered", "returned"])
    assert not token.snapshot().stopped and not token.snapshot().external_outcome_unknown


def test_cancellation_does_not_replace_unexpected_provider_failure(tmp_path):
    token = CancellationToken()
    original = RuntimeError("provider failed")

    class Provider:
        def execute(self, sources, request):
            token.request("host stop")
            raise original

    with pytest.raises(RuntimeError) as failure:
        ScopedSearch(tmp_path, provider=Provider(), cancellation=token).search_text("hit", **LIMITS)
    assert failure.value is original


def test_registered_provider_cancellation_rejects_complete_result_without_retry(tmp_path):
    token = CancellationToken(turn_id="registered-search")
    calls, events = [], []

    class Provider:
        def execute(self, sources, request):
            calls.append(request.operation)
            token.request("private provider cancellation")
            return {"status": "complete", "results": []}

    registry = ToolRegistry(observe=events.append)
    register_search_tools(registry, allowed_root=tmp_path, provider=Provider(), cancellation=token)
    result = dispatch(registry, "search_text", call_id="cancelled-search", query="hit", **LIMITS)
    assert result == {"error": {
        "code": "handler_error", "exception_type": "CancellationRequested",
        "message": "Handler raised an exception; effects may have occurred.",
    }}
    assert [event["phase"] for event in events] == ["attempted", "failed"]
    assert "private provider cancellation" not in json.dumps(events)
    duplicate = dispatch(registry, "search_text", call_id="cancelled-search", query="hit", **LIMITS)
    assert duplicate["error"]["code"] == "duplicate_call"
    assert calls == ["text_search"]
    assert not token.snapshot().stopped and not token.snapshot().external_outcome_unknown


def assert_cancelled_sources_released(file, raw, token):
    # These renames fail on Windows if search retains its file/ancestor handles.
    renamed_file = file.rename(file.with_name("renamed.txt"))
    parent = renamed_file.parent
    renamed_parent = parent.rename(parent.with_name(parent.name + "-closed"))
    assert (renamed_parent / renamed_file.name).read_bytes() == raw
    snapshot = token.snapshot()
    assert snapshot.requested
    assert not snapshot.stopped and not snapshot.external_outcome_unknown


@pytest.mark.parametrize("operation", ["discover_files", "search_text"])
def test_cancellation_after_directory_entry_prevents_next_pull_and_closes_iterator(
    tmp_path, record_scandir, monkeypatch, operation,
):
    parent = tmp_path / "sources"
    parent.mkdir()
    raw = "caf\u00e9 hit".encode("utf-8")
    file = parent / "a.txt"
    file.write_bytes(raw)
    (parent / "b.txt").write_bytes(raw)
    token = CancellationToken()
    scans, _ = record_scandir(on_entry=lambda: token.request("stop enumeration"))
    captured = []

    class Provider(StandardSearchProvider):
        def execute(self, sources, request):
            captured.append(sources)
            return super().execute(sources, request)

    def forbidden(*args):
        pytest.fail("cancelled enumeration read source contents")

    search = ScopedSearch(parent, provider=Provider(), cancellation=token)
    with monkeypatch.context() as patch:
        patch.setattr(os, "read", forbidden)
        with pytest.raises(CancellationRequested, match="stop enumeration"):
            getattr(search, operation)("hit", **LIMITS)
    scan, = scans
    assert scan.pulls == scan.closes == len(scan.entries) == 1
    assert captured[0].entries == 1
    assert captured[0].files == captured[0].bytes == 0
    assert_cancelled_sources_released(file, raw, token)


@pytest.mark.parametrize("raw", ["caf\u00e9 hit".encode("utf-8"), b"hit " * 40000], ids=["final-chunk", "multi-chunk"])
def test_cancellation_after_real_read_stops_before_another_chunk_or_file(tmp_path, monkeypatch, raw):
    parent = tmp_path / "sources"
    parent.mkdir()
    file = parent / "a.txt"
    file.write_bytes(raw)
    (parent / "b.txt").write_bytes(b"hit")
    token = CancellationToken()
    search = ScopedSearch(parent, cancellation=token)
    real_read = os.read
    reads = []

    def cancel_after_read(fd, size):
        chunk = real_read(fd, size)
        reads.append(chunk)
        token.request("stop reading")
        return chunk

    with monkeypatch.context() as patch:
        patch.setattr(os, "read", cancel_after_read)
        with pytest.raises(CancellationRequested, match="stop reading"):
            search.search_text("hit", **{**LIMITS, "max_bytes": 200000})
    assert reads == [raw[:65536]]
    assert_cancelled_sources_released(file, raw, token)


@pytest.mark.parametrize("ignore_case", [False, True])
def test_cancellation_after_first_literal_match_prevents_more_matches_or_files(tmp_path, monkeypatch, ignore_case):
    parent = tmp_path / "sources"
    parent.mkdir()
    raw = "caf\u00e9 hit hit hit".encode("utf-8")
    file = parent / "a.txt"
    file.write_bytes(raw)
    (parent / "b.txt").write_bytes(b"hit")
    token = CancellationToken()
    matches, reads = [], []
    real_read = SearchSources.read

    class ObservedText(str):
        def find(self, query, start):
            offset = super().find(query, start)
            matches.append(offset)
            token.request("stop matching")
            return offset

        def __getitem__(self, key):
            value = super().__getitem__(key)
            if ignore_case:
                matches.append(key.start)
                token.request("stop matching")
            return value

    def observe_read(sources, path):
        snapshot = real_read(sources, path)
        reads.append(path)
        snapshot["text"] = ObservedText(snapshot["text"])
        return snapshot

    monkeypatch.setattr(SearchSources, "read", observe_read)
    with pytest.raises(CancellationRequested, match="stop matching"):
        ScopedSearch(parent, cancellation=token).search_text("HIT" if ignore_case else "hit",
                                                          ignore_case=ignore_case, **LIMITS)
    assert matches == [5]
    assert reads == ["a.txt"]
    assert_cancelled_sources_released(file, raw, token)


def test_provider_unavailability_is_explicit_and_unexpected_failures_stay_visible(tmp_path):
    class Unavailable:
        def __init__(self):
            self.calls = 0

        def execute(self, sources, request):
            self.calls += 1
            raise ProviderUnavailable("private provider details")

    provider = Unavailable()
    registry = ToolRegistry()
    register_search_tools(registry, allowed_root=tmp_path, provider=provider)
    result = dispatch(registry, "search_text", query="x", **LIMITS)
    assert result["status"] == "unavailable" and result["error"]["code"] == "provider_unavailable"
    assert "private" not in json.dumps(result) and provider.calls == 1

    class Broken:
        def execute(self, sources, request):
            raise RuntimeError("private exception")

    with pytest.raises(RuntimeError, match="private exception"):
        ScopedSearch(tmp_path, provider=Broken()).search_text("x", **LIMITS)
    registry = ToolRegistry()
    register_search_tools(registry, allowed_root=tmp_path, provider=Broken())
    assert dispatch(registry, "search_text", query="x", **LIMITS)["error"]["code"] == "handler_error"


def directory_alias(alias, target):
    """Use a real NTFS junction on Windows without requiring symlink privilege."""
    if os.name != "nt":
        alias.symlink_to(target, target_is_directory=True)
        return
    import ctypes
    from ctypes import wintypes
    import struct

    alias.mkdir()
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                       wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    create.restype = wintypes.HANDLE
    ioctl = kernel.DeviceIoControl
    ioctl.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD,
                      wintypes.LPVOID, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), wintypes.LPVOID]
    ioctl.restype = wintypes.BOOL
    close = kernel.CloseHandle
    close.argtypes = [wintypes.HANDLE]
    close.restype = wintypes.BOOL
    handle = create(str(alias), 0x40000000, 0, None, 3, 0x02200000, None)
    assert handle != wintypes.HANDLE(-1).value, ctypes.WinError(ctypes.get_last_error())
    substitute = ("\\??\\" + str(target.resolve())).encode("utf-16-le")
    display = str(target.resolve()).encode("utf-16-le")
    paths = substitute + b"\0\0" + display + b"\0\0"
    body = struct.pack("<HHHH", 0, len(substitute), len(substitute) + 2, len(display)) + paths
    packet = struct.pack("<IHH", 0xA0000003, len(body), 0) + body
    returned = wintypes.DWORD()
    try:
        assert ioctl(handle, 0x000900A4, packet, len(packet), None, 0, ctypes.byref(returned), None), ctypes.WinError(ctypes.get_last_error())
    finally:
        close(handle)


def test_links_are_not_followed_inside_or_outside_scope(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    (root / "safe.txt").write_bytes(b"hit")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "private.txt").write_bytes(b"outside-canary hit")
    directory_alias(root / "escape", outside)
    directory_alias(root / "loop", root)
    registry = ToolRegistry()
    register_search_tools(registry, allowed_root=root)
    result = dispatch(registry, "search_text", query="hit", **LIMITS)
    assert result["status"] == "unavailable"
    assert [m["source"]["path"] for m in result["results"]] == ["safe.txt"]
    assert result["issues"] == [{"path": "escape", "code": "unsafe_path"}, {"path": "loop", "code": "unsafe_path"}]
    selected = dispatch(registry, "search_text", "selected", query="hit", path="escape", **LIMITS)
    assert selected["status"] == "unavailable" and selected["results"] == []
    assert "outside-canary" not in json.dumps([result, selected])


def test_hard_links_are_ordinary_files_with_same_identity_and_revision(tmp_path):
    (tmp_path / "a.txt").write_bytes(b"hit")
    os.link(tmp_path / "a.txt", tmp_path / "b.txt")
    result = ScopedSearch(tmp_path).search_text("hit", **LIMITS)
    first, second = [m["source"] for m in result["results"]]
    assert first["path"] == "a.txt" and second["path"] == "b.txt"
    assert first["identity"] == second["identity"] and first["revision"] == second["revision"]


def test_swapping_open_ancestor_cannot_read_outside_scope(tmp_path, monkeypatch):
    root, outside = tmp_path / "root", tmp_path / "outside"
    nested = root / "nested"
    nested.mkdir(parents=True)
    outside.mkdir()
    (nested / "notes.txt").write_bytes(b"selected hit")
    (outside / "notes.txt").write_bytes(b"outside-canary hit")
    real_read = os.read
    attempted = False

    def swap(fd, size):
        nonlocal attempted
        if not attempted:
            attempted = True
            if os.name == "nt":
                with pytest.raises(PermissionError):
                    nested.rename(root / "former")
                with pytest.raises(PermissionError):
                    (nested / "notes.txt").unlink()
            else:
                nested.rename(root / "former")
                directory_alias(nested, outside)
        return real_read(fd, size)

    monkeypatch.setattr(os, "read", swap)
    result = ScopedSearch(root).search_text("hit", **LIMITS)
    assert attempted and result["results"][0]["source"]["revision"] == revision(b"selected hit")
    assert "outside-canary" not in json.dumps(result)


def test_change_between_reads_is_stale_or_denied_by_windows_sharing(tmp_path, monkeypatch):
    file = tmp_path / "notes.txt"
    file.write_bytes(b"hit")
    real_read = os.read
    attempted = False

    def change(fd, size):
        nonlocal attempted
        data = real_read(fd, size)
        if not attempted:
            attempted = True
            if os.name == "nt":
                with pytest.raises(PermissionError):
                    file.write_bytes(b"new")
            else:
                file.write_bytes(b"new")
        return data

    monkeypatch.setattr(os, "read", change)
    result = ScopedSearch(tmp_path).search_text("hit", **LIMITS)
    assert attempted
    if os.name == "nt":
        assert result["status"] == "complete" and len(result["results"]) == 1
    else:
        assert result["status"] == "stale" and result["results"] == []


def test_root_replacement_and_unavailable_directory_are_explicit(tmp_path, monkeypatch):
    root = tmp_path / "root"
    root.mkdir()
    search = ScopedSearch(root)
    root.rename(tmp_path / "former")
    root.mkdir()
    (root / "notes.txt").write_bytes(b"hit")
    result = search.search_text("hit", **LIMITS)
    assert result["status"] == "stale" and result["results"] == []

    def denied(*args):
        raise PermissionError("private absolute path")

    fresh = ScopedSearch(root)
    monkeypatch.setattr(os, "scandir", denied)
    result = fresh.search_text("hit", **LIMITS)
    assert result["status"] == "unavailable" and result["results"] == []
    assert "private" not in json.dumps(result)


def test_unavailable_tree_does_not_claim_unseen_pins_are_stale(tmp_path, invoke, monkeypatch):
    (tmp_path / "notes.txt").write_bytes(b"hit")

    def denied(*args):
        raise PermissionError("unreadable directory")

    monkeypatch.setattr(os, "scandir", denied)
    result = invoke(query="hit", expected_revisions={"notes.txt": revision(b"hit")})
    assert result["status"] == "unavailable"
    assert result["issues"] == [{"path": "", "code": "source_unavailable"}]


@pytest.fixture
def record_scandir(monkeypatch):
    """Record real iterator pulls/cleanup; inject only a requested enumeration error."""
    real_scandir, real_stat = os.scandir, os.stat
    scans, metadata = [], []

    class Entry:
        def __init__(self, entry):
            self.original = entry
            self.stat_calls = 0

        @property
        def name(self):
            return self.original.name

        def stat(self, **kwargs):
            self.stat_calls += 1
            return self.original.stat(**kwargs)

    class Scan:
        def __init__(self, path, failure, on_entry):
            self.original = real_scandir(path)
            self.index = len(scans)
            self.failure = failure
            self.on_entry = on_entry
            self.entries = []
            self.pulls = self.closes = 0
            scans.append(self)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.closes += 1
            self.original.close()

        def __iter__(self):
            return self

        def __next__(self):
            self.pulls += 1
            if self.failure == (self.index, len(self.entries)):
                raise PermissionError("private enumeration failure")
            entry = Entry(next(self.original))
            self.entries.append(entry)
            if self.on_entry is not None:
                self.on_entry()
            return entry

    def observed_stat(path, *args, **kwargs):
        metadata.append(path)
        return real_stat(path, *args, **kwargs)

    def observe(failure=None, *, on_entry=None):
        monkeypatch.setattr(os, "scandir", lambda path: Scan(path, failure, on_entry))
        monkeypatch.setattr(os, "stat", observed_stat)
        return scans, metadata

    return observe


@pytest.mark.parametrize("tree, capacity, paths, pulls", [
    ([], 1, [], [1]),
    (["empty/"], 1, [], [2, 1]),
    (["z/", "a/b/", "a/only.txt"], 4, ["a/only.txt"], [3, 3, 1, 1]),
    (["z/last.txt", "a/first.txt"], 4, ["a/first.txt", "z/last.txt"], [3, 2, 2]),
])
@pytest.mark.parametrize("operation", ["search_text", "discover_files"])
def test_exact_entry_capacity_admits_empty_and_multiple_directories(
    tmp_path, record_scandir, tree, capacity, paths, pulls, operation,
):
    for name in tree:
        file = tmp_path / name
        if name.endswith("/"):
            file.mkdir(parents=True, exist_ok=True)
        else:
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(b"hit")
    scans, _ = record_scandir()
    result = getattr(ScopedSearch(tmp_path, max_entries=capacity), operation)(
        "hit" if operation == "search_text" else ".txt", **LIMITS,
    )
    assert result["status"] == "complete"
    assert result["issues"] == result["limits_reached"] == []
    assert result["entries_considered"] == sum(len(scan.entries) for scan in scans)
    assert result["entries_considered"] == (0 if not tree else capacity)
    assert result["files_considered"] == len(paths)
    assert result["bytes_read"] == (3 * len(paths) if operation == "search_text" else 0)
    assert [item["source"]["path"] if operation == "search_text" else item["path"]
            for item in result["results"]] == paths
    assert [scan.pulls for scan in scans] == pulls
    assert all(scan.closes == 1 for scan in scans)


@pytest.mark.parametrize("directories", [False, True], ids=["files", "directories"])
def test_entry_overflow_probes_once_without_metadata_or_content(
    tmp_path, record_scandir, monkeypatch, directories,
):
    for name in ("z", "a", "m", "b"):
        if directories:
            (tmp_path / name).mkdir()
            (tmp_path / name / "only.txt").write_bytes(b"hit")
        else:
            (tmp_path / name).write_bytes(b"hit")
    scans, metadata = record_scandir()

    def forbidden(*args):
        pytest.fail("overflowing directory read source content")

    with monkeypatch.context() as patch:
        patch.setattr(os, "read", forbidden)
        result = ScopedSearch(tmp_path, max_entries=1).search_text("hit", **LIMITS)
    assert result == {
        "kind": "text_search", "status": "truncated", "results": [], "issues": [],
        "limits_reached": ["max_entries"], "files_considered": 0, "bytes_read": 0,
        "entries_considered": 1,
    }
    scan, = scans
    assert scan.pulls == 2 and len(scan.entries) == 2 and scan.closes == 1
    excess = scan.entries[1]
    assert excess.stat_calls == 0
    assert tmp_path / excess.name not in metadata
    # The overflow closes the directory handle, including on Windows.
    renamed = tmp_path.rename(tmp_path.with_name(tmp_path.name + "-closed"))
    renamed.rename(tmp_path)


@pytest.mark.parametrize("populated", [False, True], ids=["empty-child", "excess-child"])
def test_child_with_no_remaining_entries_probes_exhaustion_or_first_excess(
    tmp_path, record_scandir, populated,
):
    child = tmp_path / "child"
    child.mkdir()
    if populated:
        (child / "only.txt").write_bytes(b"hit")
    scans, metadata = record_scandir()
    result = ScopedSearch(tmp_path, max_entries=1).search_text("hit", **LIMITS)
    assert result["status"] == ("truncated" if populated else "complete")
    assert result["limits_reached"] == (["max_entries"] if populated else [])
    assert result["entries_considered"] == 1
    assert result["results"] == result["issues"] == []
    assert result["files_considered"] == result["bytes_read"] == 0
    assert [scan.pulls for scan in scans] == [2, 1]
    assert all(scan.closes == 1 for scan in scans)
    if populated:
        excess, = scans[1].entries
        assert excess.stat_calls == 0
        assert child / excess.name not in metadata


def test_excess_after_completed_directories_preserves_only_admitted_results(tmp_path, record_scandir):
    for name in ("c/never.txt", "b/z.txt", "b/a.txt", "a/only.txt"):
        file = tmp_path / name
        file.parent.mkdir(exist_ok=True)
        file.write_bytes(b"hit")
    scans, metadata = record_scandir()
    result = ScopedSearch(tmp_path, max_entries=5).search_text("hit", **LIMITS)
    assert result["status"] == "truncated"
    assert result["limits_reached"] == ["max_entries"] and result["issues"] == []
    assert result["entries_considered"] == 5
    assert result["files_considered"] == 1 and result["bytes_read"] == 3
    assert [(m["source"]["path"], m["source"]["revision"], m["start"], m["end"], m["text"])
            for m in result["results"]] == [("a/only.txt", revision(b"hit"), 0, 3, "hit")]
    assert [scan.pulls for scan in scans] == [4, 2, 2]
    assert sum(len(scan.entries) for scan in scans) == 6
    assert all(scan.closes == 1 for scan in scans)
    excess = scans[-1].entries[-1]
    assert excess.stat_calls == 0 and tmp_path / "b" / excess.name not in metadata

    # A separate, deliberate request can enumerate the previously truncated tree.
    scans.clear()
    larger = ScopedSearch(tmp_path, max_entries=7).search_text("hit", **LIMITS)
    assert larger["status"] == "complete" and larger["limits_reached"] == larger["issues"] == []
    assert [m["source"]["path"] for m in larger["results"]] == [
        "a/only.txt", "b/a.txt", "b/z.txt", "c/never.txt",
    ]
    assert larger["entries_considered"] == 7 and larger["bytes_read"] == 12
    assert all(scan.closes == 1 for scan in scans)


@pytest.mark.parametrize("failure_after", [0, 1])
def test_enumeration_failure_at_capacity_is_unavailable_without_retry(
    tmp_path, record_scandir, failure_after,
):
    (tmp_path / "only.txt").write_bytes(b"hit")
    scans, _ = record_scandir(failure=(0, failure_after))
    result = ScopedSearch(tmp_path, max_entries=1).search_text("hit", **LIMITS)
    assert result == {
        "kind": "text_search", "status": "unavailable", "results": [],
        "issues": [{"path": "", "code": "source_unavailable"}], "limits_reached": [],
        "files_considered": 0, "bytes_read": 0, "entries_considered": failure_after,
    }
    scan, = scans
    assert scan.pulls == failure_after + 1 and scan.closes == 1
    assert len(scan.entries) == failure_after
    renamed = tmp_path.rename(tmp_path.with_name(tmp_path.name + "-closed"))
    renamed.rename(tmp_path)


@pytest.mark.parametrize("stale_pin", [False, True])
def test_entry_truncation_retains_failure_and_stale_precedence(tmp_path, record_scandir, stale_pin):
    for name in ("a", "b", "c"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "only.txt").write_bytes(b"hit")
    scans, metadata = record_scandir(failure=(2, 1))
    pins = {"a/only.txt": revision(b"old")} if stale_pin else {}
    result = ScopedSearch(tmp_path, max_entries=5).search_text("hit", **LIMITS, expected_revisions=pins)
    assert result["status"] == ("stale" if stale_pin else "unavailable")
    assert result["limits_reached"] == ["max_entries"]
    assert result["issues"] == (
        [{"path": "a/only.txt", "code": "stale_revision"}] if stale_pin else []
    ) + [{"path": "b", "code": "source_unavailable"}]
    assert [m["source"]["path"] for m in result["results"]] == ([] if stale_pin else ["a/only.txt"])
    assert result["entries_considered"] == 5 and result["files_considered"] == 1
    assert result["bytes_read"] == 3
    assert [scan.pulls for scan in scans] == [4, 2, 2, 1]
    assert sum(len(scan.entries) for scan in scans) == 6
    assert all(scan.closes == 1 for scan in scans)
    excess, = scans[-1].entries
    assert excess.stat_calls == 0 and tmp_path / "c" / excess.name not in metadata


@pytest.mark.parametrize("limit, files, bytes_read", [
    ("max_files", 1, 3), ("max_bytes", 2, 3), ("max_results", 2, 6),
])
def test_exact_entry_admission_preserves_independent_request_ceilings(tmp_path, limit, files, bytes_read):
    (tmp_path / "b.txt").write_bytes(b"hit")
    (tmp_path / "a.txt").write_bytes(b"hit")
    limits = {**LIMITS, limit: 3 if limit == "max_bytes" else 1}
    result = ScopedSearch(tmp_path, max_entries=2).search_text("hit", **limits)
    assert result["status"] == "truncated" and result["limits_reached"] == [limit]
    assert result["issues"] == [] and result["entries_considered"] == 2
    assert result["files_considered"] == files and result["bytes_read"] == bytes_read
    assert [m["source"]["path"] for m in result["results"]] == ["a.txt"]


def test_directory_and_depth_limits_bound_discovery(tmp_path):
    (tmp_path / "nested" / "deeper").mkdir(parents=True)
    (tmp_path / "nested" / "deeper" / "notes.txt").write_bytes(b"hit")
    result = ScopedSearch(tmp_path, max_depth=1, max_entries=2).search_text("hit", **LIMITS)
    assert result["status"] == "truncated" and result["limits_reached"] == ["max_depth"]
    for index in range(10):
        (tmp_path / f"file-{index}").write_bytes(b"hit")
    result = ScopedSearch(tmp_path, max_entries=3).search_text("hit", **LIMITS)
    assert result["status"] == "truncated" and result["limits_reached"] == ["max_entries"]
    assert result["entries_considered"] == 3 and result["results"] == []


def test_deep_tree_below_depth_limit_and_early_exit_release_handles(tmp_path):
    directory = tmp_path
    for _ in range(32):
        directory = directory / "d"
        directory.mkdir()
    (directory / "notes.txt").write_bytes(b"hit hit")
    search = ScopedSearch(tmp_path, max_depth=32)
    result = search.search_text("hit", **{**LIMITS, "max_results": 1})
    assert result["status"] == "truncated" and result["limits_reached"] == ["max_results"]
    assert len(result["results"]) == 1
    # Open Windows handles denying delete would prevent either rename.
    (directory / "notes.txt").rename(directory / "renamed.txt")
    directory.rename(directory.with_name("renamed"))


def test_injected_provider_capability_enforces_selection_root_and_byte_budget(tmp_path):
    (tmp_path / "a.txt").write_bytes(b"hit")
    (tmp_path / "excluded.txt").write_bytes(b"private-canary")

    class BoundaryProvider:
        def execute(self, sources, request):
            for path in ("../outside.txt", "C:/outside.txt", "a\\..\\outside.txt", "excluded.txt"):
                with pytest.raises(ValueError):
                    sources.read(path)
            candidates = list(sources.paths())
            assert [candidate["path"] for candidate in candidates] == ["a.txt"]
            with pytest.raises(ValueError):
                list(sources.paths())
            first = sources.read("a.txt")
            assert first["text"] == "hit"
            assert sources.read("a.txt") is None
            return sources.outcome([])

    result = ScopedSearch(tmp_path, provider=BoundaryProvider()).search_text(
        "hit", **{**LIMITS, "max_bytes": 3}, exclude=["excluded.txt"],
    )
    assert result["status"] == "truncated" and result["bytes_read"] == 3
    assert result["limits_reached"] == ["max_bytes"]
    assert "private-canary" not in json.dumps(result)


def test_byte_budget_counts_real_reads_including_binary_files(tmp_path, monkeypatch):
    (tmp_path / "a.txt").write_bytes(b"hit")
    (tmp_path / "b.bin").write_bytes(b"\xff" * 5)
    (tmp_path / "c.txt").write_bytes(b"hit")
    real_read = os.read
    returned = []

    def counted(fd, size):
        data = real_read(fd, size)
        returned.append(len(data))
        return data

    monkeypatch.setattr(os, "read", counted)
    result = ScopedSearch(tmp_path).search_text("hit", **{**LIMITS, "max_bytes": 8})
    assert result["status"] == "truncated"
    assert sum(returned) == result["bytes_read"] == 8
    assert result["limits_reached"] == ["max_bytes"]


def test_documented_example_runs(tmp_path, monkeypatch):
    guide = Path(__file__).resolve().parents[1] / "docs" / "search-tools.md"
    examples = [block.split("```", 1)[0]
                for block in guide.read_text(encoding="utf-8").split("```python\n")[1:]]
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    for example in examples:
        exec(compile(example, str(guide), "exec"), {"root": tmp_path})


def installed_discovery_host():
    import json
    import os
    from pathlib import Path
    import sys
    from unittest.mock import patch

    target, base, payload, pin = sys.argv[1:]
    sys.path.insert(0, target)
    import plaino.search_tools
    from plaino.grant_store import GrantStore
    from plaino.responses import ResponsesClient
    from plaino.search_tools import ScopedSearch, register_search_tools
    from plaino.session import ToolObservations, TurnRunner
    from plaino.store import TurnStore
    from plaino.tool_permissions import grant_permission
    from plaino.tools import ToolRegistry
    from plaino.world_tools import GrantSelection, WorldTool, WorldTools

    assert Path(plaino.search_tools.__file__).resolve().is_relative_to(target)
    root = Path("project").resolve()
    arguments = json.loads(payload)
    limits = {key: value for key, value in arguments.items() if key != "query"}
    indexer = ReadingIndexer()
    registry = ToolRegistry()
    search = register_search_tools(registry, allowed_root=root, provider=indexer, **limits)
    specs = {spec["name"]: spec for spec in registry.specifications()}
    reader = ScopedSearch(root, **limits)
    grants = GrantStore("discovery.sqlite")
    observations = ToolObservations()
    reads = []
    real_read = os.read

    def counted(fd, size):
        data = real_read(fd, size)
        reads.append(len(data))
        return data

    def preflight(**options):
        assert root.is_dir() and options == arguments

    def select(name, binding, handler):
        spec = specs[name]
        tool = WorldTool(name, spec["description"], spec["parameters"], "read",
                         f"{binding}:{root}:1:64:1", preflight, handler)
        return WorldTools(session_id="chat", store=journal, grants=grants, tools=[tool],
                          observations=observations, clock=lambda: 110,
                          select_grant=lambda call: GrantSelection("names", 1))

    with TurnStore("discovery.sqlite") as journal:
        journal.create_session("chat")
        world = select("discover_files", "indexer", search.discover_files)
        proposal = world.proposal("discover_files", arguments)
        grants.create(grant_permission(proposal, source="user", user_event_id="approve-names",
                                       grant_id="names", now=100, expires_at=120))
        text_world = select("search_text", "literal", reader.search_text)
        denied = grants.claim("names", text_world.proposal("search_text", arguments),
                              expected_revision=1, attempt_id="other", call_id="text", now=105)
        assert not denied.allowed and denied.reason == "scope_mismatch"
        assert indexer.calls == []
        runner = TurnRunner(ResponsesClient(base, timeout=5), world, journal, tool_observations=observations)
        with patch.object(os, "read", counted):
            turn = runner.run("chat", "Find the settings filename.", model="loopback")
        assert turn.response_ids == ("proposal", "answer")
        assert indexer.calls == ["file_discovery"] and indexer.snapshots == []
        discovery_bytes = sum(reads)
        assert reads == []

    with patch.object(os, "read", counted):
        text = reader.search_text("3.14", expected_revisions={"settings.json": pin}, **limits)
    assert text["status"] == "complete" and text["bytes_read"] == sum(reads) == 29
    match, = text["results"]
    assert match["text"] == "3.14" and match["source"]["revision"] == pin
    print(discovery_bytes)


def test_installed_discovery_grant_denies_source_read(tmp_path, installed_cli, responses_server):
    _, target = installed_cli
    base, requests, replies = responses_server
    project = tmp_path / "project"
    project.mkdir()
    (project / "settings.json").write_bytes(SETTINGS)
    payload = json.dumps(DISCOVERY)
    call = {"type": "function_call", "call_id": "names-only", "name": "discover_files", "arguments": payload}
    replies.extend([{"id": "proposal", "status": "completed", "output": [call]},
                    completed("Done.", response_id="answer")])
    probe = "\n".join([inspect.getsource(ReadingIndexer), inspect.getsource(installed_discovery_host),
                       "installed_discovery_host()"])
    host = subprocess.run([sys.executable, "-I", "-S", "-B", "-W", "error", "-c", probe,
                           str(target), base, payload, revision(SETTINGS)], cwd=tmp_path,
                          capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert host.returncode == 0 and not host.stderr, (host.stdout, host.stderr)
    measured = int(host.stdout)
    assert measured == 0
    assert [request["path"] for request in requests] == ["/v1/responses"] * 2
    initial, followup = [request["body"] for request in requests]
    assert [tool["name"] for tool in initial["tools"]] == ["discover_files"]
    assert followup["previous_response_id"] == "proposal" and "3.14" not in json.dumps(followup)
    wire, = followup["input"]
    assert wire["type"] == "function_call_output" and wire["call_id"] == "names-only"
    refusal = json.loads(wire["output"])
    assert refusal == {"status": "unavailable", "error": {"code": "provider_unavailable",
                       "message": "Search provider unavailable; choose a provider or try a new explicit request."}}

    state = tmp_path / "discovery.sqlite"
    with TurnStore(state) as reopened:
        turn, = reopened.recover("chat")
    assert turn["status"] == "published" and turn["response"]["telemetry"]["tool_calls"] == 1
    assert [item["tool_call"]["type"] for item in turn["effects"]] == [
        "model_request", "function_call", "world_admission", "model_request",
    ]
    _, effect, admission, _ = turn["effects"]
    assert effect["tool_call"] == call and effect["result"] == wire
    evidence = admission["result"]["evidence"]
    assert evidence["tool"] == "discover_files" and evidence["arguments"] == DISCOVERY
    receipt = GrantStore(state).get_receipt(effect["effect_id"], "names-only")
    assert receipt.grant.consumed_at == 110 and evidence["claim"] == asdict(receipt)
    with closing(sqlite3.connect(state)) as database:
        assert database.execute("SELECT grant_id, call_id, revision FROM plaino_grant_receipts").fetchall() == [
            ("names", "names-only", 2),
        ]
    print(f"Discovery {refusal['status']}; {measured} source bytes read.")


def installed_occurrence_host():
    import json
    from pathlib import Path
    import sys

    target, base, payload = sys.argv[1:]
    sys.path.insert(0, target)
    import plaino.search_tools
    from plaino.file_tools import ScopedFiles
    from plaino.grant_store import GrantStore
    from plaino.responses import ResponsesClient
    from plaino.search_tools import ScopedSearch, StandardSearchProvider, register_search_tools
    from plaino.session import ToolObservations, TurnRunner
    from plaino.store import TurnStore
    from plaino.tool_permissions import grant_permission
    from plaino.tools import ToolRegistry
    from plaino.world_tools import GrantSelection, WorldTool, WorldTools

    assert Path(plaino.search_tools.__file__).is_relative_to(target)
    root = Path("project").resolve()
    limits = dict(max_files=1, max_bytes=34, max_results=1)
    arguments = json.loads(payload)
    if "after_match" not in arguments:
        print(json.dumps(ScopedSearch(root, **limits).search_text(**arguments)))
        return

    calls = []

    class CountedSearch(StandardSearchProvider):
        def execute(self, sources, request):
            calls.append(request.after_match)
            return super().execute(sources, request)

    registry = ToolRegistry()
    search = register_search_tools(registry, allowed_root=root, provider=CountedSearch(), **limits)
    spec, = [tool for tool in registry.specifications() if tool["name"] == "search_text"]

    def registered(call_id):
        result = registry.dispatch({"name": "search_text", "call_id": call_id, "arguments": payload})
        assert result["call_id"] == call_id
        return json.loads(result["output"])

    direct = search.search_text(**arguments)
    assert registered("confirm-ci") == direct
    hit, = direct["results"]
    source = hit["source"]
    evidence = ScopedFiles(root).read_file(source["path"], source["revision"], hit["start"], 32, 11)
    assert evidence["kind"] == "evidence" and evidence["text"] == "Python 3.14"
    assert len(calls) == 2

    def preflight(**options):
        assert root.is_dir() and options["max_results"] == 1

    tool = WorldTool(spec["name"], spec["description"], spec["parameters"], "read",
                     f"literal:{root}:1:34:1", preflight, search.search_text)
    grants = GrantStore("grants.sqlite")
    observations = ToolObservations()
    with TurnStore("chat.sqlite") as journal:
        journal.create_session("chat")
        world = WorldTools(session_id="chat", store=journal, grants=grants, tools=[tool],
                           observations=observations, clock=lambda: 110,
                           select_grant=lambda call: GrantSelection("approve-ci", 1))
        proposal = world.proposal(tool.name, arguments)
        grants.create(grant_permission(proposal, source="user", user_event_id="approve-read",
                                       grant_id="approve-ci", now=100, expires_at=120))
        changed = {**arguments, "after_match": {**arguments["after_match"], "start": 21, "end": 27}}
        denied = grants.claim("approve-ci", world.proposal(tool.name, changed), expected_revision=1,
                              attempt_id="other", call_id="changed", now=105)
        assert not denied.allowed and denied.reason == "scope_mismatch"
        assert grants.get_receipt("other", "changed") is None and len(calls) == 2
        runner = TurnRunner(ResponsesClient(base, timeout=5), world, journal, tool_observations=observations)
        turn = runner.run("chat", "Which Python version does CI use?", model="loopback")
        assert turn.response_ids == ("search", "answer")
        assert calls == [("versions.txt", source["revision"], 5, 11)] * 3

    file = root / "versions.txt"
    file.write_bytes(file.read_bytes().replace(b"3.14", b"3.15"))
    stale = search.search_text(**arguments)
    assert registered("stale-ci") == stale and len(calls) == 5
    assert stale["status"] == "stale" and stale["results"] == [] and stale["bytes_read"] == 34
    assert stale["issues"] == [{"path": "versions.txt", "code": "stale_revision"}]
    print(json.dumps(direct))


def test_installed_granted_search_after_live_hit(tmp_path, installed_cli, responses_server):
    _, target = installed_cli
    base, requests, replies = responses_server
    base = base.removesuffix("/v1") + "/occurrence/v1"
    project = tmp_path / "project"
    project.mkdir()
    file = project / "versions.txt"
    raw = b"docs Python 3.13\r\nci Python 3.14\r\n"
    file.write_bytes(raw)
    probe = inspect.getsource(installed_occurrence_host) + "\ninstalled_occurrence_host()"

    def run(arguments):
        host = subprocess.run([sys.executable, "-I", "-S", "-B", "-W", "error", "-c", probe,
                               str(target), base, json.dumps(arguments)], cwd=tmp_path,
                              capture_output=True, text=True, encoding="utf-8", timeout=60)
        assert host.returncode == 0 and not host.stderr, (host.stdout, host.stderr)
        return json.loads(host.stdout)

    limits = dict(query="Python", max_files=1, max_bytes=34, max_results=1)
    first = run(limits)
    assert first["status"] == "truncated" and first["limits_reached"] == ["max_results"]
    earlier, = first["results"]
    assert (earlier["start"], earlier["end"], earlier["text"]) == (5, 11, "Python")
    source = earlier["source"]
    assert (source["path"], source["revision"]) == (file.name, revision(raw))
    anchor = dict(path=source["path"], revision=source["revision"], start=earlier["start"], end=earlier["end"])
    arguments = dict(**limits, after_match=anchor, expected_revisions={file.name: source["revision"]},
                     context_chars=5, max_context_bytes=16)
    call = {"type": "function_call", "call_id": "find-ci", "name": "search_text",
            "arguments": json.dumps(arguments)}
    answer = "CI uses Python 3.14."
    replies.extend([{"id": "search", "status": "completed", "output": [call]},
                    completed(answer, response_id="answer")])
    expected = {"kind": "text_search", "status": "complete", "limits_reached": [], "issues": [],
                "entries_considered": 1, "files_considered": 1, "bytes_read": 34,
                "results": [{"source": source, "start": 21, "end": 27, "text": "Python",
                             "context": {"start": 16, "end": 32, "text": "\r\nci Python 3.14"}}]}
    assert run(arguments) == expected
    assert [request["path"] for request in requests] == ["/occurrence/v1/responses"] * 2
    initial, followup = [request["body"] for request in requests]
    definition, = initial["tools"]
    assert definition["name"] == "search_text" and "after_match" in definition["parameters"]["properties"]
    assert followup["previous_response_id"] == "search"
    wire, = followup["input"]
    assert wire["type"] == "function_call_output" and wire["call_id"] == "find-ci"
    assert json.loads(wire["output"]) == expected

    state = tmp_path / "chat.sqlite"
    with TurnStore(state) as reopened:
        turn, = reopened.recover("chat")
    assert turn["status"] == "published"
    published = turn["response"]["messages"][-1]
    assert published == {"role": "assistant", "content": answer}
    proposal, effect, admission, response = turn["effects"]
    assert [item["tool_call"]["type"] for item in turn["effects"]] == [
        "model_request", "function_call", "world_admission", "model_request",
    ]
    assert [item["result"]["response"]["id"] for item in (proposal, response)] == ["search", "answer"]
    assert turn["response"]["telemetry"]["tool_calls"] == 1
    assert effect["tool_call"] == call and effect["result"] == wire
    evidence = admission["result"]["evidence"]
    assert evidence["arguments"] == arguments and evidence["call_id"] == "find-ci"
    assert evidence["attempt_id"] == effect["effect_id"]
    receipt = GrantStore(tmp_path / "grants.sqlite").get_receipt(effect["effect_id"], "find-ci")
    assert receipt.grant.grant_id == "approve-ci" and receipt.grant.consumed_at == 110
    assert receipt.revision == 2 and evidence["claim"] == asdict(receipt)
    export = Path(__file__).resolve().parents[1] / ".state" / "atdd-live-occurrence.sqlite"
    export.parent.mkdir(exist_ok=True)
    with closing(sqlite3.connect(state)) as database, closing(sqlite3.connect(export)) as destination:
        database.backup(destination)
    hit, = json.loads(effect["result"]["output"])["results"]
    print(f"{hit['source']['path']}[{hit['start']}:{hit['end']}] {hit['text']}")
    print(published["content"])


def test_installed_wheel_search_and_registry_survive_process_reopen(tmp_path):
    repository = Path(__file__).resolve().parents[1]
    wheels = tmp_path / "wheels"
    wheels.mkdir()
    environment = tmp_path / "environment"

    def run(*arguments):
        completed = subprocess.run(
            [str(argument) for argument in arguments], cwd=tmp_path,
            capture_output=True, text=True, encoding="utf-8", timeout=120,
        )
        assert completed.returncode == 0, completed.stdout + completed.stderr
        return completed.stdout

    run(sys.executable, "-I", "-m", "pip", "wheel", "--no-index", "--no-deps",
        "--no-build-isolation", "--wheel-dir", wheels, repository)
    wheel, = wheels.glob("*.whl")
    # Match installed-product verification: a private environment uses shared
    # read-only test/build tools, while only its own site-packages receive code.
    venv.EnvBuilder(with_pip=False, system_site_packages=True).create(environment)
    interpreter = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    run(sys.executable, "-I", "-m", "pip", "--python", interpreter, "install",
        "--no-index", "--no-deps", "--ignore-installed", wheel)

    sources = tmp_path / "sources"
    sources.mkdir()
    raw = "A\U0001f642 café\r\ncafé CAFÉ".encode("utf-8")
    file = sources / "notes.txt"
    file.write_bytes(raw)
    (sources / "binary.bin").write_bytes(b"\xff")
    probe = r'''
import json, sys
from pathlib import Path
import plaino.search_tools
from plaino.search_tools import ScopedSearch, register_search_tools

assert Path(plaino.search_tools.__file__).is_relative_to(Path(sys.prefix))
assert "plaino.tools" not in sys.modules
limits = {"max_files": 10, "max_bytes": 100, "max_results": 10}
root = Path("sources")
pins = json.loads(sys.argv[1])
search = ScopedSearch(root)
direct = search.search_text("café", expected_revisions=pins, **limits)
discovery = search.discover_files("notes", **limits)
from plaino.tools import ToolRegistry
from plaino.file_tools import ScopedFiles
registry = ToolRegistry()
register_search_tools(registry, allowed_root=root)
receipt = registry.dispatch({
    "call_id": "installed-search", "name": "search_text",
    "arguments": json.dumps({"query": "café", "expected_revisions": pins, **limits}),
})
assert receipt["call_id"] == "installed-search"
registered = json.loads(receipt["output"])
assert registered == direct
bounded = search.search_text("café", **{**limits, "max_results": 1})
enabled = search.search_text("CAFÉ", ignore_case=True, expected_revisions=pins,
                             **{**limits, "max_results": 3})
case_receipt = registry.dispatch({
    "call_id": "installed-case-search", "name": "search_text",
    "arguments": json.dumps({"query": "CAFÉ", "ignore_case": True,
                             "expected_revisions": pins, **{**limits, "max_results": 3}}),
})
assert case_receipt["call_id"] == "installed-case-search"
assert json.loads(case_receipt["output"]) == enabled
for outcome in (direct, enabled):
    for match in outcome["results"]:
        source = match["source"]
        selected = ScopedFiles(root).read_file(source["path"], source["revision"],
                                               match["start"], match["end"], 32)
        assert selected["kind"] == "evidence" and selected["text"] == match["text"]
case_bounded = search.search_text("CAFÉ", ignore_case=True, **{**limits, "max_results": 2})
print(json.dumps({"search": direct, "discovery": discovery, "bounded": bounded,
                  "enabled": enabled, "case_bounded": case_bounded}))
'''
    observed = json.loads(run(interpreter, "-I", "-B", "-c", probe, "{}"))
    outcome = observed["search"]
    assert outcome["status"] == "complete"
    assert [(match["source"]["path"], match["source"]["revision"],
             match["start"], match["end"], match["text"]) for match in outcome["results"]] == [
        ("notes.txt", revision(raw), 3, 7, "café"),
        ("notes.txt", revision(raw), 9, 13, "café"),
    ]
    assert outcome["bytes_read"] == len(raw) + 1
    enabled = observed["enabled"]
    assert enabled["status"] == "complete" and enabled["limits_reached"] == []
    assert [(match["source"]["path"], match["source"]["revision"],
             match["start"], match["end"], match["text"]) for match in enabled["results"]] == [
        ("notes.txt", revision(raw), 3, 7, "café"),
        ("notes.txt", revision(raw), 9, 13, "café"),
        ("notes.txt", revision(raw), 14, 18, "CAFÉ"),
    ]
    assert enabled["bytes_read"] == len(raw) + 1
    assert observed["case_bounded"]["status"] == "truncated"
    assert observed["case_bounded"]["limits_reached"] == ["max_results"]
    assert observed["case_bounded"]["results"] == enabled["results"][:2]
    assert outcome["issues"] == [{"path": "binary.bin", "code": "binary_file"}]
    discovered, = observed["discovery"]["results"]
    assert discovered["path"] == "notes.txt"
    assert discovered["revision"] is None and discovered["content_inspected"] is False
    assert observed["discovery"]["bytes_read"] == 0
    assert observed["bounded"]["status"] == "truncated"
    assert observed["bounded"]["results"] == outcome["results"][:1]
    assert observed["bounded"]["limits_reached"] == ["max_results"]

    # A new interpreter must launch and reject the old pin after the file changes.
    file.write_bytes("changed café".encode("utf-8"))
    reopened = json.loads(run(interpreter, "-I", "-B", "-c", probe,
                              json.dumps({"notes.txt": revision(raw)})))
    assert reopened["search"]["status"] == "stale"
    assert reopened["search"]["results"] == []
    assert reopened["search"]["issues"] == [
        {"path": "binary.bin", "code": "binary_file"},
        {"path": "notes.txt", "code": "stale_revision"},
    ]
    assert reopened["enabled"] == reopened["search"]
