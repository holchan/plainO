"""Observe actual request bodies and real handler entries, including denied proposals."""

from contextlib import contextmanager
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "scoped_tool_discovery.py"
spec = importlib.util.spec_from_file_location("scoped_tool_discovery", EXAMPLE)
example = importlib.util.module_from_spec(spec)
spec.loader.exec_module(example)


def execute(script, *, candidates=lambda: ("measure_length",), available=None, permitted=None):
    registry, entries = example.synthetic_catalogue(3)
    whole = tuple(tool["name"] for tool in registry.specifications())
    with example.scripted_provider(script) as (client, bodies):
        outcome = example.run_request(client, registry, "A host-provided request with no routing keywords.",
                                      candidates=candidates, available=available or (lambda: whole),
                                      permitted=permitted or (lambda: whole), model="chosen-by-host")
    return outcome, entries, [json.loads(body) for body in bodies]


def test_plain_question_does_not_discover_or_execute():
    outcome, entries, requests = execute([example.reply("Direct answer")])
    assert outcome == {"answer": "Direct answer", "tool_results": []}
    assert entries == []
    assert len(requests) == 1
    assert [tool["name"] for tool in requests[0]["tools"]] == ["discover_tools"]
    assert requests[0]["model"] == "chosen-by-host"
    assert requests[0]["stream"] is False


def test_scripted_provider_propagates_fixture_failure():
    with pytest.raises(RuntimeError, match="scripted provider failed") as failure:
        with example.scripted_provider([]) as (client, bodies):
            client.create({"model": "scripted-offline", "input": []})
    assert isinstance(failure.value.__cause__, StopIteration)
    assert len(bodies) == 1

def test_discover_then_use_actual_handler_and_correlated_result():
    outcome, entries, requests = execute([
        example.call("discover_tools"), example.call("measure_length", {"metres": 2.5}),
        example.reply("2500 millimetres."),
    ])
    assert entries == [{"name": "measure_length", "metres": 2.5}]
    assert [[tool["name"] for tool in request["tools"]] for request in requests] == [
        ["discover_tools"], ["measure_length"], ["measure_length"],
    ]
    assert {request["model"] for request in requests} == {"chosen-by-host"}
    assert json.loads(requests[1]["input"][-1]["output"]) == {
        "status": "ready", "names": ["measure_length"],
    }
    result = requests[2]["input"][-1]
    assert result["call_id"] == requests[2]["input"][-2]["call_id"] == "measure_length-call"
    assert json.loads(result["output"]) == {"millimetres": 2500.0}
    assert outcome["tool_results"][-1] == result


@pytest.mark.parametrize(("candidates", "available", "permitted", "status", "names"), [
    (("missing_tool",), ("measure_length",), ("measure_length",), "unavailable", []),
    (("measure_length",), (), ("measure_length",), "unavailable", []),
    (("measure_length",), ("measure_length",), (), "disallowed", []),
    (("measure_length", "reference_001"), ("measure_length", "reference_001"),
     ("measure_length", "reference_001"), "ambiguous", ["measure_length", "reference_001"]),
])
def test_discovery_does_not_choose_missing_disallowed_or_ambiguous_tools(
        candidates, available, permitted, status, names):
    outcome, entries, requests = execute([
        example.call("discover_tools"), example.reply("Need host clarification."),
    ], candidates=lambda: candidates, available=lambda: available, permitted=lambda: permitted)
    assert entries == []
    assert json.loads(outcome["tool_results"][0]["output"]) == {"status": status, "names": names}
    assert [tool["name"] for tool in requests[1]["tools"]] == ["discover_tools"]


@pytest.mark.parametrize("after_discovery", [False, True])
def test_guessing_registered_but_hidden_name_never_enters_handler(after_discovery):
    registry, entries = example.synthetic_catalogue(3)
    script = ([example.call("discover_tools")] if after_discovery else [])
    script.append(example.call("reference_001"))
    with example.scripted_provider(script) as (client, bodies):
        with pytest.raises(ValueError, match="outside the active selection"):
            example.run_request(client, registry, "Any wording", candidates=lambda: ("measure_length",),
                                available=lambda: ("measure_length", "reference_001"),
                                permitted=lambda: ("measure_length", "reference_001"))
    assert entries == []
    assert len(bodies) == 1 + int(after_discovery)


@pytest.mark.parametrize(("changed", "error", "message"), [
    ("candidates", ValueError, "stale_selection"),
    ("available", ValueError, "unavailable"),
    ("permitted", PermissionError, "disallowed"),
])
def test_current_host_conditions_are_rechecked_before_dispatch(changed, error, message):
    registry, entries = example.synthetic_catalogue(1)
    snapshots = iter([("measure_length",), ()])
    host = {name: (lambda: ("measure_length",)) for name in ("candidates", "available", "permitted")}
    host[changed] = lambda: next(snapshots)
    with example.scripted_provider([
        example.call("discover_tools"), example.call("measure_length", {"metres": 2.5}),
    ]) as (client, bodies):
        with pytest.raises(error, match=message):
            example.run_request(client, registry, "Any wording", **host)
    assert entries == []
    assert len(bodies) == 2


def test_comparison_counts_all_actual_wire_bodies_and_exposes_the_whole_baseline(monkeypatch):
    provider = example.scripted_provider
    captured = []

    @contextmanager
    def capture(replies):
        with provider(replies) as (client, bodies):
            captured.append(bodies)
            yield client, bodies

    monkeypatch.setattr(example, "scripted_provider", capture)
    comparison = example.compare(64, specialist=True)
    for strategy, bodies in zip(("scoped", "whole"), captured, strict=True):
        assert comparison[strategy]["call_bytes"] == [len(body) for body in bodies]
        assert comparison[strategy]["total_bytes"] == sum(map(len, bodies))
    scoped, whole = [[json.loads(body) for body in bodies] for bodies in captured]
    assert len(scoped) == 3
    assert len(whole) == 2
    assert [[tool["name"] for tool in request["tools"]] for request in scoped] == [
        ["discover_tools"], ["measure_length"], ["measure_length"],
    ]
    expected = {"measure_length"} | {f"reference_{index:03d}" for index in range(1, 64)}
    for request in whole:
        assert {tool["name"] for tool in request["tools"]} == expected
    assert json.loads(scoped[-1]["input"][-1]["output"]) == {"millimetres": 2500.0}
    assert json.loads(whole[-1]["input"][-1]["output"]) == {"millimetres": 2500.0}


def test_entry_point_measures_totals_and_keeps_costlier_counterexample(tmp_path):
    completed = subprocess.run([sys.executable, "-B", str(EXAMPLE)], cwd=tmp_path,
                               capture_output=True, text=True, timeout=30, check=True)
    report = json.loads(completed.stdout)
    simple, specialist, counterexample = report["comparisons"]
    for comparison in (simple, specialist, counterexample):
        for strategy in ("scoped", "whole"):
            measured = comparison[strategy]
            assert measured["total_bytes"] == sum(measured["call_bytes"])
        assert comparison["scoped_minus_whole_bytes"] == (
            comparison["scoped"]["total_bytes"] - comparison["whole"]["total_bytes"])
    assert len(simple["scoped"]["call_bytes"]) == len(simple["whole"]["call_bytes"]) == 1
    assert simple["scoped"]["handler_entries"] == simple["whole"]["handler_entries"] == []
    assert simple["scoped_minus_whole_bytes"] < 0
    assert specialist["scoped_minus_whole_bytes"] < 0
    assert counterexample["scoped_minus_whole_bytes"] > 0
    for comparison in (specialist, counterexample):
        assert len(comparison["scoped"]["call_bytes"]) == 3
        assert len(comparison["whole"]["call_bytes"]) == 2
        for strategy in ("scoped", "whole"):
            assert comparison[strategy]["handler_entries"] == [{"name": "measure_length", "metres": 2.5}]
            assert json.loads(comparison[strategy]["tool_results"][-1]["output"]) == {"millimetres": 2500.0}
