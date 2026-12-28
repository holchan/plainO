"""Run the host and the returning reader outside the checkout against a wheel."""

from contextlib import closing
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from unittest import TestCase

if __name__ == "__main__":
    sys.path.insert(0, sys.argv[1])
else:
    from test_cli import installed_cli, provider as responses_server
    from test_responses import json_reply

from plaino.authority import Authority, Change, Proposal
from plaino.context import Passage, Source
from plaino.conversation_context import ConversationBinding, prepare_conversation_context
from plaino.edit_readback import compare_pending_edit
from plaino.patch_tools import LocalPatchProvider, patch_turn_observer, register_patch_tools
from plaino.responses import ResponsesClient
from plaino.session import ToolObservations, TurnError, TurnRunner, _prepare_submission
from plaino.store import TurnStore
from plaino.streaming_store import DurableStreamingTurnError, DurableStreamingTurnRunner
from plaino.tools import ToolRegistry


def _revision(raw):
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def _review(patch, path="note.txt"):
    source = patch.inspect_edit_file(path)["source"]
    assert source["revision"] == _revision(b"red\n")
    return {"operation_id": "change-1", "path": path, "identity": source["identity"], "revision": source["revision"],
            "edits": [{"start": 0, "end": 3, "expected": "red", "replacement": "blue"}]}


def _call(kind, approved):
    return {"type": "function_call", "status": "completed", "name": kind + "_edit",
            "call_id": kind + "-1", "id": kind + "-item", "arguments": json.dumps(approved)}


def _response(kind, call):
    return {"id": "resp_" + kind, "object": "response", "status": "completed", "output": [call]}


def _check_preview(output, approved):
    assert output["type"] == "function_call_output" and output["call_id"] == "preview-1"
    assert json.loads(output["output"]) == {
        "status": "preview", "operation_id": "change-1", "identity": approved["identity"],
        "path": "note.txt", "edits": approved["edits"], "applied_edits": [], "requires_readback": False,
        "text": "blue\n", "old_revision": _revision(b"red\n"), "new_revision": _revision(b"blue\n"),
    }


def _crash(base):
    admissions = []

    class ExitAfterReplace(LocalPatchProvider):
        def _replace(self, directory, stage, target):
            assert target == "note.txt" and admissions == ["preview-1", "apply-1"]
            super()._replace(directory, stage, target)
            os._exit(73)

    class ReviewedTools(ToolRegistry):
        def dispatch(self, call):
            kind = ("preview", "apply")[len(admissions)]
            assert call == _call(kind, approved) and _review(patch) == approved
            admissions.append(call["call_id"])
            output = super().dispatch(call)
            assert kind == "preview"
            _check_preview(output, approved)
            return dict(output, status="completed")

    class CompletedOutputs(ToolObservations):
        def __call__(self, event):
            if event["phase"] == "completed":
                event["result"]["status"] = "completed"
            super().__call__(event)

    patch = ExitAfterReplace(Path.cwd())
    approved = _review(patch)
    observations = CompletedOutputs()
    tools = ReviewedTools(observe=patch_turn_observer(observations))
    register_patch_tools(tools, patch)
    with TurnStore("edit.sqlite") as store:
        store.create_session("edit")
        runner = TurnRunner(ResponsesClient(base, timeout=5), tools=tools, store=store,
                            tool_observations=observations)
        runner.run("edit", "Preview red to blue, then apply once", max_tool_rounds=2)
    raise AssertionError("missed replacement crash window")


def _restart(base):
    patch = LocalPatchProvider(Path.cwd())
    assert patch.readback_edit("change-1")["error"]["code"] == "operation_unknown"
    with TurnStore("edit.sqlite", read_only=True) as store:
        row, = store.recovery_page("edit", limit=1, max_effects=4, max_bytes=65536)["rows"]
        _, preview, _, pending = row["effects"]
        assert row["response"] is None and row["status"] == "needs_reconciliation"
        assert [effect["status"] for effect in row["effects"]] == ["observed"] * 3 + ["unknown"]
        assert pending["result"] is None and store.messages("edit") == []
        report = compare_pending_edit(store, patch, session_id="edit", turn_id=row["turn_id"], turn_position=row["id"],
            preview_effect_id=preview["effect_id"], effect_id=pending["effect_id"], max_effects=4, max_bytes=65536)
        assert (report.session_id, report.turn_id, report.turn_position) == ("edit", row["turn_id"], row["id"])
        assert (report.preview_effect_id, report.effect_id) == (preview["effect_id"], pending["effect_id"])
        assert (report.preview_call_id, report.call_id) == ("preview-1", "apply-1")
        comparison = report.comparison
        assert report.operation_id == comparison["operation_id"] == "change-1"
        assert comparison["status"] == "comparison" and comparison["observed_state"] == "expected"
        assert comparison["old_revision"] == _revision(b"red\n")
        assert comparison["new_revision"] == comparison["source"]["revision"] == _revision(b"blue\n")
        assert Path("note.txt").read_bytes() == b"blue\n"
    assert patch.readback_edit("change-1")["error"]["code"] == "operation_unknown"
    observations = ToolObservations()
    tools = ToolRegistry(observe=patch_turn_observer(observations))
    register_patch_tools(tools, patch)
    with TurnStore("edit.sqlite") as store:
        for runner, failure in ((TurnRunner, TurnError), (DurableStreamingTurnRunner, DurableStreamingTurnError)):
            active = runner(ResponsesClient(base, timeout=5), store=store, tools=tools,
                            tool_observations=observations)
            with TestCase().assertRaises(failure) as stopped:
                active.run("edit", "Start another turn")
            assert stopped.exception.code == "needs_reconciliation"
        assert observations.events() == [] and store.messages("edit") == []
    print(f"{report.operation_id}: {comparison['observed_state']}; awaiting reconciliation")


def _raw(state):
    with closing(sqlite3.connect(state.as_uri() + "?mode=ro", uri=True)) as database:
        return {table: database.execute(f"SELECT * FROM {table} ORDER BY rowid").fetchall()
                for table in ("turns", "effects", "events", "messages")}


def _run(root, target, action, *args, expected=0):
    process = subprocess.run([sys.executable, "-I", "-S", "-B", "-W", "error", str(Path(__file__).resolve()),
                              str(target), action, *args], cwd=root, capture_output=True, text=True, timeout=60)
    if process.returncode != expected or process.stderr:
        raise AssertionError(f"{action} exited {process.returncode}: {process.stdout}\n{process.stderr}")
    return process.stdout.strip()


def test_installed_crash_after_replacement(tmp_path, installed_cli, responses_server):
    base, requests, replies = responses_server
    base = base.removesuffix("/v1") + "/edit/v1"
    note, state = tmp_path / "note.txt", tmp_path / "edit.sqlite"
    note.write_bytes(b"red\n")
    approved = _review(LocalPatchProvider(tmp_path))

    def after_preview(handler):
        body = requests[-1]["body"]
        assert body["previous_response_id"] == "resp_preview" and note.read_bytes() == b"red\n"
        output, = body["input"]
        assert output["status"] == "completed"
        _check_preview(output, approved)
        json_reply(_response("apply", _call("apply", approved)))(handler)

    replies.extend([_response("preview", _call("preview", approved)), after_preview])
    assert _run(tmp_path, installed_cli[1], "crash", base, expected=73) == "replace note.txt"
    assert note.read_bytes() == b"blue\n" and state.is_file()
    replaced = note.stat()
    before = _raw(state)
    assert len(before["effects"]) == 4 and not before["messages"]
    with TurnStore(state, read_only=True) as store:
        turn, = store.recover("edit")
        first, preview, second, pending = turn["effects"]
        for model, effect, kind in ((first, preview, "preview"), (second, pending, "apply")):
            assert effect["tool_call"] == _call(kind, approved)
            assert model["result"]["response"] == _response(kind, effect["tool_call"])
        assert requests[1]["body"]["input"] == [preview["result"]] and pending["result"] is None
    output = _run(tmp_path, installed_cli[1], "restart", base)
    assert output == "change-1: expected; awaiting reconciliation"
    assert _raw(state) == before
    assert note.read_bytes() == b"blue\n" and os.path.samestat(replaced, note.stat())
    assert note.stat().st_mtime_ns == replaced.st_mtime_ns
    assert [request["path"] for request in requests] == ["/edit/v1/responses"] * 2
    assert requests[0]["body"]["input"] == [{"role": "user", "content": "Preview red to blue, then apply once"}]
    print(output)


def _pair(approved, plan):
    preview, apply = _call("preview", approved), _call("apply", approved)
    output = {"type": "function_call_output", "call_id": "preview-1", "output": json.dumps(plan)}
    initial = {"model": "fixture", "input": [{"role": "user", "content": "Edit"}]}
    follow = {"model": "fixture", "previous_response_id": "resp_preview", "input": [output]}
    return [
        ("first", {"type": "model_request", "name": "responses.create", "call_id": "turn:model:0",
                   "arguments": initial}, {"type": "model_response", "response": _response("preview", preview)}),
        ("before", preview, output),
        ("second", {"type": "model_request", "name": "responses.create", "call_id": "turn:model:1",
                    "arguments": follow}, {"type": "model_response", "response": _response("apply", apply)}),
        ("pending", apply, None),
    ]


def _record(store, effects, request=None):
    store.create_session("edit")
    store.begin_turn("edit", "unselected", {"unrelated": True})
    store.begin_turn("edit", "turn", effects[0][1]["arguments"] if request is None else request)
    for identity, call, result in effects:
        store.record_attempt("turn", identity, call)
        if result is not None:
            store.record_observation("turn", identity, result)


def _malformed(approved, plan):
    for change in ({"stream": True}, {"instructions": False}, {"tools": [None]}, {"input": []},
                   {"input": [{"role": "assistant", "content": "Edit"}]}, {}):
        pair = _pair(approved, plan)
        pair[0][1]["arguments"] = (pair[0][1]["arguments"] if change else {"model": "fixture"}) | change
        pair[2][1]["arguments"].update({key: change[key] for key in ("instructions", "tools") if key in change})
        yield "invalid direct request", pair
    incomplete = {"type": "message", "role": "assistant", "status": "incomplete", "content": []}
    for index, change in ((2, {"usage": {"input_tokens": False}}), (0, {"status": "incomplete"}),
                          (2, {"output": [_call("apply", approved), _call("preview", approved)]}),
                          (2, {"output": [_call("apply", approved), dict(_call("preview", approved), call_id="more")]}),
                          (2, {"output": [_call("apply", approved), None]}),
                          (2, {"output": [_call("apply", approved), incomplete]}),
                          (2, {"output": [_call("apply", {})]}),
                          (0, {"previous_response_id": "foreign"}),
                          (2, {"previous_response_id": "foreign"}), (2, {"previous_response_id": None})):
        pair = _pair(approved, plan)
        pair[index][2]["response"].update(change)
        yield (index, change), pair
    for field, value in (("path", "private.txt"), ("operation_id", "private"), ("identity", "0:0"),
                         ("revision", _revision(b"foreign")), ("edits", approved["edits"][::-1]),
                         ("expected", "private"), ("replacement", "private"), ("start", False)):
        pair = _pair(approved, plan)
        changed = deepcopy(approved)
        target = changed if field in changed else changed["edits"][0]
        target[field] = value
        pair[1][1]["arguments"] = json.dumps(changed)
        yield field, pair
    for number in ("NaN", "1e999", "Infinity", "0.0", '0, "start": 0'):
        pair = _pair(approved, plan)
        call = pair[3][1]
        call["arguments"] = call["arguments"].replace('"start": 0', '"start": ' + number)
        yield number, pair
    for label, text in (("missing", '{}'), ("malformed", '{"private":'),
                        ("duplicate", '{"text":"private",' + json.dumps(plan)[1:]),
                        ("wrong type", json.dumps(dict(plan, requires_readback=0))),
                        ("tampered", json.dumps(dict(plan, text="blue!private",
                                                     new_revision=_revision(b"blue!private"))))):
        pair = _pair(approved, plan)
        pair[1][2]["output"] = text
        yield label, pair
    for change in ({"call_id": "foreign"}, {"status": "failed"}):
        pair = _pair(approved, plan)
        pair[1][2].update(change)
        yield change, pair
    pair = _pair(approved, plan)
    pair[2][1]["arguments"]["input"] = [dict(pair[1][2], output="{}")]
    yield "foreign continuation", pair
    pair = _pair(approved, plan)
    pair[1], pair[3] = pair[3], pair[1]
    yield "later preview", pair
    pair = _pair(approved, plan)
    failure = {"phase": "failed", "call": pair[3][1], "handler_started": True,
               "result": {"type": "function_call_output", "call_id": "apply-1", "output": "{}"}}
    pair.append(("diagnostic", {"type": "dispatch_observation", "name": "tools.dispatch.observation",
                                "call_id": "turn:dispatch:pending",
                                "arguments": {"effect_id": "pending", "observation": failure}}, failure))
    yield "terminal diagnostic", pair


def _atomic():
    class ObservedStore(TurnStore):
        def recovery_page(self, session_id, **options):
            pages.append((session_id, options))
            return super().recovery_page(session_id, **options)

    class ObservedPatch(LocalPatchProvider):
        comparisons = accesses = 0

        def compare_edit(self, request, preview):
            self.comparisons += 1
            return super().compare_edit(request, preview)

        def _directories(self, parts):
            self.accesses += 1
            return super()._directories(parts)

    note, original = Path("note.txt"), LocalPatchProvider(Path.cwd())
    note.write_bytes(b"red\n")
    approved = _review(original)
    approved["edits"].append({"start": 3, "end": 3, "expected": "", "replacement": "!"})
    plan = original.preview_edit(**approved)
    assert plan["text"] == "blue!\n"
    fresh = ObservedPatch(Path.cwd())
    selection = dict(session_id="edit", turn_id="turn", turn_position=2, preview_effect_id="before",
                     effect_id="pending", max_effects=5, max_bytes=65536)

    def reject(store, label, **changes):
        accesses = fresh.accesses
        with TestCase().assertRaises(ValueError, msg=label) as error:
            compare_pending_edit(store, fresh, **(selection | changes))
        assert not any(word in str(error.exception) for word in ("private", "note.txt", "blue", "red\n"))
        assert fresh.accesses == accesses, label

    def check(pair, failure=None, proposal=None):
        with TurnStore(":memory:") as store:
            _record(store, pair, proposal)
            if failure is not None:
                return reject(store, failure)
            before = fresh.accesses
            assert compare_pending_edit(store, fresh, **selection).comparison["observed_state"] == "original"
            assert fresh.accesses == before + 1

    for label, pair in _malformed(approved, plan):
        check(pair, label)
    rule = Passage(Source("project", "rule", "1", "user"), 0, 4, "Read")
    authority = Authority("project", (Change(1, "rule", rule, Proposal("project", 0, "rule", rule)),))
    prepared = prepare_conversation_context(ConversationBinding("project", "edit", 1), authority=authority,
        current_input=Passage(Source("edit", "prompt", "1", "user"), 0, 4, "Edit"), model="fixture",
        max_items=8, max_bytes=65536, max_request_bytes=65536)
    context = _prepare_submission(prepared, authority, "edit", "Edit", "fixture", None, 65536)
    pair = _pair(approved, plan)
    initial = pair[0][1]["arguments"] = dict(context["request"], tools=[{"name": "preview_edit"}])
    pair[2][1]["arguments"].update(tools=initial["tools"], instructions="Read")
    proposal = {"schema": "plaino.session.proposal/1", "request": initial, "context": context}
    pair[0][2]["response"]["previous_response_id"] = None
    pair[2][2]["response"]["previous_response_id"] = "resp_preview"
    check(pair, proposal=proposal)
    check(pair, "missing context", {key: proposal[key] for key in ("schema", "request")})
    for mutate in (lambda data: data.pop("request"), lambda data: data["origins"].clear(),
                   lambda data: data["binding"].update(session_scope="foreign"),
                   lambda data: data["binding"].update(authority_revision=-1),
                   lambda data: data["request"].update(model="other"), lambda data: data["request"].update(tools=[{}]),
                   lambda data: data["provenance"][0]["source"].update(scope="foreign"),
                   lambda data: data["provenance"][-1]["source"].update(scope="foreign")):
        retained = deepcopy(proposal)
        mutate(retained["context"])
        check(pair, mutate, retained)
    del context["origins"][0], context["provenance"][0]
    context["provenance"][0]["item_index"] = 0
    for request in (context["request"], initial, pair[2][1]["arguments"]):
        request["instructions"] = ""
    for revision in (0, 1, 2):
        context["binding"]["authority_revision"] = revision
        check(pair, "empty first authority revision" if revision == 1 else None, proposal)

    def sibling(name, arguments, result, failure=None):
        pair = _pair(approved, plan)
        prior = dict(pair[1][1], name=name, call_id="prior", id="prior-item", arguments=arguments)
        output = dict(pair[1][2], call_id="prior", output=result)
        pair[0][2]["response"]["output"].insert(0, prior)
        pair[2][1]["arguments"]["input"].insert(0, output)
        pair.insert(1, ("prior", prior, output))
        count = fresh.comparisons
        check(pair, failure)
        assert fresh.comparisons == count + (failure is None)

    other = dict(approved, operation_id="other")
    independent = json.dumps(original.preview_edit(**other))
    sibling("preview_edit", json.dumps(other), independent)
    malformed = ('{"operation_id":"change-1",' + json.dumps(other)[1:], "{", "{}",
                 json.dumps(other).replace('"start": 0', '"start": 1e999'), '{"operation_id":"change-1"}')
    for arguments in malformed:
        sibling("preview_edit", arguments, independent, "impossible preview success")
        observations = ToolObservations()
        registry = ToolRegistry(observe=patch_turn_observer(observations))
        register_patch_tools(registry, original)
        refusal = registry.dispatch(dict(name="preview_edit", call_id="prior", arguments=arguments))
        assert observations.events()[-1]["handler_started"] is False
        assert json.loads(refusal["output"])["error"]["code"] == "invalid_arguments"
        sibling("preview_edit", arguments, refusal["output"])
    sibling("preview_edit", json.dumps(approved), refusal["output"], "viable duplicate")
    sibling("preview_edit", json.dumps(other), json.dumps(dict(plan, operation_id="third")), "wrong identity")
    sibling("preview_edit", json.dumps(other), json.dumps(plan), "contradictory observed operation")
    assert fresh.accesses == 4 + len(malformed)
    def lookup(identity, result, failure=None):
        sibling("readback_edit", json.dumps({"operation_id": identity}), json.dumps(result), failure)

    unknown = original.readback_edit("change-1")
    lookup("change-1", unknown)
    lookup("change-1", dict(unknown, operation_id="change-1"))
    for conflict in (dict(operation_id="other"), dict(requires_readback=True), dict(attempt={}),
                     dict(observed_state="expected"), dict(applied_edits=approved["edits"])):
        lookup("change-1", unknown | conflict, "contradictory negative lookup")
    for identity in ("other", "change-1"):
        Path("other.txt").write_bytes(b"red\n")
        request = dict(_review(original, "other.txt"), operation_id=identity)
        assert original.apply_edit(**request)["status"] == "applied"
        saved = original.readback_edit(identity)
        assert saved["attempt"]["path"] == "other.txt"
        conflict = "consumed ID" if identity == "change-1" else None
        lookup(identity, saved, conflict)
        compact = {key: saved[key] for key in ("status", "operation_id", "observed_state")}
        lookup(identity, compact, conflict)
        Path("other.txt").unlink()
        failed = original.readback_edit(identity)
        assert failed["status"] == "unknown" and failed["requires_readback"] is True
        lookup(identity, failed, conflict)
        lookup(identity, dict(failed, operation_id="foreign"), "conflicting failure")
        del failed["operation_id"]
        lookup(identity, failed, conflict)
    lookup("other", compact, "conflicting compact result")
    lookup("other", dict(saved, operation_id="other"), "conflicting nested attempt")
    denial = dict(status="rejected", operation_id="other", error={"code": "not_authorized"},
                  applied_edits=[], requires_readback=False, elapsed_ms=0.25)
    sibling("apply_edit", json.dumps(other), json.dumps(denial))
    sibling("apply_edit", json.dumps(other), json.dumps(dict(denial, operation_id="change-1")), "foreign denial")
    for value in ("NaN", "Infinity", "1e999", '0.25, "elapsed_ms": 1'):
        sibling("apply_edit", json.dumps(other), json.dumps(denial).replace("0.25", value), value)
    fresh = ObservedPatch(Path.cwd())
    pair = _pair(approved, plan)
    pair[1][1]["arguments"] = json.dumps(approved, sort_keys=True, indent=2)
    with TurnStore("pair.sqlite") as store:
        _record(store, pair)
    pages = []
    with ObservedStore("pair.sqlite", read_only=True) as store:
        for field, value in (("session_id", "foreign"), ("turn_id", "unselected"), ("turn_position", 1),
                             ("turn_position", True), ("preview_effect_id", "first"), ("effect_id", "before"),
                             ("max_effects", 3), ("max_bytes", 100)):
            reject(store, field, **{field: value})
        before, count = store.events("edit"), fresh.comparisons
        pages.clear()
        report = compare_pending_edit(store, fresh, **selection)
        assert pages == [("edit", dict(limit=1, after_id=1, upper_id=2, max_effects=5, max_bytes=65536))]
        assert report.comparison["observed_state"] == "original" and fresh.comparisons == count + 1
        report.comparison["source"].clear()
        note.write_bytes(b"green\n")
        changed = compare_pending_edit(store, fresh, **selection).comparison
        assert changed["observed_state"] == "other" and changed["source"]["revision"] == _revision(b"green\n")
        assert note.read_bytes() == b"green\n"
        note.unlink()
        missing = compare_pending_edit(store, fresh, **selection).comparison
        assert missing["status"] == "unknown" and missing["error"]["code"] == "file_unavailable"
        assert not note.exists() and store.events("edit") == before and store.messages("edit") == []
        assert fresh.comparisons == count + 3 and fresh.accesses == 3
    with TurnStore("pair.sqlite") as store:
        store.record_observation("turn", "pending", {"readback": "independent"})
        reject(store, "settled attempt")


def test_installed_pair_admission_and_current_bytes(tmp_path, installed_cli):
    assert _run(tmp_path, installed_cli[1], "atomic") == ""


def _repeat_preview(approved):
    return dict(_call("preview", approved), call_id="preview-2", id="preview-2-item",
                arguments=json.dumps(approved, sort_keys=True, indent=2))


def _check_repeat_preview(output, approved):
    assert output["type"] == "function_call_output" and output["call_id"] == "preview-2"
    assert json.loads(output["output"]) == {
        "status": "preview", "operation_id": "change-1", "identity": approved["identity"],
        "path": "note.txt", "edits": approved["edits"], "applied_edits": [], "requires_readback": False,
        "text": "blue\n", "old_revision": _revision(b"red\n"), "new_revision": _revision(b"blue\n"),
    }


class CountedPatch(LocalPatchProvider):
    comparisons = accesses = 0

    def compare_edit(self, request, preview):
        self.comparisons += 1
        return super().compare_edit(request, preview)

    def _directories(self, parts):
        self.accesses += 1
        return super()._directories(parts)


def _crash_repeated(base):
    admissions = []
    patch = LocalPatchProvider(Path.cwd())
    approved = _review(patch)
    authorized = [_call("preview", approved), _repeat_preview(approved), _call("apply", approved)]

    class StopBeforeApply(TurnStore):
        def record_attempt(self, turn_id, effect_id, tool_call):
            if tool_call["type"] == "function_call":
                assert tool_call == authorized[len(admissions)] and _review(patch) == approved
            result = super().record_attempt(turn_id, effect_id, tool_call)
            if tool_call["name"] == "apply_edit":
                assert admissions == ["preview-1", "preview-2"]
                os._exit(74)
            return result

    class ReviewedPreviews(ToolRegistry):
        def dispatch(self, call):
            assert call == authorized[len(admissions)] and call["name"] == "preview_edit"
            admissions.append(call["call_id"])
            output = super().dispatch(call)
            (_check_preview if call["call_id"] == "preview-1" else _check_repeat_preview)(output, approved)
            return output

    observations = ToolObservations()
    tools = ReviewedPreviews(observe=patch_turn_observer(observations))
    register_patch_tools(tools, patch)
    with StopBeforeApply("edit.sqlite") as store:
        store.create_session("edit")
        TurnRunner(ResponsesClient(base, timeout=5), tools=tools, store=store,
                   tool_observations=observations).run("edit", "Review twice, then apply once", max_tool_rounds=3)
    raise AssertionError("missed committed apply attempt")


def _restart_repeated(base):
    patch = CountedPatch(Path.cwd())
    assert patch.readback_edit("change-1")["error"]["code"] == "operation_unknown"
    with TurnStore("edit.sqlite", read_only=True) as store:
        row, = store.recovery_page("edit", limit=1, max_effects=6, max_bytes=131072)["rows"]
        _, first, _, second, _, pending = row["effects"]
        assert row["response"] is None and row["status"] == "needs_reconciliation"
        assert [effect["status"] for effect in row["effects"]] == ["observed"] * 5 + ["unknown"]
        assert pending["result"] is None and store.messages("edit") == []
        selection = dict(session_id="edit", turn_id=row["turn_id"], turn_position=row["id"],
                         effect_id=pending["effect_id"], max_effects=6, max_bytes=131072)
        for bound in ({"max_effects": 5}, {"max_bytes": 100}):
            with TestCase().assertRaises(ValueError):
                compare_pending_edit(store, patch, preview_effect_id=first["effect_id"], **(selection | bound))
            assert patch.comparisons == patch.accesses == 0
        for count, preview in enumerate((first, second), 1):
            report = compare_pending_edit(store, patch, preview_effect_id=preview["effect_id"], **selection)
            assert (report.session_id, report.turn_id, report.turn_position) == ("edit", row["turn_id"], row["id"])
            assert (report.preview_effect_id, report.effect_id) == (preview["effect_id"], pending["effect_id"])
            assert (report.preview_call_id, report.call_id) == (f"preview-{count}", "apply-1")
            comparison = report.comparison
            assert report.operation_id == comparison["operation_id"] == "change-1"
            assert comparison["status"] == "comparison" and comparison["observed_state"] == "original"
            assert comparison["path"] == "note.txt"
            assert comparison["original_identity"] == comparison["source"]["identity"]
            assert comparison["original_identity"] == json.loads(preview["tool_call"]["arguments"])["identity"]
            assert comparison["old_revision"] == comparison["source"]["revision"] == _revision(b"red\n")
            assert comparison["new_revision"] == _revision(b"blue\n")
            assert patch.comparisons == patch.accesses == count
            assert Path("note.txt").read_bytes() == b"red\n"
            print(f"{report.operation_id}: {comparison['observed_state']}; awaiting reconciliation")
    assert patch.readback_edit("change-1")["error"]["code"] == "operation_unknown"
    observations = ToolObservations()
    tools = ToolRegistry(observe=patch_turn_observer(observations))
    register_patch_tools(tools, patch)
    with TurnStore("edit.sqlite") as store:
        for runner, failure in ((TurnRunner, TurnError), (DurableStreamingTurnRunner, DurableStreamingTurnError)):
            active = runner(ResponsesClient(base, timeout=5), store=store, tools=tools,
                            tool_observations=observations)
            with TestCase().assertRaises(failure) as stopped:
                active.run("edit", "Start another turn")
            assert stopped.exception.code == "needs_reconciliation"
        assert observations.events() == [] and store.messages("edit") == []
    command = "import sys; sys.path.insert(0, sys.argv.pop(1)); from plaino.cli import main; sys.exit(main())"
    status = subprocess.run([sys.executable, "-I", "-S", "-B", "-W", "error", "-c", command, sys.argv[1],
                             "--state-status", "--state", "edit.sqlite", "--session-id", "edit"],
                            capture_output=True, text=True, timeout=60)
    assert status.returncode == 0 and not status.stderr, status.stdout + status.stderr
    assert "needs_reconciliation" in status.stdout
    print(status.stdout.strip())


def test_installed_repeated_preview_before_pending_apply(tmp_path, installed_cli, responses_server):
    base, requests, replies = responses_server
    base = base.removesuffix("/v1") + "/edit/v1"
    note, state = tmp_path / "note.txt", tmp_path / "edit.sqlite"
    note.write_bytes(b"red\n")
    original = note.stat()
    approved = _review(LocalPatchProvider(tmp_path))
    calls = [_call("preview", approved), _repeat_preview(approved), _call("apply", approved)]
    for kind, call in zip(("preview", "repeat", "apply"), calls):
        replies.append(_response(kind, call))
    assert _run(tmp_path, installed_cli[1], "crash-repeated", base, expected=74) == ""
    before = _raw(state)
    assert len(before["effects"]) == 6 and not before["messages"]
    with TurnStore(state, read_only=True) as store:
        turn, = store.recover("edit")
        for index, (kind, call) in enumerate(zip(("preview", "repeat", "apply"), calls)):
            model, effect = turn["effects"][index * 2:index * 2 + 2]
            assert effect["tool_call"] == call
            assert model["result"]["response"] == _response(kind, call)
            assert model["tool_call"]["arguments"] | {"stream": False} == requests[index]["body"]
            if index:
                assert requests[index]["body"]["previous_response_id"] == ("resp_preview", "resp_repeat")[index - 1]
                assert requests[index]["body"]["input"] == [turn["effects"][index * 2 - 1]["result"]]
            else:
                assert "previous_response_id" not in requests[index]["body"]
                assert requests[index]["body"]["input"] == [{"role": "user", "content": "Review twice, then apply once"}]
            if index < 2:
                (_check_preview if index == 0 else _check_repeat_preview)(effect["result"], approved)
            else:
                assert effect["result"] is None
    output = _run(tmp_path, installed_cli[1], "restart-repeated", base)
    assert output.count("change-1: original; awaiting reconciliation") == 2 and "needs_reconciliation" in output
    assert _raw(state) == before
    with closing(sqlite3.connect(state.as_uri() + "?mode=ro", uri=True)) as database:
        assert database.execute("SELECT count(*) FROM effects").fetchone() == (6,)
        assert database.execute("SELECT count(*) FROM effects WHERE call_id = 'apply-1' "
                                "AND result_json IS NULL").fetchone() == (1,)
        assert database.execute("SELECT count(*) FROM effects WHERE call_id IN ('preview-1','preview-2') "
                                "AND result_json IS NOT NULL").fetchone() == (2,)
        assert database.execute("SELECT count(*) FROM messages WHERE session_id = 'edit'").fetchone() == (0,)
    assert note.read_bytes() == b"red\n" and os.path.samestat(original, note.stat())
    assert note.stat().st_mtime_ns == original.st_mtime_ns
    assert [request["path"] for request in requests] == ["/edit/v1/responses"] * 3
    print(output)


def test_repeated_preview_requires_exact_observations(tmp_path):
    note = tmp_path / "note.txt"
    note.write_bytes(b"red\n")
    original = LocalPatchProvider(tmp_path)
    approved = _review(original)
    approved["edits"].append({"start": 3, "end": 3, "expected": "", "replacement": "!"})
    plan = original.preview_edit(**approved)

    def check(arguments, result, *, name="preview_edit", mutate=None, accepted=False):
        pair = _pair(approved, plan)
        prior = dict(pair[1][1], name=name, call_id="prior", id="prior-item", arguments=arguments)
        output = dict(pair[1][2], call_id="prior", output=result)
        pair[0][2]["response"]["output"].insert(0, prior)
        pair[2][1]["arguments"]["input"].insert(0, output)
        pair.insert(1, ("prior", prior, output))
        if mutate is not None:
            mutate(pair)
        patch = CountedPatch(tmp_path)
        with TurnStore(":memory:") as store:
            _record(store, pair)
            selection = dict(session_id="edit", turn_id="turn", turn_position=2, preview_effect_id="before",
                             effect_id="pending", max_effects=5, max_bytes=65536)
            if accepted:
                report = compare_pending_edit(store, patch, **selection)
                assert report.comparison["observed_state"] == "original"
                assert patch.comparisons == patch.accesses == 1
            else:
                with TestCase().assertRaises(ValueError):
                    compare_pending_edit(store, patch, **selection)
                assert patch.comparisons == patch.accesses == 0

    check(json.dumps(approved, indent=2, sort_keys=True), json.dumps(plan, indent=2, sort_keys=True), accepted=True)
    for mutate in (lambda pair: pair[0][2]["response"]["output"].append(pair[1][1]),
                   lambda pair: pair[1][2].update(call_id="foreign"),
                   lambda pair: pair[1][2].update(status="failed"),
                   lambda pair: pair[3][1]["arguments"].update(previous_response_id="foreign"),
                   lambda pair: pair[3][1]["arguments"].update(input=[pair[2][2]])):
        check(json.dumps(approved), json.dumps(plan), mutate=mutate)
    for field, value in (("path", "other.txt"), ("identity", "other"), ("old_revision", _revision(b"other")),
                         ("new_revision", _revision(b"other")), ("edits", plan["edits"][::-1]),
                         ("text", "other"), ("requires_readback", 0), ("applied_edits", plan["edits"]),
                         ("status", "rejected"), ("operation_id", "other")):
        check(json.dumps(approved), json.dumps(plan | {field: value}))
    check(json.dumps(approved), json.dumps({key: value for key, value in plan.items() if key != "text"}))
    check(json.dumps(approved), '{"text":"blue!\\n",' + json.dumps(plan)[1:])
    check(json.dumps(approved).replace('"start": 0', '"start": false'), json.dumps(plan))
    check(json.dumps(approved), json.dumps({"error": {"code": "invalid_arguments"}}))
    for changed in (dict(approved, path="other.txt"), dict(approved, edits=approved["edits"][::-1])):
        check(json.dumps(changed), json.dumps(plan))
    check(json.dumps(approved), json.dumps(dict(status="rejected", operation_id="change-1",
          error={"code": "not_authorized"}, applied_edits=[], requires_readback=False)), name="apply_edit")


if __name__ == "__main__":
    def _audit(event, args):
        if event == "os.rename" and Path(args[1]).name == "note.txt":
            print("replace note.txt", flush=True)

    assert Path(sys.modules["plaino.edit_readback"].__file__).is_relative_to(sys.argv[1])
    sys.addaudithook(_audit)
    {"crash": _crash, "restart": _restart, "atomic": _atomic, "crash-repeated": _crash_repeated,
     "restart-repeated": _restart_repeated}[sys.argv[2]](*sys.argv[3:])
