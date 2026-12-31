"""Prove the registry-to-runner settlement boundary with real edits and journals."""

from copy import deepcopy
import inspect
import json
import subprocess
import sys

import pytest

from plaino.patch_tools import LocalPatchProvider, patch_turn_observer, patch_world_tool, register_patch_tools
from plaino.responses import ResponsesClient
from plaino.session import ToolObservations, TurnError, TurnRunner
from plaino.store import TurnStore
from plaino.streaming_store import DurableStreamingTurnError, DurableStreamingTurnRunner
from plaino.tools import ToolRegistry
from test_cli import completed, installed_cli, provider as responses_server, sse_reply, sse_wire, stream_events


def reviewed_substitute():
    provider = SubstitutePatch()
    request = json.loads(edit_call({"identity": "opaque:file", "revision": "opaque:r1"})["arguments"])
    preview = {"status": "preview", "operation_id": request["operation_id"], "path": request["path"],
               "identity": request["identity"], "old_revision": request["revision"],
               "new_revision": "opaque:r2", "edits": deepcopy(request["edits"]),
               "applied_edits": [], "requires_readback": False, "text": "blue\n"}

    def current_preview(**arguments):
        provider.calls.append("preview")
        assert arguments == request
        arguments["edits"].clear()
        return deepcopy(preview)

    provider.preview_edit = current_preview
    return provider, request, preview


def test_patch_world_definition_captures_review_without_provider_access():
    provider, request, preview = reviewed_substitute()
    original = deepcopy(request)
    definition = patch_world_tool(provider, binding="chosen-root-v1", request=request, preview=preview)
    registry = ToolRegistry()
    register_patch_tools(registry, provider)
    assert registry.specifications()[2] == dict(
        type="function", name=definition.name, description=definition.description,
        parameters=definition.parameters, strict=False)
    assert (definition.name, definition.effect, definition.binding) == ("apply_edit", "write", "chosen-root-v1")
    assert provider.calls == []
    definition.preflight(**request)
    definition.preflight(**request)
    provider.preview_edit = lambda **arguments: deepcopy(retained_preview)
    retained_preview = deepcopy(preview)
    request["edits"][0]["expected"] = "different"
    preview["new_revision"] = "changed-after-review"
    definition.preflight(**original)
    native = definition.execute(**original)
    call = edit_call({"identity": "opaque:file", "revision": "opaque:r1"})
    result = {"type": "function_call_output", "call_id": call["call_id"], "output": json.dumps(native)}
    assert definition.settled(call, result) is True
    assert provider.calls == ["preview", "preview", "apply"]
    for change in ({"new_revision": "opaque:unexpected"}, {"requires_readback": True},
                   {"operation_id": "other"}, {"status": "unknown"}):
        assert definition.settled(call, dict(result, output=json.dumps(dict(native, **change)))) is False
    rejected = {"status": "rejected", "operation_id": original["operation_id"],
                "applied_edits": [], "requires_readback": False, "error": {"code": "stale_revision"}}
    assert definition.settled(call, dict(result, output=json.dumps(rejected))) is True


@pytest.mark.parametrize("text, sizes, expected", [
    ("blue\n", {"characters": 4, "bytes": 4}, False),
    ("blue\n", {"characters": 5, "bytes": 6}, False),
    ("blue\n", {"characters": 5, "bytes": 5}, True),
    ("blue\r\n\u00e9", {"characters": 6}, False),
    ("blue\r\n\u00e9", {"bytes": 7}, False),
    ("blue\r\n\u00e9", {"bytes": 8}, True),
    ("blue\r\n\u00e9", {"characters": 7}, True),
    ("", {"bytes": 1}, False),
    ("", {"characters": 0, "bytes": 0}, True),
    (None, {"characters": 5, "bytes": 6}, True),
])
def test_reviewed_sizes_use_only_captured_whole_text(text, sizes, expected):
    provider, request, preview = reviewed_substitute()
    if text is None:
        del preview["text"]
    else:
        preview["text"] = text
    if text == "":
        request["edits"][0]["replacement"] = preview["edits"][0]["replacement"] = ""
    definition = patch_world_tool(provider, binding="root-v1", request=request, preview=preview)
    preview["text"] = "blue"
    call = edit_call(request, request["edits"])
    native = definition.execute(**request)
    native["observed_source"] = {"revision": "opaque:r2", **sizes}
    result = dict(type="function_call_output", call_id=call["call_id"], output=json.dumps(native))
    assert definition.settled(call, result) is expected
    assert provider.calls == ["apply"]


@pytest.mark.parametrize("change", [
    {"operation_id": "other"}, {"path": "other.txt"}, {"identity": "other"}, {"revision": "other"},
    {"edits": [{"start": 0, "end": 3, "expected": "tan", "replacement": "blue"}]},
    {"edits": [{"start": False, "end": 3, "expected": "red", "replacement": "blue"}]},
    {"extra": "not reviewed"},
])
def test_patch_world_refuses_different_arguments_before_provider(change):
    from plaino.world_tools import WorldPreconditionError

    provider, request, preview = reviewed_substitute()
    definition = patch_world_tool(provider, binding="root-v1", request=request, preview=preview)
    for operation in (definition.preflight, definition.execute):
        with pytest.raises(WorldPreconditionError, match="^unreviewed_patch$"):
            operation(**dict(request, **change))
    assert provider.calls == []


@pytest.mark.parametrize("change", [
    {"status": "rejected"}, {"operation_id": "other"}, {"path": "other.txt"},
    {"identity": "other"}, {"old_revision": "other"}, {"new_revision": ""},
    {"requires_readback": 0}, {"applied_edits": [{}]}, {"edits": []}, {"text": "wrong"},
    {"error": {"code": "source_changed"}},
])
def test_patch_world_rejects_unrelated_review_without_io(change):
    provider, request, preview = reviewed_substitute()
    with pytest.raises(ValueError, match="invalid reviewed patch"):
        patch_world_tool(provider, binding="root-v1", request=request, preview=dict(preview, **change))
    assert provider.calls == []


@pytest.mark.parametrize("change", [
    {"identity": " "}, {"path": "../outside.txt"},
    {"edits": [{"start": True, "end": 3, "expected": "red", "replacement": "blue"}]},
    {"edits": [{"start": 0, "end": 3, "expected": "red", "replacement": "blue"}] * 2},
])
def test_patch_world_rejects_invalid_reviewed_request_without_io(change):
    provider, request, preview = reviewed_substitute()
    request.update(change)
    preview.update({key: value for key, value in change.items() if key in preview})
    with pytest.raises(ValueError, match="invalid reviewed patch"):
        patch_world_tool(provider, binding="root-v1", request=request, preview=preview)
    assert provider.calls == []


def test_patch_world_rechecks_substituted_preview_without_publication():
    from plaino.world_tools import WorldPreconditionError

    provider, request, preview = reviewed_substitute()
    definition = patch_world_tool(provider, binding="root-v1", request=request, preview=preview)
    provider.preview_edit = lambda **arguments: dict(preview, new_revision="opaque:contradiction")
    with pytest.raises(WorldPreconditionError, match="^stale_patch_preview$"):
        definition.preflight(**request)
    assert provider.calls == []


def installed_granted_patch_probe():
    from contextlib import closing
    import hashlib
    import json
    from pathlib import Path
    import sqlite3
    import sys

    base, target, mode, wire_call = sys.argv[1:]
    sys.path.insert(0, target)
    import plaino.patch_tools
    from plaino.grant_store import GrantStore
    from plaino.patch_tools import LocalPatchProvider, patch_world_tool
    from plaino.responses import ResponsesClient
    from plaino.search_tools import ScopedSearch
    from plaino.session import ToolObservations, TurnError, TurnRunner
    from plaino.store import TurnStore
    from plaino.streaming_store import DurableStreamingTurnError, DurableStreamingTurnRunner
    from plaino.tool_permissions import PermissionGrant
    from plaino.world_tools import GrantSelection, WorldTools

    assert Path(plaino.patch_tools.__file__).is_relative_to(target)
    root = Path.cwd()
    note = root / "version.txt"
    unrelated = root / "unrelated.bin"
    original_unrelated = unrelated.read_bytes()
    state = root / ".state"
    state.mkdir()
    turn_path = state / ("atdd-edit-lost.sqlite" if mode == "lost" else "edit.sqlite")
    grant_path = state / "atdd-edit-grants.sqlite"
    replacements, entries, previews, selections = [], [], [], []
    call = json.loads(wire_call)
    approved = json.loads(call["arguments"])
    search = ScopedSearch(root).search_text(
        "3.13", max_files=2, max_bytes=16, max_results=1, include=["version.txt"])
    assert search["files_considered"] == 2 and search["bytes_read"] == 5 and search["issues"] == []
    hit, = search["results"]
    assert (hit["source"]["path"], hit["start"], hit["end"], hit["text"]) == ("version.txt", 0, 4, "3.13")

    class CountedPatch(LocalPatchProvider):
        def preview_edit(self, **arguments):
            previews.append(arguments)
            return super().preview_edit(**arguments)

        def apply_edit(self, **arguments):
            entries.append(arguments)
            if mode == "native-refusal":
                note.write_bytes(b"9.99\n")
            result = super().apply_edit(**arguments)
            if mode == "mismatch":
                result["new_revision"] = "opaque:contradictory"
                result["observed_source"]["revision"] = result["new_revision"]
            return result

        def _replace(self, directory, stage, target):
            assert target == "version.txt" and not replacements
            with closing(sqlite3.connect(grant_path)) as database:
                assert database.execute(
                    "SELECT grant_id,call_id FROM plaino_grant_receipts").fetchall() == [("edit-once", "patch-1")]
            super()._replace(directory, stage, target)
            replacements.append(target)
            if mode == "lost":
                raise OSError("lost acknowledgement just after real replacement")

    class ClaimRace(GrantStore):
        def claim(self, *arguments, **options):
            result = super().claim(*arguments, **options)
            if mode == "after-claim" and result.allowed:
                note.write_bytes(b"9.99\n")
            return result

    provider = CountedPatch(root)
    source = provider.inspect_edit_file(hit["source"]["path"])["source"]
    assert source["revision"] == hit["source"]["revision"] == approved["revision"]
    assert source["identity"] == approved["identity"]
    assert approved == dict(operation_id="change-1", path="version.txt", identity=source["identity"],
                            revision=source["revision"], edits=[dict(start=0, end=4, expected="3.13", replacement="3.14")])
    preview = provider.preview_edit(**approved)
    projected = "sha256:" + hashlib.sha256(b"3.14\n").hexdigest()
    assert preview["text"] == "3.14\n" and preview["new_revision"] == projected
    definition = patch_world_tool(provider, binding="reviewed-root-v1:" + str(root), request=approved, preview=preview)
    assert len(previews) == 1 and not entries and not replacements and note.read_bytes() == b"3.13\n"

    def select(current):
        assert current == call
        selections.append(current["call_id"])
        return GrantSelection("edit-once", 1)

    def compose(store, grants, definition):
        observations = ToolObservations()
        tools = WorldTools(session_id="chat", store=store, grants=grants, tools=[definition],
                           select_grant=select, observations=observations, clock=lambda: 110)
        assert [item["name"] for item in tools.specifications()] == ["apply_edit"]
        runner = DurableStreamingTurnRunner(ResponsesClient(base, timeout=5), store=store,
                                           tools=tools, tool_observations=observations)
        return tools, runner, observations

    unknown = mode in ("lost", "mismatch")
    grants = ClaimRace(grant_path)
    with TurnStore(turn_path) as store:
        store.create_session("chat")
        tools, runner, observations = compose(store, grants, definition)
        proposal = tools.proposal("apply_edit", approved)
        grants.create(PermissionGrant("edit-once", proposal, "user", "reviewed-edit", 100, 200))
        if mode == "before-claim":
            note.write_bytes(b"9.99\n")
        with tools.bind_stream(runner):
            try:
                outcome = runner.run("chat", "Apply only this separately reviewed version update", max_tool_rounds=1)
            except DurableStreamingTurnError as error:
                assert unknown and error.code == "needs_reconciliation", error
            else:
                assert not unknown
                print(outcome.publication["messages"][-1]["content"])
        attempted, terminal = observations.events()
        assert attempted["call"] == terminal["call"] == {
            key: call[key] for key in ("call_id", "name", "arguments")}
        native_output = terminal["result"]
        native = json.loads(native_output["output"])
        saved, = store.recover("chat")
        edit, = [effect for effect in saved["effects"] if effect["call_id"] == "patch-1"]
        assert edit["tool_call"] == call
        receipt = grants.get_receipt(edit["effect_id"], "patch-1")
        spent = mode != "before-claim"
        assert (receipt is not None) is spent
        assert selections == (["patch-1"] if spent else [])
        assert (grants.get("edit-once").grant.consumed_at is not None) is spent
        if spent:
            assert receipt.grant.grant_id == "edit-once" and receipt.attempt_id == edit["effect_id"]
        if mode in ("before-claim", "after-claim"):
            assert native["error"]["code"] == "stale_patch_preview" and not entries and not replacements
        elif mode == "native-refusal":
            assert native["status"] == "rejected" and native["error"]["code"] == "stale_revision"
            assert len(entries) == 1 and not replacements
        else:
            assert len(entries) == len(replacements) == 1
        assert len(previews) == (2 if mode == "before-claim" else 3)
        if unknown:
            assert saved["status"] == "needs_reconciliation" and saved["response"] is None
            assert edit["status"] == "unknown" and edit["result"] is None and store.messages("chat") == []
            diagnostic, = [effect for effect in saved["effects"] if effect["tool_call"]["type"] == "dispatch_observation"]
            assert diagnostic["tool_call"]["arguments"]["effect_id"] == edit["effect_id"]
            assert diagnostic["result"]["result"] == native_output
            assert terminal["phase"] == "failed"
            assert terminal["registry_observation"]["phase"] == "completed"
            if mode == "lost":
                assert native["status"] == "unknown" and native["requires_readback"] is True
                assert native["error"]["code"] == "publication_unknown"
            else:
                assert native["status"] == "applied" and native["new_revision"] != projected
        else:
            assert saved["status"] == "published" and edit["status"] == "observed"
            assert terminal["phase"] == "completed"
            if mode == "ok":
                assert native["status"] == "applied" and native["new_revision"] == projected
                assert native["applied_edits"] == approved["edits"]
                assert outcome.publication["messages"][-1] == {"role": "assistant", "content": "Version changed to 3.14."}
    expected_bytes = b"3.14\n" if mode in ("ok", "lost", "mismatch") else b"9.99\n"
    assert note.read_bytes() == expected_bytes and unrelated.read_bytes() == original_unrelated
    with closing(sqlite3.connect(turn_path)) as database:
        assert database.execute("SELECT count(*) FROM events WHERE kind='published'").fetchone() == (int(not unknown),)
    if unknown:
        fresh = LocalPatchProvider(root)
        fresh_grants = GrantStore(grant_path)
        fresh_definition = patch_world_tool(fresh, binding=definition.binding, request=approved, preview=preview)
        with TurnStore(turn_path) as store:
            assert store.recover("chat") == [saved]
            tools, runner, observations = compose(store, fresh_grants, fresh_definition)
            assert fresh.compare_edit(approved, preview)["observed_state"] == "expected"
            for active in (runner, TurnRunner(ResponsesClient(base, timeout=5), store=store,
                                              tools=tools, tool_observations=observations)):
                with tools.bind_stream(runner):
                    try:
                        active.run("chat", "Do not replay this uncertain edit", max_tool_rounds=1)
                    except (TurnError, DurableStreamingTurnError) as error:
                        assert error.code == "needs_reconciliation"
                    else:
                        raise AssertionError("unknown replacement allowed continuation")
            assert observations.events() == [] and store.recover("chat") == [saved]
        with closing(sqlite3.connect(turn_path)) as database:
            assert database.execute("SELECT count(*) FROM effects WHERE json_extract(tool_call_json,'$.name')='apply_edit' AND result_json IS NULL").fetchone() == (1,)
            assert database.execute("SELECT count(*) FROM events WHERE kind='published'").fetchone() == (0,)
        assert note.read_bytes() == b"3.14\n" and len(replacements) == 1
    with closing(sqlite3.connect(grant_path)) as database:
        count, = database.execute("SELECT count(*) FROM plaino_grant_receipts WHERE grant_id='edit-once' AND call_id='patch-1'").fetchone()
        assert count == int(spent)
    print(f"{mode}: replacements={len(replacements)} receipts={count} unresolved={int(unknown)}")
    print(json.dumps(native_output))


def test_installed_granted_reviewed_patch_turn(tmp_path, installed_cli, responses_server):
    from pathlib import Path
    import shutil

    _, target = installed_cli
    base, requests, replies = responses_server
    for mode in ("ok", "lost", "before-claim", "after-claim", "native-refusal", "mismatch"):
        root = tmp_path / mode
        root.mkdir()
        (root / "version.txt").write_bytes(b"3.13\n")
        (root / "unrelated.bin").write_bytes(b"untouched\x00\xff\r\n")
        source = LocalPatchProvider(root).inspect_edit_file("version.txt")["source"]
        approved = dict(operation_id="change-1", path="version.txt", identity=source["identity"],
                        revision=source["revision"], edits=[dict(start=0, end=4, expected="3.13", replacement="3.14")])
        call = dict(type="function_call", id="patch-item", status="completed", name="apply_edit",
                    call_id="patch-1", arguments=json.dumps(approved))
        created, terminal = stream_events()
        created["response"]["id"] = terminal["response"]["id"] = "edit-offer"
        terminal["response"]["output"] = [call]
        replies.append(sse_reply(sse_wire([created, terminal])))
        unknown = mode in ("lost", "mismatch")
        if not unknown:
            successor = stream_events("Version changed to 3.14." if mode == "ok" else "Edit refused.")
            successor[0]["response"]["id"] = successor[-1]["response"]["id"] = "edit-answer"
            replies.append(sse_reply(sse_wire(successor)))
        url = base.removesuffix("/v1") + f"/edit-{mode}/v1"
        start = len(requests)
        probe = inspect.getsource(installed_granted_patch_probe) + "\ninstalled_granted_patch_probe()"
        run = subprocess.run([sys.executable, "-I", "-S", "-B", "-W", "error", "-c", probe,
                              url, str(target), mode, json.dumps(call)], cwd=root,
                             capture_output=True, text=True, encoding="utf-8", timeout=45)
        print(run.stdout, end="")
        assert run.returncode == 0, run.stdout + run.stderr
        assert run.stderr == ""
        observed = requests[start:]
        assert len(observed) == (1 if unknown else 2) and not replies
        assert all(request["path"] == f"/edit-{mode}/v1/responses" for request in observed)
        assert observed[0]["body"]["stream"] is True and "previous_response_id" not in observed[0]["body"]
        assert [tool["name"] for tool in observed[0]["body"]["tools"]] == ["apply_edit"]
        if not unknown:
            assert observed[1]["body"]["previous_response_id"] == "edit-offer"
            assert observed[1]["body"]["input"] == [json.loads(run.stdout.splitlines()[-1])]
        if mode == "lost":
            retained = Path(__file__).resolve().parents[1] / ".state"
            retained.mkdir(exist_ok=True)
            for name in ("atdd-edit-lost.sqlite", "atdd-edit-grants.sqlite"):
                shutil.copyfile(root / ".state" / name, retained / name)


def edit_call(source, edits=None):
    return {
        "type": "function_call", "id": "edit-item", "status": "completed",
        "name": "apply_edit", "call_id": "edit-1", "arguments": json.dumps({
            "operation_id": "change-1", "path": "note.txt", "identity": source["identity"],
            "revision": source["revision"],
            "edits": edits if edits is not None else [
                {"start": 0, "end": 3, "expected": "red", "replacement": "blue"}],
        }),
    }


def queue_edit(replies, call, *, stream):
    created, terminal = stream_events()
    terminal["response"]["output"] = [call]
    replies.append(sse_reply(sse_wire([created, terminal])) if stream else terminal["response"])


def installed_size_probe():
    from contextlib import closing, nullcontext
    from copy import deepcopy
    from dataclasses import replace
    import hashlib
    import json
    from pathlib import Path
    import sqlite3
    import sys

    target, origin, mode, wire_call = sys.argv[1:]
    sys.path.insert(0, target)
    import plaino.patch_tools
    from plaino.cli import main
    from plaino.grant_store import GrantStore
    from plaino.patch_tools import LocalPatchProvider, patch_world_tool
    from plaino.responses import ResponsesClient
    from plaino.search_tools import ScopedSearch
    from plaino.session import ToolObservations, TurnError, TurnRunner, prepare_conversation_history
    from plaino.store import TurnStore
    from plaino.streaming_store import DurableStreamingTurnError, DurableStreamingTurnRunner
    from plaino.tool_permissions import PermissionGrant
    from plaino.world_tools import GrantSelection, WorldTools

    assert Path(plaino.patch_tools.__file__).is_relative_to(target)
    stream = mode == "stream"
    root = Path.cwd() / "project"
    note = root / "note.txt"
    turn_path = Path(f"atdd-patch-size-{mode}.sqlite")
    grant_path = Path(f"atdd-patch-size-{mode}-grants.sqlite")
    expected = b"blue\n" if stream else b"blue\r\n\xc3\xa9"
    call = json.loads(wire_call)
    request = json.loads(call["arguments"])
    prior = []
    with TurnStore(turn_path) as store:
        store.create_session("chat")
        if mode == "direct":
            seed = TurnRunner(ResponsesClient(origin + "/size-seed/v1", timeout=5), store=store)
            seed.run("chat", "Remember the color.")
            prior = [{"role": "user", "content": "Remember the color."},
                     {"role": "assistant", "content": "The color is red."}]

    entries, replacements, receipts, claims = [], [], [], []

    class CountedPatch(LocalPatchProvider):
        def _replace(self, directory, stage, target):
            super()._replace(directory, stage, target)
            replacements.append(target)

        def apply_edit(self, **arguments):
            entries.append(arguments)
            result = super().apply_edit(**arguments)
            observed = result["observed_source"]
            assert (observed["characters"], observed["bytes"]) == ((5, 5) if stream else (7, 8))
            if stream:
                observed.pop("bytes")
                observed["characters"] = 4
            elif mode == "direct":
                observed.pop("characters")
                observed["bytes"] = 7
            receipts.append(deepcopy(result))
            return result

    class CountedGrants(GrantStore):
        def claim(self, *args, **kwargs):
            claims.append((kwargs["attempt_id"], kwargs["call_id"]))
            return super().claim(*args, **kwargs)

    provider = CountedPatch(root)
    search = ScopedSearch(root).search_text("red", max_files=1, max_bytes=16, max_results=1)
    hit, = search["results"]
    assert not search["issues"] and (hit["start"], hit["end"], hit["text"]) == (0, 3, "red")
    source = provider.inspect_edit_file(hit["source"]["path"])["source"]
    assert source["revision"] == hit["source"]["revision"] == request["revision"]
    assert request == dict(operation_id="change-1", path="note.txt", identity=source["identity"],
                           revision=source["revision"], edits=[dict(start=0, end=3, expected="red", replacement="blue")])
    preview = provider.preview_edit(**request)
    projected = "sha256:" + hashlib.sha256(expected).hexdigest()
    assert preview["text"].encode() == expected and preview["new_revision"] == projected
    prompt = "Apply the reviewed color change."

    def compose(store, grants, provider):
        definition = patch_world_tool(provider, binding="reviewed:" + str(root), request=request, preview=preview)
        observations = ToolObservations()
        tools = WorldTools(session_id="chat", store=store, grants=grants, tools=[definition],
                           select_grant=lambda current: GrantSelection("edit-once", 1),
                           observations=observations, clock=lambda: 110)
        client = ResponsesClient(origin + f"/size-{mode}/v1", timeout=5)
        runner_type = DurableStreamingTurnRunner if stream else TurnRunner
        runner = runner_type(client, store=store, tools=tools, tool_observations=observations)
        return tools, runner, observations

    def submit(tools, runner, text, *, blocked):
        with tools.bind_stream(runner) if stream else nullcontext():
            try:
                outcome = runner.run("chat", text, max_tool_rounds=1)
            except (TurnError, DurableStreamingTurnError) as error:
                assert blocked and error.code == "needs_reconciliation", error
            else:
                assert not blocked, outcome
                print(outcome.messages[-1]["content"])

    with TurnStore(turn_path) as store:
        assert prepare_conversation_history(store.messages("chat")) == prior
        grants = CountedGrants(grant_path)
        tools, runner, observations = compose(store, grants, provider)
        grant = PermissionGrant("edit-once", tools.proposal("apply_edit", request), "user", "review", 100, 200)
        grants.create(grant)
        submit(tools, runner, prompt, blocked=mode != "match")
        attempted, terminal = observations.events()
        assert attempted["call"] == terminal["call"] == {key: call[key] for key in ("name", "arguments", "call_id")}
        native, = receipts
        assert native["status"] == "applied" and native["operation_id"] == "change-1"
        assert native["edits"] == native["applied_edits"] == request["edits"]
        assert native["old_revision"] == request["revision"]
        assert native["new_revision"] == native["observed_source"]["revision"] == projected
        result = terminal["result"]
        assert result["type"] == "function_call_output" and result["call_id"] == "edit-1"
        assert json.loads(result["output"]) == native

    with TurnStore(turn_path) as store:
        grants = CountedGrants(grant_path)
        turns = store.recover("chat")
        saved = turns[-1]
        edit, = [item for item in saved["effects"] if item["tool_call"]["type"] == "function_call"]
        assert edit["call_id"] == "edit-1"
        assert edit["tool_call"] == call
        receipt = grants.get_receipt(edit["effect_id"], "edit-1")
        assert receipt.grant == grants.get("edit-once").grant == replace(grant, consumed_at=110)
        assert (receipt.attempt_id, receipt.call_id) == (edit["effect_id"], "edit-1")
        admission, = [item for item in saved["effects"] if item["tool_call"]["type"] == "world_admission"]
        evidence = admission["result"]["evidence"]
        assert evidence["effect_id"] == edit["effect_id"] and evidence["arguments"] == request
        assert evidence["claim"]["grant"]["grant_id"] == "edit-once"
        history = prepare_conversation_history(store.messages("chat"))
        if mode == "match":
            assert len(turns) == 1 and saved["status"] == "published"
            assert edit["status"] == "observed" and edit["result"] == result
            assert history == [{"role": "user", "content": prompt},
                               {"role": "assistant", "content": "Changed red to blue."}]
            print(json.dumps(result))
        else:
            assert history == prior
            assert [turn["status"] for turn in turns[:-1]] == (["published"] if prior else [])
            assert saved["status"] == "needs_reconciliation" and saved["response"] is None
            assert edit["status"] == "unknown" and edit["result"] is None
            diagnostic, = [item for item in saved["effects"] if item["tool_call"]["type"] == "dispatch_observation"]
            assert diagnostic["tool_call"]["arguments"]["effect_id"] == edit["effect_id"]
            retained = diagnostic["result"]["dispatch"] if stream else diagnostic["result"]
            assert retained == terminal and terminal["phase"] == "failed" and terminal["handler_started"] is True
            completed = terminal["registry_observation"]
            assert completed["phase"] == "completed" and completed["result"] == result
            assert terminal == dict(completed, phase="failed", registry_observation=completed)
            fresh = CountedPatch(root)
            assert fresh.compare_edit(request, preview)["observed_state"] == "expected"
            tools, runner, observations = compose(store, grants, fresh)
            submit(tools, runner, "Retry and verify this change.", blocked=True)
            assert not observations.events() and store.recover("chat") == turns
    assert entries == [request] and replacements == ["note.txt"] and note.read_bytes() == expected
    assert claims == [(edit["effect_id"], "edit-1")]
    with closing(sqlite3.connect(grant_path)) as database:
        assert database.execute("SELECT grant_id,call_id FROM plaino_grant_receipts").fetchall() == [
            ("edit-once", "edit-1")]
    if mode != "match":
        assert main(["--state", str(turn_path), "--state-status"] + (["--durable-stream"] if stream else [])) == 0


def run_installed_size_case(tmp_path, installed_cli, responses_server, mode):
    from pathlib import Path
    import shutil

    _, target = installed_cli
    base, requests, replies = responses_server
    root = tmp_path / "project"
    root.mkdir()
    stream = mode == "stream"
    (root / "note.txt").write_bytes(b"red\n" if stream else b"red\r\n\xc3\xa9")
    call = edit_call(LocalPatchProvider(root).inspect_edit_file("note.txt")["source"])
    if mode == "direct":
        replies.append(completed("The color is red.", response_id="seed"))
    queue_edit(replies, call, stream=stream)
    if mode == "match":
        replies.append(completed("Changed red to blue.", response_id="answer"))
    probe = inspect.getsource(installed_size_probe) + "\ninstalled_size_probe()"
    run = subprocess.run([sys.executable, "-I", "-S", "-B", "-W", "error", "-c", probe,
                          str(target), base.removesuffix("/v1"), mode, json.dumps(call)],
                         cwd=tmp_path, capture_output=True, encoding="utf-8", timeout=45)
    print(run.stdout, end="")
    assert run.returncode == 0, run.stdout + run.stderr
    assert run.stderr == "" and not replies
    if mode == "direct":
        assert requests.pop(0)["path"] == "/size-seed/v1/responses"
        assert requests[0]["body"]["input"][:-1] == [
            {"role": "user", "content": "Remember the color."},
            {"role": "assistant", "content": "The color is red."}]
    assert [item["path"] for item in requests] == [f"/size-{mode}/v1/responses"] * (2 if mode == "match" else 1)
    first = requests[0]["body"]
    assert first.get("stream", False) is stream and [tool["name"] for tool in first["tools"]] == ["apply_edit"]
    if mode == "match":
        answer, output = run.stdout.splitlines()
        assert answer == "Changed red to blue."
        assert requests[1]["body"]["previous_response_id"] == "resp_fixture"
        assert requests[1]["body"]["input"] == [json.loads(output)]
    else:
        status = json.loads(run.stdout)["turns"][-1]
        assert status["status"] == "needs_reconciliation"
        assert [item["status"] for item in status["effects"] if item["call_id"] == "edit-1"] == ["unknown"]
    retained = Path(__file__).resolve().parents[1] / ".state"
    retained.mkdir(exist_ok=True)
    for suffix in (".sqlite", "-grants.sqlite"):
        name = f"atdd-patch-size-{mode}{suffix}"
        shutil.copyfile(tmp_path / name, retained / name)


def test_installed_streamed_patch_conflicts_with_reviewed_characters(tmp_path, installed_cli, responses_server):
    run_installed_size_case(tmp_path, installed_cli, responses_server, "stream")


def test_installed_reopened_patch_conflicts_with_reviewed_utf8_bytes(tmp_path, installed_cli, responses_server):
    run_installed_size_case(tmp_path, installed_cli, responses_server, "direct")


def test_installed_matching_reviewed_patch_sizes_continue(tmp_path, installed_cli, responses_server):
    run_installed_size_case(tmp_path, installed_cli, responses_server, "match")


class SubstitutePatch:
    def __init__(self):
        self.calls = []
        self.fault = None

    def inspect_edit_file(self, path):
        raise AssertionError("inspection was not requested")

    def preview_edit(self, operation_id, path, identity, revision, edits):
        self.calls.append("preview")
        return {"status": "unknown"}

    def apply_edit(self, operation_id, path, identity, revision, edits):
        self.calls.append("apply")
        native = {"status": "applied", "operation_id": operation_id, "old_revision": revision,
                  "new_revision": "opaque:r2", "applied_edits": edits, "requires_readback": False,
                  "audit": {"provider": "substitute"}}
        if self.fault == "raise":
            raise OSError("retained registry failure")
        return self.fault(native) if self.fault else native

    def readback_edit(self, operation_id):
        raise AssertionError("readback was not requested")


def test_observer_preserves_other_events_and_raw_dispatch():
    observations = ToolObservations()
    original = []
    observe = patch_turn_observer(observations)

    def capture(event):
        original.append(deepcopy(event))
        observe(event)
        assert event == original[-1]

    registry = ToolRegistry(observe=capture)
    patch = SubstitutePatch()
    register_patch_tools(registry, patch)
    raw_registry = ToolRegistry()
    register_patch_tools(raw_registry, patch)
    assert registry.specifications() == raw_registry.specifications()
    assert patch.calls == observations.events() == original == []

    call = edit_call({"identity": "opaque:file", "revision": "opaque:r1"})
    registry.dispatch(dict(call, call_id="invalid", arguments="{}"))
    registry.dispatch(dict(call, call_id="preview", name="preview_edit"))
    registry.dispatch(call)
    patch.fault = "raise"
    registry.dispatch(dict(call, call_id="exception"))
    patch.fault = lambda native: dict(native, status="unknown", requires_readback=True, applied_edits=None)
    unknown_call = dict(call, call_id="unknown")
    outcome = registry.dispatch(unknown_call)
    assert raw_registry.dispatch(unknown_call) == outcome
    assert patch.calls == ["preview", "apply", "apply", "apply", "apply"]
    events = observations.events()
    assert events[:-1] == original[:-1]
    assert [event["phase"] for event in events[::2]] == ["attempted"] * 5
    assert [(event["phase"], event["handler_started"]) for event in events[1::2]] == [
        ("failed", False), ("completed", True), ("completed", True), ("failed", True), ("failed", True),
    ]
    assert events[-1] == dict(original[-1], phase="failed", registry_observation=original[-1])
    assert events[-1]["result"] == outcome


@pytest.mark.parametrize("change", [
    {"operation_id": "different"}, {"old_revision": "opaque:other"}, {"path": "other.txt"},
    {"identity": "other"}, {"edits": []}, {"applied_edits": []},
    {"applied_edits": [{"start": 0, "end": 3, "expected": "red", "replacement": "green"}]},
    {"applied_edits": [{"start": False, "end": 3, "expected": "red", "replacement": "blue"}]},
    {"observed_source": {"path": "other.txt", "revision": "opaque:r2"}},
    {"observed_source": {"revision": "opaque:other"}}, {"observed_revision": "opaque:other"},
    {"new_revision": "opaque:r1"},
    {"observed_source": {"revision": "opaque:r2", "characters": 3}},
    {"observed_source": {"revision": "opaque:r2", "bytes": 3}},
    {"observed_source": {"revision": "opaque:r2", "characters": 5, "bytes": 4}},
    {"observed_source": {"revision": "opaque:r2", "characters": 4, "bytes": 5}},
    {"observed_source": {"revision": "opaque:r2", "characters": 4.0}},
    {"observed_source": {"revision": "opaque:r2", "encoding": False}},
    {"observed_source": {"revision": "opaque:r2", "identity": " "}},
    {"new_revision": None}, {"error": {"code": "publication_unknown"}},
    {"status": "unknown"}, {"requires_readback": 0},
    {"status": "rejected", "applied_edits": [], "error": {"code": "stale_revision"},
     "requires_readback": True},
    {"status": "rejected", "error": {"code": "stale_revision"}},
])
def test_substitute_patch_mismatches_retain_exact_native_result(change):
    patch, observations = SubstitutePatch(), ToolObservations()
    patch.fault = lambda native: dict(native, **change)
    registry = ToolRegistry(observe=patch_turn_observer(observations))
    register_patch_tools(registry, patch)
    result = registry.dispatch(edit_call({"identity": "opaque:file", "revision": "opaque:r1"}))
    attempted, terminal = observations.events()
    assert terminal == {"phase": "failed", "handler_started": True, "call": attempted["call"],
                        "result": result, "registry_observation": {"phase": "completed",
                            "handler_started": True, "call": attempted["call"], "result": result}}
    native = json.loads(result["output"])
    assert native["audit"] == {"provider": "substitute"}
    assert {key: native[key] for key in change} == change


@pytest.mark.parametrize("change", [{"call_id": "unrelated"}, {"output": "{"}, {"output": "null"}])
def test_observer_rejects_uncorrelated_or_malformed_completed_event(change):
    original = []
    registry = ToolRegistry(observe=original.append)
    register_patch_tools(registry, SubstitutePatch())
    registry.dispatch(edit_call({"identity": "opaque:file", "revision": "opaque:r1"}))
    event = dict(original[-1], result=dict(original[-1]["result"], **change))
    observations = ToolObservations()
    patch_turn_observer(observations)(event)
    assert observations.events() == [dict(event, phase="failed", registry_observation=event)]


@pytest.mark.parametrize("replacement, phase", [
    ("\u00e9", "completed"), ("ee", "failed"), ("e", "failed"), ("\u00e4", "failed"),
])
def test_unchanged_opaque_revision_checks_net_change_across_edits(replacement, phase):
    call = edit_call({"identity": "opaque:file", "revision": "opaque:r1"}, [
        {"start": 0, "end": 1, "expected": "\u00e9", "replacement": ""},
        {"start": 1, "end": 1, "expected": "", "replacement": replacement},
    ])
    patch, observations = SubstitutePatch(), ToolObservations()
    patch.fault = lambda native: dict(native, new_revision="opaque:r1")
    registry = ToolRegistry(observe=patch_turn_observer(observations))
    register_patch_tools(registry, patch)
    registry.dispatch(call)
    assert observations.events()[-1]["phase"] == phase


@pytest.mark.parametrize("characters, byte_count, phase", [
    (5, 8, "completed"), (4, 8, "failed"), (5, 7, "failed"), (6, 12, "completed"),
])
def test_observed_sizes_include_untouched_gaps_and_utf8_replacements(characters, byte_count, phase):
    call = edit_call({"identity": "opaque:file", "revision": "opaque:r1"}, [
        {"start": 5, "end": 6, "expected": "z", "replacement": "\U0001f7e6"},
        {"start": 1, "end": 3, "expected": "xy", "replacement": "a"},
    ])
    patch, observations = SubstitutePatch(), ToolObservations()
    patch.fault = lambda native: dict(native, observed_source={
        "revision": "opaque:r2", "characters": characters, "bytes": byte_count,
        "identity": "opaque:new-file", "encoding": "UTF-8",
    })
    registry = ToolRegistry(observe=patch_turn_observer(observations))
    register_patch_tools(registry, patch)
    registry.dispatch(call)
    assert observations.events()[-1]["phase"] == phase


def installed_edit_probe():
    from contextlib import closing
    import json
    from pathlib import Path
    import sqlite3
    import sys

    target, base, mode, wire_call = sys.argv[1:]
    sys.path.insert(0, target)
    import plaino.patch_tools
    from plaino.patch_tools import LocalPatchProvider, patch_turn_observer, register_patch_tools
    from plaino.responses import ResponsesClient
    from plaino.session import ToolObservations, TurnError, TurnRunner
    from plaino.store import TurnStore
    from plaino.streaming_store import DurableStreamingTurnError, DurableStreamingTurnRunner
    from plaino.tools import ToolRegistry

    assert Path(plaino.patch_tools.__file__).is_relative_to(target)
    root = Path.cwd()
    state, note = root / "edit.sqlite", root / "note.txt"
    client = ResponsesClient(base, timeout=5)
    replacements, admissions = [], []

    class LostAcknowledgement(LocalPatchProvider):
        def _replace(self, directory, stage, target):
            assert target == "note.txt" and admissions == ["edit-1"] and not replacements
            super()._replace(directory, stage, target)
            replacements.append(target)
            raise OSError("lost acknowledgement after real replacement")

    patch = LostAcknowledgement(root)
    source = patch.inspect_edit_file("note.txt")["source"]
    approved = {"operation_id": "change-1", "path": "note.txt", "identity": source["identity"],
                "revision": source["revision"],
                "edits": [{"start": 0, "end": 3, "expected": "red", "replacement": "blue"}]}
    preview = patch.preview_edit(**approved)
    assert preview["text"] == "blue\n" and note.read_bytes() == b"red\n"

    class ApprovedRegistry(ToolRegistry):
        def dispatch(self, call):
            assert (call["name"], call["call_id"]) == ("apply_edit", "edit-1") and not admissions
            assert call["arguments"] == json.dumps(approved)
            assert patch.inspect_edit_file(approved["path"])["source"] == source
            admissions.append(call["call_id"])
            outcome = super().dispatch(call)
            returned.append(outcome)
            return outcome

    def runner(kind, store, registry, observations):
        return kind(client, store=store, tools=registry, tool_observations=observations)

    def blocked(active, prompt):
        try:
            active.run("chat", prompt, max_tool_rounds=1)
        except (TurnError, DurableStreamingTurnError) as error:
            assert error.code == "needs_reconciliation", error
        else:
            raise AssertionError("unsettled edit allowed a turn")

    returned = []
    observations = ToolObservations()
    registry = ApprovedRegistry(observe=patch_turn_observer(observations))
    register_patch_tools(registry, patch)
    assert len(registry.specifications()) == 4 and not observations.events()
    assert not replacements and not admissions and note.read_bytes() == b"red\n"
    kind = DurableStreamingTurnRunner if mode == "stream" else TurnRunner
    with TurnStore(state) as store:
        store.create_session("chat")
        blocked(runner(kind, store, registry, observations), "Change red to blue once")
    outcome, = returned
    native = json.loads(outcome["output"])
    assert native["status"] == "unknown" and native["error"]["code"] == "publication_unknown"
    assert native["operation_id"] == approved["operation_id"] and native["applied_edits"] is None
    assert native["requires_readback"] is True and note.read_bytes() == b"blue\n"
    attempted, failed = observations.events()
    assert attempted["phase"] == "attempted" and failed["call"] == attempted["call"]
    assert failed["phase"] == "failed" and failed["handler_started"] is True and failed["result"] == outcome
    assert failed["registry_observation"] == {
        "phase": "completed", "handler_started": True, "call": attempted["call"], "result": outcome,
    }

    with TurnStore(state) as store:
        saved, = store.recover("chat")
        assert saved["status"] == "needs_reconciliation" and saved["response"] is None
        assert store.messages("chat") == []
        unknown = {effect["call_id"] for effect in saved["effects"] if effect["status"] == "unknown"}
        assert unknown == ({"edit-1", saved["turn_id"] + ":publication"} if mode == "stream" else {"edit-1"})
        if mode == "stream":
            publication, = [item for item in saved["effects"] if item["tool_call"]["type"] == "stream_publication"]
            assert publication["result"] is None and publication["status"] == "unknown"
        edit, = [effect for effect in saved["effects"] if effect["call_id"] == "edit-1"]
        assert edit["tool_call"] == json.loads(wire_call) and edit["result"] is None
        diagnosis, = [effect for effect in saved["effects"] if effect["tool_call"]["type"] == "dispatch_observation"]
        assert diagnosis["tool_call"]["arguments"]["effect_id"] == edit["effect_id"]
        fact = diagnosis["result"]
        assert (fact["dispatch"] if mode == "stream" else fact) == failed
        if mode == "stream":
            assert fact["result"] == outcome

        fresh = LocalPatchProvider(root)
        bridge = ToolObservations()
        registry = ToolRegistry(observe=patch_turn_observer(bridge))
        register_patch_tools(registry, fresh)
        direct = runner(TurnRunner, store, registry, bridge)
        streamed = runner(DurableStreamingTurnRunner, store, registry, bridge)
        blocked(direct, "Try a new direct turn")
        blocked(streamed, "Try a new streamed turn")
        comparison = fresh.compare_edit(json.loads(edit["tool_call"]["arguments"]), preview)
        assert comparison["observed_state"] == "expected" and comparison["operation_id"] == native["operation_id"]
        assert comparison["source"]["revision"] == preview["new_revision"]
        blocked(direct, "Direct turn after comparison")
        blocked(streamed, "Streamed turn after comparison")
        assert bridge.events() == [] and store.recover("chat") == [saved]

    with closing(sqlite3.connect(state)) as database:
        assert database.execute("SELECT response_json FROM turns").fetchall() == [(None,)]
        assert database.execute("SELECT * FROM messages").fetchall() == []
        assert database.execute(
            "SELECT count(*) FROM effects WHERE call_id='edit-1' AND result_json IS NULL").fetchone() == (1,)
        assert not database.execute("SELECT 1 FROM events WHERE kind='published'").fetchall()
    assert replacements == ["note.txt"] and admissions == ["edit-1"] and note.read_bytes() == b"blue\n"
    print(json.dumps({"outcome": native["status"], "replacements": len(replacements)}))


def exercise_installed_edit(tmp_path, installed_cli, responses_server, mode):
    _, target = installed_cli
    base, requests, replies = responses_server
    base = base.removesuffix("/v1") + "/edit/v1"
    note = tmp_path / "note.txt"
    note.write_bytes(b"red\n")
    source = LocalPatchProvider(tmp_path).inspect_edit_file("note.txt")["source"]
    call = edit_call(source)
    queue_edit(replies, call, stream=mode == "stream")
    probe = inspect.getsource(installed_edit_probe) + "\ninstalled_edit_probe()"
    run = subprocess.run([sys.executable, "-I", "-S", "-B", "-W", "error", "-c", probe,
                          str(target), base, mode, json.dumps(call)], cwd=tmp_path,
                         capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert run.returncode == 0 and not run.stderr, (run.stdout, run.stderr)
    result = json.loads(run.stdout)
    assert result == {"outcome": "unknown", "replacements": 1}
    assert note.read_bytes() == b"blue\n"
    request, = requests
    assert request["path"] == "/edit/v1/responses"
    assert request["body"]["input"] == [{"role": "user", "content": "Change red to blue once"}]
    assert request["body"].get("stream", False) is (mode == "stream")
    assert "previous_response_id" not in request["body"]
    print(f"edit-1 outcome={result['outcome']} replacements={result['replacements']} continuations={len(requests) - 1}")


def test_returned_patch_unknown_stops_stream_after_reopen(tmp_path, installed_cli, responses_server):
    exercise_installed_edit(tmp_path, installed_cli, responses_server, "stream")


def test_returned_patch_unknown_stops_direct_turn_after_reopen(tmp_path, installed_cli, responses_server):
    exercise_installed_edit(tmp_path, installed_cli, responses_server, "direct")


def edit_turn(responses_server, stream, call, patch, store):
    base, requests, replies = responses_server
    queue_edit(replies, call, stream=stream)
    successor = stream_events("Edit result received")
    successor[0]["response"]["id"] = successor[-1]["response"]["id"] = "edit-result"
    replies.append(sse_reply(sse_wire(successor)) if stream else successor[-1]["response"])
    observations = ToolObservations()
    registry = ToolRegistry(observe=patch_turn_observer(observations))
    register_patch_tools(registry, patch)
    kind = DurableStreamingTurnRunner if stream else TurnRunner
    store.create_session("chat")
    runner = kind(ResponsesClient(base, timeout=5), store=store, tools=registry, tool_observations=observations)
    return runner, observations, requests


def move_across_gap(removed, inserted, start=0):
    end = start + len(removed)
    return [{"start": start, "end": end, "expected": removed, "replacement": ""},
            {"start": end + 1, "end": end + 1, "expected": "", "replacement": inserted}]


@pytest.mark.parametrize("stream", [False, True], ids=["direct", "stream"])
@pytest.mark.parametrize("original, edits, corruption", [
    ("red\n", None, None), ("red\n", None, {"bytes": 0, "characters": 0}),
    ("ax\n", move_across_gap("a", "b"), None),
    ("ax-by\n", move_across_gap("a", "b") + move_across_gap("b", "a", 3), None),
    ("\u00e9x", move_across_gap("\u00e9", "\u00e9"), None),
    ("red\n", None, {"encoding": "utf-16"}), ("red\n", None, {"identity": []}),
])
def test_impossible_application_stays_unknown_after_reopen(
        tmp_path, responses_server, stream, original, edits, corruption):
    note, state = tmp_path / "note.txt", tmp_path / "edit.sqlite"
    note.write_bytes(original.encode())
    local = LocalPatchProvider(tmp_path)
    source = local.inspect_edit_file("note.txt")["source"]
    call = edit_call(source, edits)
    request = json.loads(call["arguments"])
    preview = local.preview_edit(**request)
    patch = SubstitutePatch()
    replace = corruption is not None
    receipt = {}

    def contradict(native):
        if replace:
            receipt.update(local.apply_edit(**request))
            receipt["observed_source"].update(corruption)
        else:
            receipt.update(native, new_revision=source["revision"], observed_source=source)
        return receipt

    patch.fault = contradict
    with TurnStore(state) as store:
        runner, observations, requests = edit_turn(responses_server, stream, call, patch, store)
        with pytest.raises(DurableStreamingTurnError if stream else TurnError) as error:
            runner.run("chat", "Apply the inspected edit", max_tool_rounds=1)
        assert error.value.code == "needs_reconciliation"
    with TurnStore(state) as store:
        saved, = store.recover("chat")
        assert saved["status"] == "needs_reconciliation" and saved["response"] is None
        assert store.messages("chat") == []
        edit, = [item for item in saved["effects"] if item["call_id"] == "edit-1"]
        assert edit["status"] == "unknown" and edit["result"] is None
        diagnosis, = [item for item in saved["effects"] if item["tool_call"]["type"] == "dispatch_observation"]
        assert diagnosis["tool_call"]["arguments"]["effect_id"] == edit["effect_id"]
        terminal = diagnosis["result"]["dispatch"] if stream else diagnosis["result"]
        assert terminal == observations.events()[-1] and terminal["phase"] == "failed"
        assert terminal["registry_observation"]["phase"] == "completed"
        assert json.loads(terminal["result"]["output"]) == receipt and receipt["status"] == "applied"
        comparison = LocalPatchProvider(tmp_path).compare_edit(request, preview)
        assert comparison["observed_state"] == ("expected" if replace else "original")
        assert store.recover("chat") == [saved]
    assert note.read_bytes() == (b"blue\n" if replace else original.encode())
    assert len(requests) == 1 and patch.calls == ["apply"]


@pytest.mark.parametrize("stream", [False, True], ids=["direct", "stream"])
@pytest.mark.parametrize("case, original, edits", [
    ("applied", b"red\n", None), ("stale", b"red\n", None),
    ("noop", b"red\n", [{"start": 0, "end": 3, "expected": "red", "replacement": "red"}]),
    ("noop", b"aa\n", move_across_gap("a", "a")), ("noop", b"aba\n", move_across_gap("ab", "ba")),
])
def test_settled_local_patch_continues_once(tmp_path, responses_server, stream, case, original, edits):
    note = tmp_path / "note.txt"
    note.write_bytes(original)
    patch = LocalPatchProvider(tmp_path)
    call = edit_call(patch.inspect_edit_file("note.txt")["source"], edits)
    stale = case == "stale"
    if stale:
        note.write_bytes(b"tan\n")
    before = note.stat()
    with TurnStore(tmp_path / "control.sqlite") as store:
        runner, observations, requests = edit_turn(responses_server, stream, call, patch, store)
        runner.run("chat", "Apply the inspected edit", max_tool_rounds=1)
        saved, = store.recover("chat")
        assert saved["status"] == "published" and saved["response"] is not None
        effect, = [effect for effect in saved["effects"] if effect["call_id"] == "edit-1"]
        assert effect["status"] == "observed"
    first, second = requests
    attempted, terminal = observations.events()
    assert attempted["phase"] == "attempted" and terminal["phase"] == "completed"
    assert second["body"]["input"] == [terminal["result"]]
    assert second["body"]["previous_response_id"] == "resp_fixture"
    assert "previous_response_id" not in first["body"]
    native = json.loads(terminal["result"]["output"])
    assert note.read_bytes() == {"stale": b"tan\n", "applied": b"blue\n", "noop": original}[case]
    if stale:
        assert native["status"] == "rejected" and native["error"]["code"] == "stale_revision"
        assert native["applied_edits"] == [] and native["requires_readback"] is False
        assert note.stat().st_ino == before.st_ino and note.stat().st_mtime_ns == before.st_mtime_ns
        assert {file.name for file in tmp_path.iterdir()} == {"note.txt", "control.sqlite"}
    else:
        assert native["status"] == "applied" and native["applied_edits"] == json.loads(call["arguments"])["edits"]
        assert native["observed_source"]["revision"] == native["new_revision"]
        assert (native["old_revision"] == native["new_revision"]) is (case == "noop")
