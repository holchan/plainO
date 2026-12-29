from contextlib import closing
from copy import deepcopy
from dataclasses import FrozenInstanceError
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3

import pytest

from plaino.messages import published_tool_exchange, to_responses_input
from plaino.session import ToolObservations
from plaino.store import TurnStore
from plaino.stream_exchange import published_stream_exchange
from plaino.streaming_store import DurableStreamingTurnRunner
from plaino.tools import ToolRegistry
from test_cli import installed_cli
from test_messages import _installed_host
from test_responses import json_reply, provider, reply
from test_streaming_store import events, tool_call, tool_stream, wire


REVISION = "sha256:" + hashlib.sha256(b"3.13").hexdigest()
SELECTION = {"path": "version.txt", "revision": REVISION, "start": 0, "end": 4, "max_bytes": 4}
ARGUMENTS = json.dumps(SELECTION, separators=(", ", ": "))
CALL = tool_call("read-7", arguments=ARGUMENTS)
SCHEMA = {"type": "object", "properties": {key: {"type": "string" if type(value) is str else "integer"}
          for key, value in SELECTION.items()}, "required": list(SELECTION), "additionalProperties": False}
OUTPUT = {"type": "function_call_output", "call_id": "read-7", "output": json.dumps({
    "kind": "evidence", "source": {"path": "version.txt", "revision": REVISION, "encoding": "utf-8",
    "bytes": 4, "characters": 4}, "start": 0, "end": 4, "text": "3.13", "selected_bytes": 4}, separators=(",", ":"))}


@pytest.fixture
def published_row():
    class Script:
        def __init__(self):
            self.rounds = iter([tool_stream(CALL), events("final", "Read completed.")])

        def stream(self, request):
            yield from next(self.rounds)

    observations = ToolObservations()
    tools = ToolRegistry(observe=observations)
    tools.register("read_file", "Read pinned version", SCHEMA, lambda **arguments: "3.13")
    with TurnStore(":memory:") as store:
        store.create_session("versions")
        DurableStreamingTurnRunner(Script(), store, tools=tools, tool_observations=observations).run(
            "versions", "Read the version caf\u00e9.", instructions="Yesterday")
        return store.recovery_page("versions", limit=1, max_effects=4, max_bytes=100000)["rows"][0]


def select(row, **overrides):
    return published_stream_exchange(row, **{"session_id": "versions", "turn_id": row["turn_id"],
        "call_id": "read-7", "max_messages": 4, "max_bytes": 4096, **overrides})


def test_detached_exact_fit_and_unselected_direct_path(published_row, monkeypatch):
    row = published_row
    before = deepcopy(row)
    with pytest.raises(ValueError, match="three effects"):
        published_tool_exchange(row, session_id="versions", turn_id=row["turn_id"],
                                call_id="read-7", max_messages=4, max_bytes=4096)
    def forbidden(*args, **kwargs):
        pytest.fail("selection performed I/O")
    with monkeypatch.context() as guard:
        guard.setattr("builtins.open", forbidden)
        guard.setattr("socket.socket", forbidden)
        history = select(row)
    body = to_responses_input(history)
    size = len(json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    assert size > len(json.dumps(body, ensure_ascii=False, separators=(",", ":")))
    assert select(row, max_bytes=size) == history and row == before
    for limits in ({"max_bytes": size - 1}, {"max_messages": 3}):
        with pytest.raises(ValueError):
            select(row, **limits)
    assert [message.source_references[0].revision for message in history] == [
        row["effects"][index]["effect_id"] for index in (0, 0, 2, 3)]
    with pytest.raises(FrozenInstanceError):
        history[0].role = "assistant"
    row["request"]["request"]["input"][-1]["content"] = "Changed"
    assert to_responses_input(history) == body and body[1]["arguments"] == ARGUMENTS


@pytest.mark.parametrize("mutate", [
    lambda row: row.update(status="reconciled"),
    lambda row: row["effects"].append(deepcopy(row["effects"][0])),
    lambda row: row["effects"][2].update(status="unknown", result=None),
    lambda row: row["request"].update(context={}),
    lambda row: row["effects"][1]["tool_call"]["arguments"].update(model_effect_id="wrong"),
    lambda row: row["effects"][2]["result"]["result"].update(output="3.14"),
    lambda row: row["effects"][2]["result"]["dispatch"].update(handler_started=1),
    lambda row: row["effects"][2]["tool_call"].update(arguments=ARGUMENTS + " "),
    lambda row: row["effects"][3]["tool_call"]["arguments"].update(previous_response_id="wrong"),
    lambda row: row["effects"][0]["result"]["raw_evidence"][0]["response"].update(id="wrong"),
    lambda row: row["response"]["rounds"][0].update(round=False),
    lambda row: row["response"]["messages"][-1].update(content="Preview is not the answer"),
    lambda row: row["effects"][3]["result"]["output_events"][0]["event"]["reference"].update(origin="wrong"),
    lambda row: row["effects"][3]["result"].update(terminal_status="incomplete"),
    lambda row: row["effects"][3]["result"]["raw_evidence"].pop(),
    lambda row: row["response"]["rounds"][0]["request"]["tools"][0].update(strict=0),
    lambda row: row["effects"][3]["result"]["telemetry"].update(total_latency_seconds="unknown"),
])
def test_reject_conflicting_or_ambiguous_evidence(published_row, mutate):
    mutate(published_row)
    with pytest.raises(ValueError):
        select(published_row)


@pytest.mark.parametrize("identity", ["session_id", "turn_id", "call_id"])
def test_reject_wrong_selected_identity(published_row, identity):
    with pytest.raises(ValueError):
        select(published_row, **{identity: "wrong"})


@pytest.mark.parametrize("round_index", [0, 1], ids=["initial-call", "final-answer"])
def test_reject_persisted_completed_terminal_with_incomplete_details(tmp_path, monkeypatch, round_index, published_row):
    """Retain legacy evidence without asking current stream admission to accept it."""
    assert len(select(published_row)) == 4
    details = {"reason": "max_output_tokens"}
    observation = published_row["effects"][(0, 3)[round_index]]["result"]
    observation["raw_evidence"][-1]["response"]["incomplete_details"] = details
    for output in observation["output_events"]:
        if output["event_type"] == "response.completed" and output["event"]["raw"] is not None:
            output["event"]["raw"] = json.dumps(observation["raw_evidence"][-1],
                ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    published_row["response"]["responses"][round_index] = deepcopy(observation["raw_evidence"][-1]["response"])
    published_row["response"]["rounds"][round_index]["stream"] = deepcopy(observation)
    published_row["response"]["stream"] = deepcopy(published_row["effects"][3]["result"])
    journal = tmp_path / "incomplete.sqlite"
    with TurnStore(journal) as store:
        store.create_session("versions")
        store.begin_turn("versions", published_row["turn_id"], published_row["request"])
        for effect in published_row["effects"]:
            store.record_attempt(published_row["turn_id"], effect["effect_id"], effect["tool_call"])
            store.record_observation(published_row["turn_id"], effect["effect_id"], effect["result"])
        store.publish_turn(published_row["turn_id"], published_row["response"])
    before = journal.read_bytes()
    with TurnStore(journal, read_only=True) as store:
        row, = store.recovery_page("versions", limit=1, max_effects=4, max_bytes=100000)["rows"]
    terminal = row["effects"][(0, 3)[round_index]]["result"]["raw_evidence"][-1]["response"]
    assert row["status"] == "published" and terminal["status"] == "completed"
    assert terminal["incomplete_details"] == details
    assert row["response"]["responses"][round_index] == terminal
    assert row["response"]["rounds"][round_index]["stream"]["raw_evidence"][-1]["response"] == terminal
    assert row["response"]["stream"] == row["effects"][3]["result"]
    retained = row["effects"][(0, 3)[round_index]]["result"]
    serialized, = [output["event"]["raw"] for output in retained["output_events"]
                   if output["event_type"] == "response.completed" and output["event"]["raw"] is not None]
    assert json.loads(serialized) == retained["raw_evidence"][-1]
    detached = deepcopy(row)
    def forbidden(*args, **kwargs):
        pytest.fail("selection performed I/O")
    with monkeypatch.context() as guard:
        for boundary in ("builtins.open", "io.open", "os.open", "socket.socket", "sqlite3.connect"):
            guard.setattr(boundary, forbidden)
        with pytest.raises(ValueError):
            select(row)
    assert row == detached and journal.read_bytes() == before


def _record_stream():
    import json
    from pathlib import Path
    import sys
    from plaino.file_tools import ScopedFiles
    from plaino.responses import ResponsesClient
    from plaino.session import ToolObservations
    from plaino.store import TurnStore
    from plaino.streaming_store import DurableStreamingTurnError, DurableStreamingTurnRunner
    from plaino.tools import ToolRegistry

    schema, selection = json.load(sys.stdin)
    files = ScopedFiles(Path.cwd())
    def read_file(**arguments):
        assert arguments == selection
        with Path("reads").open("a", encoding="utf-8") as receipt:
            receipt.write("read-7\n")
        return files.read_file(**arguments)
    observations = ToolObservations()
    tools = ToolRegistry(observe=observations)
    tools.register("read_file", "Read pinned version", schema, read_file)
    with TurnStore(sys.argv[2]) as store:
        store.create_session("versions")
        store.append_user_message("versions", "Earlier prompt")
        runner = DurableStreamingTurnRunner(ResponsesClient(sys.argv[1], timeout=5), store,
                                           tools=tools, tool_observations=observations)
        try:
            result = runner.run("versions", "Read the version.", model="original",
                                instructions="Yesterday", max_tool_rounds=1)
            assert result.publication["messages"][-1]["content"] == "Read completed."
        except DurableStreamingTurnError as error:
            assert sys.argv[3] == "drop" and error.code == "stream_unknown"
        row, = store.recovery_page("versions", limit=1, max_effects=5, max_bytes=100000)["rows"]
        print(row["turn_id"])


def _ask_stream():
    from pathlib import Path
    import sys
    from plaino.messages import Message, TextPart, to_responses_input
    from plaino.providers import ProviderCapabilities, ResponsesProvider
    from plaino.responses import ResponsesClient
    from plaino.session import TurnError, TurnRunner
    from plaino.store import TurnStore
    from plaino.stream_exchange import published_stream_exchange
    from plaino.streaming_store import DurableStreamingTurnRunner

    accesses = []
    def observe(event, args):
        if event == "open" and isinstance(args[0], str) and Path(args[0]).name == "version.txt":
            raise AssertionError("old file must not be reread")
        if event == "socket.connect":
            accesses.append(event)
    sys.addaudithook(observe)
    client = ResponsesClient(sys.argv[1], timeout=5)
    with TurnStore(sys.argv[2], read_only=True) as store:
        pending = store.unobserved_page(limit=4, max_metadata_bytes=16384)
        assert pending["exhausted"]
        page = store.recovery_page("versions", limit=1, max_effects=5, max_bytes=100000)
        assert page["exhausted"]
        row, = page["rows"]
        if sys.argv[4] == "drop":
            recovered, = DurableStreamingTurnRunner(client, store).recover("versions")
            assert recovered["status"] == "needs_reconciliation" and row["response"] is None
            unknown = {effect["effect_id"] for effect in row["effects"] if effect["status"] == "unknown"}
            assert len(unknown) == 2 and unknown == {row["effects"][index]["effect_id"] for index in (1, 3)}
            assert len(pending["rows"]) == 2 and not store.messages("versions")[1:]
        else:
            assert not pending["rows"]
    try:
        history = published_stream_exchange(row, session_id="versions", turn_id=sys.argv[3],
                                            call_id="read-7", max_messages=4, max_bytes=4096)
    except ValueError:
        assert sys.argv[4] == "drop"
        with TurnStore(sys.argv[2]) as store:
            try:
                TurnRunner(client, store=store).run("versions", "Try again")
            except TurnError as error:
                assert error.code == "needs_reconciliation"
            else:
                raise AssertionError("direct reentry was not fenced")
        assert not accesses
        print("needs_reconciliation", sorted(unknown), row["effects"][2]["result"]["result"]["output"])
        return
    assert sys.argv[4] != "drop" and not accesses
    endpoint = ResponsesProvider(client, capabilities=ProviderCapabilities(
        message_roles=frozenset({"user", "assistant"}), instructions=True, function_calls=True))
    question = Message("user", (TextPart("Which revision and version were recorded?"),))
    response = endpoint.create({"model": "fresh", "instructions": "Today",
                                "input": to_responses_input((*history, question))})
    assert accesses == ["socket.connect"]
    print(response["output"][0]["content"][0]["text"])


def _exercise_installed(installed_cli, tmp_path, drop):
    _, target = installed_cli
    (tmp_path / ".state").mkdir()
    name = "atdd-stream-withheld.sqlite" if drop else "atdd-stream-transfer.sqlite"
    journal = tmp_path / ".state" / name
    version = tmp_path / "version.txt"
    version.write_bytes(b"3.13")
    final = events("final", "Read completed.")
    final[-1]["response"]["previous_response_id"] = "tool-response"
    rounds = iter([tool_stream(CALL), final[:1] if drop else final])
    def respond(handler):
        reply(handler, wire(next(rounds)), media_type="text/event-stream")
    answer = "The recorded version was 3.13. Revision " + REVISION
    fresh = {"id": "fresh-1", "status": "completed", "output": [{"type": "message", "role": "assistant",
             "content": [{"type": "output_text", "text": answer}]}]}
    with provider(respond) as (old, source_posts), provider(json_reply(fresh)) as (new, fresh_posts):
        mode = "drop" if drop else "complete"
        turn = _installed_host(target, tmp_path, _record_stream, old + "/source/v1", str(journal), mode,
                               data=[SCHEMA, SELECTION])
        assert len(source_posts) == 2 and not fresh_posts
        assert [(post["method"], post["path"]) for post in source_posts] == [("POST", "/source/v1/responses")] * 2
        definition = {"type": "function", "name": "read_file", "description": "Read pinned version",
                      "parameters": SCHEMA, "strict": False}
        proposal = {"model": "original", "stream": True, "instructions": "Yesterday", "tools": [definition],
            "input": [{"role": "user", "content": "Earlier prompt"}, {"role": "user", "content": "Read the version."}]}
        continuation = {**proposal, "previous_response_id": "tool-response", "input": [OUTPUT]}
        assert [json.loads(post["body"]) for post in source_posts] == [proposal, continuation]
        before = journal.read_bytes()
        version.write_bytes(b"3.14")
        returned = _installed_host(target, tmp_path, _ask_stream, new + "/fresh/v1", str(journal), turn, mode)
    assert len(fresh_posts) == (0 if drop else 1)
    if not drop:
        assert returned == answer
        assert (fresh_posts[0]["method"], fresh_posts[0]["path"]) == ("POST", "/fresh/v1/responses")
        assert json.loads(fresh_posts[0]["body"]) == {"model": "fresh", "instructions": "Today", "stream": False,
            "input": [{"role": "user", "content": [{"type": "input_text", "text": "Read the version."}]},
                {"type": "function_call", "name": "read_file", "call_id": "read-7", "arguments": ARGUMENTS},
                OUTPUT, {"role": "assistant", "content": [{"type": "input_text", "text": "Read completed."}]},
                {"role": "user", "content": [{"type": "input_text", "text": "Which revision and version were recorded?"}]}]}
    else:
        assert "needs_reconciliation" in returned and OUTPUT["output"] in returned
    with closing(sqlite3.connect(journal.as_uri() + "?mode=ro", uri=True)) as database:
        saved, = database.execute("SELECT session_id, turn_id, request_json, response_json FROM turns")
        assert saved[:2] == ("versions", turn) and json.loads(saved[2])["request"] == proposal
        assert (saved[3] is None) == drop
        effects = database.execute("SELECT call_id, tool_call_json, result_json, effect_id FROM effects ORDER BY rowid").fetchall()
        assert [effect[0] for effect in effects[:4]] == [turn + ":model:0", turn + ":publication", "read-7", turn + ":model:1"]
        assert json.loads(effects[2][1]) == CALL and json.loads(effects[2][2])["result"] == OUTPUT
        assert len(effects) == (5 if drop else 4)
        assert [effect[2] is None for effect in effects[:4]] == [False, drop, False, drop]
        assert json.loads(effects[1][1])["arguments"] == {"model_effect_id": effects[0][3]}
        assert database.execute("SELECT count(*) FROM events WHERE kind='published'").fetchone()[0] == (0 if drop else 1)
        if drop:
            assert all(effects[index][3] in returned for index in (1, 3))
            assert database.execute("SELECT count(*) FROM messages").fetchone()[0] == 1
            diagnostic = json.loads(effects[4][1])
            assert diagnostic["type"] == "stream_evidence"
            assert diagnostic["arguments"]["model_effect_id"] == effects[3][3]
            assert diagnostic["arguments"]["observation"]["raw_evidence"] == final[:1]
            assert json.loads(effects[4][2]) == {"type": "stream_evidence_recorded"}
        else:
            assert json.loads(saved[3])["messages"][-1] == {"role": "assistant", "content": "Read completed."}
    assert (tmp_path / "reads").read_text(encoding="utf-8") == "read-7\n"
    assert version.read_bytes() == b"3.14" and journal.read_bytes() == before
    export = Path(__file__).resolve().parents[1] / ".state" / name
    export.parent.mkdir(exist_ok=True)
    shutil.copyfile(journal, export)
    assert export.read_bytes() == before
    print(returned)


def test_installed_transfer_published_stream_read(installed_cli, tmp_path):
    _exercise_installed(installed_cli, tmp_path, False)


def test_installed_withhold_interrupted_stream_exchange(installed_cli, tmp_path):
    _exercise_installed(installed_cli, tmp_path, True)
