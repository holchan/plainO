"""Exercise both SSE shapes through an installed Python host and loopback HTTP."""

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

if __name__ != "__main__":
    from test_cli import installed_cli
    from test_streaming_store import provider


def _check_decoder():
    from unittest import TestCase

    from plaino.cancellation import CancellationRequested, CancellationToken
    from plaino.streaming import SSEStreamTooLargeError, iter_sse

    raises = TestCase().assertRaises

    class Unavailable:
        def __iter__(self):
            raise AssertionError("acquired reader before validation")

    for invalid in (None, 0, 1, "true"):
        with raises(TypeError):
            iter_sse(Unavailable(), event_type_from_name=invalid)
    with raises(TypeError):
        iter_sse(Unavailable(), True)

    prefix = (b": comment\r\nevent: heartbeat\r\n\r\n"
              b'data: {"type":"json-only"}\r\n\r\n'
              b'event: future.\xc3\xa9\r\ndata: {"nested":{"type":null},\r\n'
              b'data: "values":[false,3,"\xe2\x98\x83"]}\r\n\r\n')
    expected = [{"type": "json-only"}, {"type": "future.\u00e9", "nested": {"type": None},
                                       "values": [False, 3, "\u2603"]}]
    split = [bytes([byte]) for byte in prefix]
    assert list(iter_sse(split, event_type_from_name=True, max_stream_bytes=len(prefix))) == expected
    short = iter_sse(split, event_type_from_name=True, max_stream_bytes=len(prefix) - 1)
    assert next(short) == expected[0]
    with raises(SSEStreamTooLargeError):
        next(short)

    matching = b'data: {"type":" exact "}\nevent:  exact \n\n'
    done = b'data: [DONE]\n\n'
    assert list(iter_sse([matching + done + b'\xff'], event_type_from_name=True)) == [{"type": " exact "}]
    assert list(iter_sse([b'event: response.completed\n' + done], event_type_from_name=True)) == []
    conflict = b'event: private-name\ndata: {"type":"private-type"}\n\n'
    assert list(iter_sse([conflict])) == [{"type": "private-type"}]
    for malformed in (
        b'event: heartbeat\n\ndata: {}\n\n',
        b'event: private\nevent: other\ndata: {"type":"other"}\n\n',
        b'event: \t\ndata: {"type":"private"}\n\n',
        b'event: private\nevent: private\ndata: {}\n\n',
        b'event: private\ndata: {"type":null}\n\n',
        b'event: private\ndata: {"type":" "}\n\n',
        b'data: {"type":"private","type":"private"}\n\n',
    ):
        with raises(ValueError) as failure:
            next(iter_sse([malformed], event_type_from_name=True))
        assert "private" not in str(failure.exception)

    closed = []

    def chunks():
        try:
            yield matching + conflict
            raise AssertionError("pulled past conflict")
        finally:
            closed.append(True)

    for action in ("conflict", "close", "cancel"):
        token = CancellationToken()
        events = iter_sse(chunks(), event_type_from_name=True, close_chunks=True, cancellation=token)
        assert next(events) == {"type": " exact "} and not closed
        if action == "conflict":
            with raises(ValueError) as failure:
                next(events)
            assert "private" not in str(failure.exception)
        elif action == "cancel":
            token.request()
            with raises(CancellationRequested):
                next(events)
        else:
            events.close()
        assert closed == [True]
        closed.clear()


def _run_host():
    from contextlib import closing
    from http.client import HTTPConnection
    import json
    from pathlib import Path
    import sys
    from unittest import TestCase
    from urllib.parse import urlsplit

    target, base = sys.argv[1:]
    sys.path.insert(0, target)
    import plaino.streaming
    from plaino.file_tools import ScopedFiles
    from plaino.grant_store import GrantStore
    from plaino.responses import ResponsesClient
    from plaino.session import ToolObservations
    from plaino.store import TurnStore
    from plaino.streaming import iter_sse
    from plaino.streaming_store import DurableStreamingTurnError, DurableStreamingTurnRunner
    from plaino.tool_permissions import grant_permission
    from plaino.world_tools import GrantSelection, WorldTool, WorldTools

    assert Path(plaino.streaming.__file__).resolve().is_relative_to(Path(target).resolve())
    _check_decoder()

    class NamedClient:
        def __init__(self, endpoint):
            self.url = urlsplit(endpoint)

        def stream(self, payload):
            with closing(HTTPConnection(self.url.netloc, timeout=5)) as connection:
                connection.request("POST", self.url.path + "/responses", json.dumps(payload),
                                   {"Content-Type": "application/json", "Accept": "text/event-stream"})
                with connection.getresponse() as response:
                    assert response.status == 200 and response.getheader("Content-Type") == "text/event-stream"
                    chunks = iter(lambda: response.read1(17), b"")
                    yield from iter_sse(chunks, event_type_from_name=True, max_stream_bytes=65536)

    root = Path.cwd() / "workspace"
    root.mkdir()
    (root / "version.txt").write_bytes(b"3.14")
    files = ScopedFiles(root)
    revision = files.inspect_file("version.txt")["source"]["revision"]
    selection = dict(path="version.txt", revision=revision, start=0, end=4, max_bytes=4)
    properties = {key: {"type": "integer" if isinstance(value, int) else "string"}
                  for key, value in selection.items()}
    schema = {"type": "object", "properties": properties, "required": list(properties),
              "additionalProperties": False}
    prompt = "Read version.txt"
    instructions = "Use Python 3.14"

    def run(session, client):
        journal = Path(session + ".sqlite")
        grant_path = Path(session + "-grants.sqlite")
        entered = []

        def read(**values):
            entered.append(values)
            return files.read_file(**values)

        tool = WorldTool("read_file", "Read a pinned range", schema, "read", str(root),
                         lambda **values: None, read)

        def compose(store, grants):
            observations = ToolObservations()
            tools = WorldTools(session_id=session, store=store, grants=grants, tools=[tool],
                               select_grant=lambda call: GrantSelection("approved", 1),
                               observations=observations, clock=lambda: 110)
            return tools, DurableStreamingTurnRunner(client, store, tools=tools, tool_observations=observations)

        with TurnStore(journal) as store:
            store.create_session(session)
            grants = GrantStore(grant_path)
            tools, runner = compose(store, grants)
            permission = grant_permission(tools.proposal("read_file", selection), source="user",
                                          user_event_id="approval", grant_id="approved", one_use=True,
                                          now=100, expires_at=200)
            original = grants.create(permission)
            with tools.bind_stream(runner):
                if session == "conflict":
                    with TestCase().assertRaises(DurableStreamingTurnError) as failure:
                        runner.run(session, prompt, model="fixture", instructions=instructions)
                    assert failure.exception.code == "stream_unknown"
                    assert failure.exception.stream_result.error == "malformed_event"
                else:
                    result = runner.run(session, prompt, model="fixture", instructions=instructions)

        with TurnStore(journal) as reopened:
            grants = GrantStore(grant_path, read_only=True)
            tools, runner = compose(reopened, grants)
            turn, = runner.recover(session)
            receipts = grants.list_receipts(session, max_receipts=2, max_bytes=65536)
            effects = turn["effects"]
            if session == "conflict":
                assert turn["status"] == "needs_reconciliation" and turn["response"] is None
                assert not reopened.messages(session) and not receipts and not entered
                assert grants.get("approved") == original
                assert not {"function_call", "world_admission"} & {item["tool_call"]["type"] for item in effects}
                model, = [item for item in effects if item["tool_call"]["type"] == "model_request"]
                assert model["status"] == "unknown"
                evidence, = [item for item in effects if item["tool_call"]["type"] == "stream_evidence"]
                observation = evidence["tool_call"]["arguments"]["observation"]
                assert observation["terminal_status"] is None
                assert observation["raw_evidence"] == [{"type": "response.created", "response": {
                    "id": "resp_read", "status": "in_progress", "output": []}}]
                before = reopened.events(session)
                with tools.bind_stream(runner), TestCase().assertRaises(DurableStreamingTurnError) as failure:
                    runner.run(session, prompt, model="fixture", instructions=instructions)
                assert failure.exception.code == "needs_reconciliation"
                assert reopened.events(session) == before and not entered
                assert grants.get("approved") == original
                assert not grants.list_receipts(session, max_receipts=2, max_bytes=65536)
                print("conflict: fenced, no read or receipt")
                return

            assert turn["status"] == "published" and entered == [selection]
            receipt, = receipts
            attempt, = [item for item in effects if item["tool_call"]["type"] == "function_call"]
            assert receipt.attempt_id == attempt["effect_id"] and receipt.call_id == "read-1"
            assert receipt.revision == 2 and receipt.grant.consumed_at == 110
            assert grants.get("approved").grant == receipt.grant
            record, = reopened.messages(session)
            messages = json.loads(record["content"])["messages"]
            assert messages == result.publication["messages"] == [
                {"role": "user", "content": prompt}, {"role": "assistant", "content": "Version 3.14"}]
            print(session, messages[-1]["content"], "(1 read, 1 receipt)")

    run("typed", ResponsesClient(base + "/typed/v1", timeout=5))
    run("named", NamedClient(base + "/named/v1"))
    run("conflict", NamedClient(base + "/conflict/v1"))


def test_named_sse_installed_tool_turn(installed_cli, tmp_path):
    root = Path(__file__).resolve().parents[1]
    _, target = installed_cli
    assert not tmp_path.resolve().is_relative_to(root) and not target.resolve().is_relative_to(root)
    revision = "sha256:" + hashlib.sha256(b"3.14").hexdigest()
    selection = dict(path="version.txt", revision=revision, start=0, end=4, max_bytes=4)
    call = {"id": "item-1", "type": "function_call", "status": "completed", "call_id": "read-1",
            "name": "read_file", "arguments": json.dumps(selection)}
    answer = {"id": "msg-1", "type": "message", "status": "completed", "role": "assistant",
              "content": [{"type": "output_text", "text": "Version 3.14"}]}
    paths = []

    def respond(handler, request):
        path = handler.path
        paths.append(path)
        identity, item = ("resp_read", call) if paths.count(path) == 1 else ("resp_answer", answer)
        frames = []
        for status, kind, output in (
            ("in_progress", "response.created", []), ("completed", "response.completed", [item]),
        ):
            data = {"response": {"id": identity, "status": status, "output": output}}
            if path == "/typed/v1/responses":
                data["type"] = kind
            else:
                frames.append(f"event: {kind}\r\n")
                if path == "/conflict/v1/responses" and output:
                    data["type"] = "response.failed"
            frames.append(f"data: {json.dumps(data)}\r\n\r\n")
        body = ("".join(frames) + "data: [DONE]\r\n\r\n").encode()
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.send_header("Content-Length", str(len(body)))
        handler.send_header("Connection", "close")
        handler.end_headers()
        handler.wfile.write(body)

    host = tmp_path / "host.py"
    shutil.copyfile(__file__, host)
    with provider(respond=respond) as (base, requests):
        process = subprocess.run([sys.executable, "-I", "-S", "-B", "-W", "error", host, target, base],
                                 cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert process.returncode == 0, process.stdout + process.stderr
    assert not process.stderr, process.stderr
    assert paths == ["/typed/v1/responses"] * 2 + ["/named/v1/responses"] * 2 + ["/conflict/v1/responses"]
    initial, continuation = requests[:2]
    assert requests[2:] == [initial, continuation, initial]
    assert initial["input"] == [{"role": "user", "content": "Read version.txt"}]
    assert "previous_response_id" not in initial and initial["stream"] is True
    assert initial["instructions"] == continuation["instructions"] == "Use Python 3.14"
    assert continuation["previous_response_id"] == "resp_read" and continuation["stream"] is True
    result, = continuation["input"]
    assert result["type"] == "function_call_output" and result["call_id"] == "read-1"
    assert json.loads(result["output"]) == {
        "kind": "evidence", "source": {"path": "version.txt", "revision": revision,
                                      "encoding": "utf-8", "bytes": 4, "characters": 4},
        "start": 0, "end": 4, "text": "3.14", "selected_bytes": 4,
    }
    journal = root / ".state" / "atdd-named.sqlite"
    journal.parent.mkdir(exist_ok=True)
    shutil.copyfile(tmp_path / "named.sqlite", journal)
    print(process.stdout, end="")


if __name__ == "__main__":
    _run_host()
