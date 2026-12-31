"""A wheel-only host, real HTTP framing and independent SQLite readback."""

from contextlib import closing
from copy import deepcopy
from dataclasses import asdict
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import inspect
import json
import sqlite3
import subprocess
import sys
from threading import Thread

import pytest

from plaino.answer_continuation import AnswerContinuation
from plaino.providers import ProviderCapabilities, ResponsesProvider, SnapshotLimits
from plaino.read_continuation import measure_read_continuation
from plaino.responses import ResponsesClient
from test_cli import installed_cli
from test_streaming_store import events, tool_call, tool_stream, wire


def _host():
    from copy import deepcopy
    from dataclasses import asdict
    import json
    from pathlib import Path
    import sys
    from plaino import read_continuation
    from plaino.answer_continuation import AnswerContinuation
    from plaino.authority import Authority, adopt, propose
    from plaino.cancellation import CancellationToken
    from plaino.context import Passage, Record, Source
    from plaino.conversation_context import ConversationBinding, prepare_conversation_context
    from plaino.file_tools import ScopedFiles
    from plaino.grant_store import GrantStore
    from plaino.providers import ProviderCapabilities
    from plaino.responses import ResponsesClient
    from plaino.session import ToolObservations, TurnError, TurnRunner
    from plaino.store import TurnStore
    from plaino.streaming_store import DurableStreamingTurnError, DurableStreamingTurnRunner
    from plaino.streaming_turn import NumberedStreamingTurnLimits
    from plaino.tool_permissions import authorize, grant_permission
    from plaino.world_tools import GrantSelection, WorldTool, WorldTools
    assert Path(read_continuation.__file__).resolve().is_relative_to(sys.path[0])
    config = json.loads(sys.argv[1])
    args, case = config["args"], config["case"]
    token, observations = CancellationToken(), ToolObservations()
    client = ResponsesClient(config["base"], timeout=5)
    presentation = None
    if config["answer"]:
        presentation = AnswerContinuation(client, capabilities=ProviderCapabilities(
            message_roles={"user", "assistant"}, instructions=True, function_calls=True, streaming=True))
        client = presentation
    files, grants = ScopedFiles("."), GrantStore("ci.db")
    report = {"executions": [], "python": sys.version}
    def execute(**arguments):
        report["executions"].append(arguments)
        return files.read_file(**arguments)
    def select(call):
        row, = store.recovery_page("ci", limit=1, max_effects=3, max_bytes=64000)["rows"]
        pending, = [effect for effect in row["effects"] if effect["call_id"] == call["call_id"]]
        inputs = dict(row=row, session_id="ci", turn_id=row["turn_id"], effect_id=pending["effect_id"],
                      call=call, reviewed=reviewed, reviewed_max_bytes=args["max_bytes"],
                      max_post_bytes=config["limit"])
        fault = config["fault"]
        if fault or case in ("mismatch", "bad_path"):
            clean = read_continuation.measure_read_continuation(**inputs, presentation=presentation)
            assert clean.refusal_fits
        if fault:
            report["clean_bytes"] = [clean.success_bytes, clean.refusal_bytes]
            requests = row["request"]["request"], row["effects"][0]["tool_call"]["arguments"]
            if fault == "instructions":
                for request in requests:
                    request["instructions"] = "x"
            elif fault == "definition":
                for request in requests:
                    request["tools"][1] = {"name": "inspect_file"}
            elif fault == "proposal":
                requests[0]["tools"][0]["description"] = "Different read contract."
            elif fault == "stream":
                for request in requests:
                    request["stream"] = not config["stream"]
            elif fault == "range":
                inputs["reviewed"] = {**reviewed, "end": reviewed["end"] - 1}
            elif fault == "source":
                inputs["reviewed"] = {**reviewed, "source": {**reviewed["source"], "path": "other.toml"}}
            else:
                raw = row["effects"][0]["result"]["raw_evidence"]
                raw.insert(-1, dict(type="response.output_item.done", output_index=0,
                                    item={**call, "arguments": call["arguments"] + " "}))
        if case in ("mismatch", "bad_path"):
            if case == "mismatch":
                assert clean.success_bytes == config["limit"] + 2 and not clean.success_fits
                request = row["request"]["request"] if config["stream"] else row["request"]
                attempt = row["effects"][0]["tool_call"]["arguments"]
                request["tools"][0]["parameters"]["properties"]["max_bytes"]["enum"] = [64]
                assert request == attempt and len(json.dumps(request)) + 2 == len(json.dumps(attempt))
            else:
                assert clean.success_fits
                inputs["reviewed"] = {**reviewed, "source": {**reviewed["source"], "path": "../project.toml"}}
        before = deepcopy(inputs)
        try:
            decision = read_continuation.measure_read_continuation(**inputs, presentation=presentation)
        except ValueError:
            report["validation_error"] = True
            token.request("unsupported continuation")
            return None
        finally:
            assert inputs == before
        report.update(inputs=inputs, decision=asdict(decision), success=decision.success_fits,
                      refusal=decision.refusal_fits)
        if not decision.refusal_fits:
            token.request("refusal too large")
            return None
        if not decision.success_fits:
            return None
        if case == "changed":
            Path(args["path"]).write_bytes(b"private replacement")
        return GrantSelection("g1", 2 if case == "stale" else 1)
    kinds = dict(path="string", revision="string", start="integer", end="integer", max_bytes="integer")
    schema = {"type": "object", "properties": {key: {"type": kind} for key, kind in kinds.items()},
              "required": list(kinds), "additionalProperties": False}
    if case == "mismatch":
        schema["properties"]["max_bytes"] = {"type": "number", "enum": [64.0]}
    bindings = [WorldTool("read_file", "Read CI data.", schema, "read", "ci-root/1", lambda **args: None, execute)]
    options = dict(model="m", instructions=config["instructions"], max_tool_rounds=1)
    if case == "prepared":
        bindings.append(WorldTool("inspect_file", "Inspect CI.", {"type": "object"}, "read", "ci-root/1",
                                  lambda **args: None, files.inspect_file))
        def passage(scope, key, text):
            return Passage(Source(scope, key, "1", "user"), 0, len(text), text)
        authority = Authority("build")
        rule = passage("build", "rule", options.pop("instructions"))
        authority = adopt(authority, propose(authority, "format", rule), decision=passage("build", "ok", "Adopt"),
                          current_record=Record(rule.source, rule.text))
        options.update(authority=authority, prepared_context=prepare_conversation_context(
            ConversationBinding("build", "ci", authority.revision), authority=authority, model="m",
            current_input=passage("ci", "prompt", "Check CI file"), max_items=2, max_bytes=4000, max_request_bytes=8000))
    with TurnStore("ci.db") as store:
        tools = WorldTools(session_id="ci", store=store, grants=grants, tools=bindings, select_grant=select,
                           observations=observations, cancellation=token, clock=lambda: 110)
        proposal = tools.proposal("read_file", args)
        if case != "repeat":
            store.create_session("ci")
            reviewed = files.read_file(**args)
            assert reviewed["kind"] == "evidence"
            if case != "missing":
                grants.create(grant_permission(proposal, source="user", user_event_id="review",
                                               grant_id="g1", now=100, expires_at=200, one_use=True))
        try:
            if config["stream"]:
                limits = (None if config["first_sequence"] is None else
                          NumberedStreamingTurnLimits(first_sequence=config["first_sequence"]))
                runner = DurableStreamingTurnRunner(client, store, tools=tools, tool_observations=observations,
                                                    limits=limits)
                with tools.bind_stream(runner):
                    runner.run("ci", "Check CI file", cancellation=token, **options)
            else:
                runner = TurnRunner(client, tools, store, tool_observations=observations)
                runner.run("ci", "Check CI file", cancel=token, **options)
        except (TurnError, DurableStreamingTurnError) as error:
            report["failure"] = error.code
    with TurnStore("ci.db", read_only=True) as reopened:
        report["turn"], = reopened.recover("ci")
    saved = GrantStore("ci.db", read_only=True)
    report["receipts"] = [asdict(receipt) for receipt in saved.list_receipts(
        "ci", max_receipts=2, max_bytes=16000)]
    if case != "missing":
        report["usable"] = authorize(proposal, permission=saved.get("g1").grant, now=111).allowed
    print(json.dumps(report))


@pytest.fixture(params=[False, True], ids=["json", "sse"])
def stream(request):
    return request.param


@pytest.fixture
def run_host(installed_cli, tmp_path, stream):
    _, target = installed_cli
    bootstrap = f"import sys; sys.path.insert(0, {str(target)!r})\n"
    def installed(script, *args):
        result = subprocess.run([sys.executable, "-B", "-I", "-S", "-W", "error", "-c",
                                 bootstrap + script, *args], cwd=tmp_path, timeout=30,
                                capture_output=True, encoding="utf-8")
        assert result.returncode == 0, result.stdout + result.stderr
        assert not result.stderr
        return json.loads(result.stdout)
    def snapshot():
        with closing(sqlite3.connect(tmp_path / "ci.db")) as database:
            return {table: database.execute(f"SELECT * FROM {table} ORDER BY rowid").fetchall()
                    for table in ("turns", "effects", "messages", "plaino_grant_receipts")}
    def run(end, limit, case="normal", fault=None, *, answer=False, first_sequence=None):
        assert first_sequence is None or stream
        text = 'python = "3.14"\n' + '# notes\n' * 16
        instructions, parent, call_id = "Report the Python version.", "resp_1", "read_1"
        if case == "unicode_cancel":
            parent += "é" * 125
        elif case.startswith("unicode"):
            text = 'py="3.14" #é\\🙂\n' + text
            instructions, parent, call_id = 'Résume "CI"\n', '親\\1', 'lire"🙂'
        if case == "no_instructions":
            instructions = None
        raw, selected = text.encode(), text[:end]
        (tmp_path / "ci.toml").write_bytes(raw)
        args = dict(path="ci.toml", revision="sha256:" + hashlib.sha256(raw).hexdigest(),
                    start=0, end=end, max_bytes=64 if case == "mismatch" else len(selected.encode()))
        call = tool_call(call_id, arguments=json.dumps(args, indent=2))
        first = tool_stream(call, identity=parent)
        if case == "no_instructions":
            first[-1]["response"]["output"].insert(0, {"type": "reasoning", "id": "reason", "summary": []})
        posts = []
        class Peer(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass
            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                posts.append((self.path, body))
                if len(body) > limit:
                    self.send_error(413)
                    return
                if len(posts) == 1:
                    reply = first
                elif case == "drop":
                    self.close_connection = True
                    return
                else:
                    result = json.loads(json.loads(body)["input"][0]["output"])
                    answer = "Python 3.14" if "text" in result else "Select fewer lines"
                    reply = events("final", answer)
                if first_sequence is not None:
                    reply = [{**event, "sequence_number": first_sequence + index}
                             for index, event in enumerate(reply)]
                data = wire(reply) if stream else json.dumps(reply[-1]["response"]).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream" if stream else "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
        script = inspect.getsource(_host) + "\n_host()"
        with HTTPServer(("127.0.0.1", 0), Peer) as peer:
            config = dict(base=f"http://127.0.0.1:{peer.server_port}/v1", stream=stream,
                          args=args, instructions=instructions, case="cancel" if case == "unicode_cancel" else case,
                          limit=limit, fault=fault, answer=answer, first_sequence=first_sequence)
            thread = Thread(target=peer.serve_forever, args=(0.02,))
            thread.start()
            try:
                report = installed(script, json.dumps(config))
                if case == "drop":
                    original = snapshot()
                    status = installed("import runpy; runpy.run_module('plaino.cli', run_name='__main__')",
                                       "--state", "ci.db", "--session-id", "ci", "--state-status",
                                       *(["--durable-stream"] if stream else []))
                    report["status"], = status["turns"]
                    assert snapshot() == original
                    report["repeat"] = installed(script, json.dumps({**config, "case": "repeat"}))
                    assert snapshot() == original
            finally:
                peer.shutdown()
                thread.join()
        invalid = case in ("mismatch", "bad_path") or fault is not None
        stopped = invalid or config["case"] == "cancel"
        assert [path for path, body in posts] == ["/v1/responses"] * (1 if stopped else 2)
        assert all(len(body) <= limit for path, body in posts)
        initial, turn = json.loads(posts[0][1]), report["turn"]
        assert initial["tools"][0]["name"] == "read_file"
        assert initial["stream"] is stream and initial.get("instructions") == instructions
        if first_sequence is not None:
            with closing(sqlite3.connect(tmp_path / "ci.db")) as database:
                saved, = database.execute("SELECT request_json FROM turns WHERE session_id='ci'").fetchone()
                assert json.loads(saved)["limits"]["first_sequence"] == first_sequence
                messages = database.execute("SELECT count(*) FROM messages WHERE session_id='ci'").fetchone()[0]
                assert messages == int(case != "drop" and config["case"] != "cancel" and fault is None)
        prompt = "Check CI file"
        content = [{"type": "input_text", "text": prompt}] if case == "prepared" else prompt
        assert initial["model"] == "m" and initial["input"] == [{"role": "user", "content": content}]
        if stopped:
            assert report["failure"] == "cancelled" and turn["response"] is None
            assert report["usable"] and report["receipts"] == report["executions"] == []
            effects = turn["effects"]
            read, = [effect for effect in effects if effect["call_id"] == call_id]
            assert read["status"] == "observed" and read["tool_call"] == call
            output = read["result"]["result"] if stream else read["result"]
            assert output["type"] == "function_call_output" and output["call_id"] == call_id
            assert json.loads(output["output"])["error"]["code"] == "cancelled"
            assert turn["status"] == ("needs_reconciliation" if stream else "proposed")
            unknown = [(effect["tool_call"]["type"], effect["call_id"]) for effect in effects
                       if effect["status"] == "unknown"]
            assert unknown == ([("stream_publication", f"{turn['turn_id']}:publication"),
                                ("model_request", f"{turn['turn_id']}:model:1")] if stream else [])
            if invalid:
                assert report["validation_error"]
                assert "decision" not in report
                assert not any(effect["tool_call"]["type"] == "world_admission" for effect in effects)
                print("SSE" if stream else "JSON", fault or case, "ValueError; cancelled before claim and POST two")
                return report
        decision = asdict(measure_read_continuation(**report["inputs"])) if answer else report["decision"]
        if not case.startswith("unicode") and case not in ("no_instructions", "prepared"):
            assert len(posts[0][1]) == 533 - stream
            assert decision["success_bytes"] == (1037 if end == 144 else 875) - stream
            assert decision["refusal_bytes"] == 687 - stream
        if case == "unicode_cancel":
            assert len(posts[0][1]) == 533 - stream
            assert decision["success_bytes"] == 1287 - stream
            assert decision["refusal_bytes"] == 937 - stream
        if answer:
            decision = report["decision"]
            parent_extra = len(parent.encode("utf-8")) - len("resp_1")
            assert decision["success_bytes"] == 638 - stream + parent_extra
            assert decision["refusal_bytes"] == 288 - stream + parent_extra
        if first_sequence is not None:
            print("Host Python", report["python"].split()[0])
            print(f"success={decision['success_bytes']} refusal={decision['refusal_bytes']} limit={limit}")
        assert decision["stream"] is stream and decision["max_post_bytes"] == limit
        assert decision["session_id"] == "ci" and decision["turn_id"] == turn["turn_id"]
        assert decision["call_id"] == call_id and decision["previous_response_id"] == parent
        assert report["success"] is (decision["success_bytes"] <= limit)
        assert report["refusal"] is (decision["refusal_bytes"] <= limit)
        read, executed = _check_dispatch(tmp_path, config, report, call)
        print("SSE" if stream else "JSON", "POST bytes", [len(body) for path, body in posts],
              "success/refusal", decision["success_bytes"], decision["refusal_bytes"],
              "executions", len(report["executions"]))
        if config["case"] == "cancel":
            return report
        _check_followup(posts[1][1], initial, report, read, executed, config, text, parent)
        return report
    return run


def _check_dispatch(tmp_path, config, report, call):
    stream, args, case = config["stream"], config["args"], config["case"]
    call_id, decision, turn = call["call_id"], report["decision"], report["turn"]
    effects = turn["effects"]
    read, = [effect for effect in effects if effect["call_id"] == call_id]
    assert read["effect_id"] == decision["effect_id"] and read["tool_call"] == call
    assert read["status"] == "observed"
    executed = report["success"] and case not in ("stale", "missing")
    assert report["executions"] == ([args] if executed else [])
    admissions = [effect for effect in effects if effect["tool_call"]["type"] == "world_admission"]
    assert len(admissions) == len(report["receipts"]) == int(executed)
    if executed:
        receipt, = report["receipts"]
        assert receipt["revision"] == 2
        assert (receipt["grant"]["grant_id"], receipt["attempt_id"], receipt["call_id"]) == (
            "g1", read["effect_id"], call_id)
        assert admissions[0]["result"]["evidence"]["claim"] == receipt
    if case != "missing":
        assert report["usable"] is not executed
    with closing(sqlite3.connect(tmp_path / "ci.db")) as database:
        def count(query, *params):
            return database.execute(query, params).fetchone()[0]
        assert count("SELECT count(*) FROM plaino_grant_receipts WHERE grant_id='g1'") == int(executed)
        assert count("SELECT count(*) FROM plaino_grant_receipts r JOIN effects e "
                     "ON e.effect_id=r.attempt_id AND e.call_id=r.call_id "
                     "WHERE r.grant_id='g1' AND r.call_id=? AND r.revision=2 AND e.result_json IS NOT NULL",
                     call_id) == int(executed)
        assert count("SELECT count(*) FROM effects WHERE call_id=? AND result_json IS NOT NULL", call_id) == 1
        assert count("SELECT count(*) FROM effects WHERE json_extract(tool_call_json,'$.type')="
                     "'world_admission'") == int(executed)
        published = count("SELECT count(*) FROM turns WHERE session_id='ci' AND response_json IS NOT NULL")
        assert published == int(case not in ("drop", "cancel"))
        unknown = count("SELECT count(*) FROM effects WHERE result_json IS NULL "
                        "AND json_extract(tool_call_json,'$.type')='model_request'")
        assert unknown == int(case == "drop" or (case == "cancel" and stream))
    return read, executed


def _check_followup(body, initial, report, read, executed, config, text, parent):
    stream, args, case = config["stream"], config["args"], config["case"]
    decision, turn, followup = report["decision"], report["turn"], json.loads(body)
    end, call_id = args["end"], read["call_id"]
    raw, selected = text.encode(), text[:end]
    output, = followup["input"]
    first, second = [effect["tool_call"]["arguments"] for effect in turn["effects"]
                     if effect["tool_call"]["type"] == "model_request"]
    assert first == (initial if stream else {key: value for key, value in initial.items() if key != "stream"})
    assert second == {**first, "previous_response_id": parent, "input": [output]}
    if config["answer"]:
        assert "tools" not in followup
        initial = {key: value for key, value in initial.items() if key != "tools"}
    assert followup == {**initial, "previous_response_id": parent, "input": [output]}
    assert output == (read["result"]["result"] if stream else read["result"])
    assert output["type"] == "function_call_output" and output["call_id"] == call_id
    value = json.loads(output["output"])
    if executed and case != "changed":
        assert len(body) == decision["success_bytes"]
        assert value == {"kind": "evidence", "start": 0, "end": end, "text": selected,
                         "selected_bytes": len(selected.encode()), "source": {
                             "path": "ci.toml", "revision": args["revision"], "encoding": "utf-8",
                             "bytes": len(raw), "characters": len(text)}}
        answer = "Python 3.14"
    else:
        code = {"stale": "stale_grant_revision", "changed": "stale_revision"}.get(case, "no_grant")
        assert value["error"]["code"] == code and set(value) == {"error"}
        assert b"3.14" not in body and b"private replacement" not in body
        if code == "no_grant":
            assert len(body) == decision["refusal_bytes"]
            assert value["error"]["message"] == "World tool refused before provider execution."
        answer = "Select fewer lines"
    if case != "drop":
        assert "failure" not in report and turn["status"] == "published"
        assert turn["response"]["messages"][-1] == {"role": "assistant", "content": answer}
        print(answer)


def test_installed_oversize_read_keeps_approval(run_host):
    report = run_host(144, 1024)
    assert not report["success"] and report["refusal"] and report["usable"]


def test_installed_answer_projection_fits_reviewed_read(run_host, tmp_path):
    report = run_host(144, 1024, answer=True)
    assert report["success"] and not report["usable"]
    with closing(sqlite3.connect(tmp_path / "ci.db")) as database:
        assert database.execute(
            "SELECT json_extract(response_json, '$.messages[#-1].content') FROM turns WHERE session_id='ci'"
        ).fetchall() == [("Python 3.14",)]


@pytest.mark.parametrize("shortfall", [0, 1])
def test_installed_answer_projection_limit(run_host, stream, shortfall):
    report = run_host(144, 638 - stream - shortfall, answer=True)
    assert report["refusal"] and report["success"] is (shortfall == 0)
    assert report["usable"] is (shortfall == 1)


@pytest.mark.parametrize("stream", [True], ids=["sse"])
@pytest.mark.parametrize("first_sequence,limit", [(7, 1024), (7, 637), (0, 637)])
def test_installed_numbered_answer_projection_fits_reviewed_read(run_host, tmp_path, first_sequence, limit):
    report = run_host(144, limit, answer=True, first_sequence=first_sequence)
    assert report["success"] and not report["usable"]
    with closing(sqlite3.connect(tmp_path / "ci.db")) as database:
        assert database.execute(
            "SELECT json_extract(response_json, '$.messages[#-1].content') FROM turns WHERE session_id='ci'"
        ).fetchall() == [("Python 3.14",)]


@pytest.mark.parametrize("stream", [True], ids=["sse"])
def test_installed_numbered_answer_projection_refuses_before_claim(run_host):
    report = run_host(144, 636, answer=True, first_sequence=7)
    assert report["refusal"] and not report["success"] and report["usable"]


@pytest.mark.parametrize("stream", [True], ids=["sse"])
def test_installed_numbered_read_followup_survives_reopen_without_replay(run_host):
    report = run_host(144, 1024, "drop", answer=True, first_sequence=7)
    turn, status, repeat = report["turn"], report["status"], report["repeat"]
    assert report["failure"] == "stream_unknown"
    assert turn["response"] is None and status["turn_id"] == turn["turn_id"]
    assert status["status"] == turn["status"] == repeat["failure"] == "needs_reconciliation"
    assert repeat["turn"] == turn and repeat["receipts"] == report["receipts"]
    assert repeat["executions"] == []
    first, second = [effect for effect in turn["effects"] if effect["tool_call"]["type"] == "model_request"]
    assert first["status"] == "observed" and second["result"] is None
    assert second["call_id"] == f"{turn['turn_id']}:model:1"
    assert {"effect_id": second["effect_id"], "call_id": second["call_id"], "status": "unknown"} in status["effects"]
    assert sum(effect["status"] == "unknown" for effect in status["effects"]) == 2
    print(status["status"], second["effect_id"])


def test_installed_answer_refusal_over_limit_cancels_before_claim(run_host, stream):
    report = run_host(144, 537 - stream, "unicode_cancel", answer=True)
    assert not report["refusal"] and report["usable"]


@pytest.mark.parametrize("case", ["stale", "changed"])
def test_installed_answer_fit_does_not_authorize_read(run_host, case):
    assert run_host(144, 1024, case, answer=True)["success"]


@pytest.mark.parametrize("case,fault", [("bad_path", None), ("prepared", "source"),
                                        ("prepared", "range"), ("prepared", "stream"),
                                        ("prepared", "instructions"), ("prepared", "definition"),
                                        ("prepared", "proposal")])
def test_installed_answer_projection_requires_matching_evidence(run_host, case, fault):
    assert run_host(144, 1500, case, fault, answer=True)["validation_error"]


def test_answer_forecast_requires_an_admitted_presentation(run_host, stream, tmp_path):
    inputs = run_host(144, 1024)["inputs"]
    (tmp_path / "ci.toml").rename(tmp_path / "unavailable.toml")
    client = ResponsesClient("http://127.0.0.1/v1", timeout=1)
    capabilities = ProviderCapabilities(instructions=True, function_calls=True, streaming=stream)
    answer = AnswerContinuation(client, capabilities=capabilities)
    inputs["max_post_bytes"] = 287 - stream
    original = deepcopy(inputs)
    decision = measure_read_continuation(**inputs, presentation=answer)
    assert (decision.success_bytes, decision.refusal_bytes) == (638 - stream, 288 - stream)
    assert not decision.success_fits and not decision.refusal_fits
    unsupported = [ResponsesProvider(client, capabilities=capabilities),
                   AnswerContinuation(client, capabilities=ProviderCapabilities(function_calls=True, streaming=stream)),
                   AnswerContinuation(client, capabilities=capabilities, snapshot_limits=SnapshotLimits(max_bytes=700))]
    if stream:
        unsupported.append(AnswerContinuation(client, capabilities=ProviderCapabilities(
            instructions=True, function_calls=True)))
    for presentation in unsupported:
        with pytest.raises(ValueError):
            measure_read_continuation(**inputs, presentation=presentation)
    assert inputs == original
    if stream:
        inputs["row"]["request"]["max_tool_rounds"] = 2
        with pytest.raises(ValueError):
            measure_read_continuation(**inputs, presentation=answer)


def test_installed_read_at_exact_followup_limit(run_host, stream):
    assert run_host(16, 875 - stream)["success"]


@pytest.mark.parametrize("case,limit,success,fault", [
    ("normal", 874, False, None), ("cancel", 686, False, None), ("missing", 1024, True, None),
    ("stale", 1024, True, None), ("changed", 1024, True, None), ("mismatch", 888, None, None),
    ("bad_path", 1024, None, None), ("unicode", 1024, True, None), ("unicode_refusal", 750, False, None),
    ("no_instructions", 1024, True, None), ("prepared", 1000, None, "instructions"),
    ("prepared", 1000, None, "definition")])
def test_installed_decision_boundaries(run_host, stream, case, limit, success, fault):
    report = run_host(16, limit - (stream if case in ("normal", "cancel", "mismatch") else 0), case, fault)
    if success is None:
        assert report["validation_error"]
    else:
        assert report["success"] is success
    if case == "cancel":
        assert not report["refusal"] and report["usable"]
    if fault:
        assert report["clean_bytes"][0] > 1000 >= report["clean_bytes"][1]


@pytest.mark.parametrize("answer", [False, True], ids=["ordinary", "answer"])
def test_installed_dropped_read_followup_stays_fenced(run_host, stream, answer):
    report = run_host(144 if answer else 16, 1024, "drop", answer=answer)
    turn, status, repeat = report["turn"], report["status"], report["repeat"]
    assert report["failure"] == ("stream_unknown" if stream else "boundary_error")
    assert turn["response"] is None and status["turn_id"] == turn["turn_id"]
    assert status["status"] == turn["status"] == repeat["failure"] == "needs_reconciliation"
    assert repeat["turn"] == turn and repeat["receipts"] == report["receipts"]
    assert repeat["executions"] == []
    models = [effect for effect in turn["effects"] if effect["tool_call"]["type"] == "model_request"]
    first, second = models
    assert first["status"] == "observed" and second["result"] is None
    assert second["call_id"] == f"{turn['turn_id']}:model:1"
    assert {"effect_id": second["effect_id"], "call_id": second["call_id"], "status": "unknown"} in status["effects"]
    assert sum(effect["status"] == "unknown" for effect in status["effects"]) == 1 + stream
    print(status["status"], second["effect_id"])


@pytest.mark.parametrize("stream", [True], ids=["sse"])
def test_installed_conflicting_finalized_call_cancels(run_host):
    assert run_host(16, 1200, "prepared", "finalized")["validation_error"]


def test_prepared_submission_and_all_definitions_match(run_host, stream):
    inputs = run_host(16, 1200, "prepared")["inputs"]
    proposal, context = inputs["row"]["request"], inputs["row"]["request"]["context"]
    requests = proposal["request"], inputs["row"]["effects"][0]["tool_call"]["arguments"]
    for request in requests:
        request["instructions"] = "x"
    with pytest.raises(ValueError):
        measure_read_continuation(**inputs)
    for request in requests:
        request["instructions"] = context["request"]["instructions"]
    invalid_contexts = [{**context, "schema": "unsupported"}]
    invalid_contexts += [{**context, "request": {**context["request"], field: value}}
                         for field, value in (("model", "other"), ("input", []))]
    invalid_contexts += [{**context, "binding": {**context["binding"], field: value}}
                         for field, value in (("session_scope", "other"), ("project_scope", " "),
                                              ("authority_revision", True))]
    for invalid in invalid_contexts:
        proposal["context"] = invalid
        with pytest.raises(ValueError):
            measure_read_continuation(**inputs)
    if not stream:
        del proposal["context"]
        with pytest.raises(ValueError):
            measure_read_continuation(**inputs)

    proposal["context"] = context
    sibling = requests[0]["tools"][1]
    for invalid in ({"name": "inspect_file"}, {**sibling, "name": "read_file"}, {**sibling, "strict": 0},
                    {**sibling, "parameters": {"type": "string"}}, {**sibling, "description": " "}):
        for request in requests:
            request["tools"][1] = invalid
        with pytest.raises(ValueError):
            measure_read_continuation(**inputs)


def test_only_the_exact_live_round_and_review_can_be_measured(run_host, stream):
    inputs = run_host(144, 1037 - stream)["inputs"]
    original = deepcopy(inputs)
    decision = measure_read_continuation(**inputs)
    assert inputs == original and decision.success_fits
    def reject(*changes):
        altered = deepcopy(inputs)
        for path, value in changes:
            target = altered
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = value
        with pytest.raises(ValueError):
            measure_read_continuation(**altered)
    model = ("row", "effects", 0)
    pending = ("row", "effects", -1)
    result = model + ("result",)
    terminal = result + (("raw_evidence", -1, "response") if stream else ("response",))
    call = inputs["call"]
    for key in ("session_id", "turn_id", "effect_id"):
        reject(((key,), "elsewhere"))
    for limit in (0, -1, True, 875.0):
        reject((("max_post_bytes",), limit))
    reject((("row", "response"), {}))
    reject((("row", "effects"), inputs["row"]["effects"] + [{"status": "unknown"}]))
    reject((model + ("status",), "unknown"))
    reject((model + ("tool_call", "arguments", "instructions"), "changed"))
    reject((pending + ("status",), "observed"))
    reject((pending + ("tool_call", "arguments"), call["arguments"] + " "))
    reject((terminal + ("status",), "incomplete"))
    reject((terminal + ("output",), [call, {**call, "call_id": "second"}]))
    reject((terminal + ("output", 0, "call_id"), "other"))
    reject((("call", "id"), "another-item"))
    reject((("reviewed_max_bytes",), 145))
    reject((("reviewed", "source", "path"), "other.toml"))
    reject((("reviewed", "source", "revision"), "sha256:" + "a" * 64))
    reject((("reviewed", "selected_bytes"), 143))
    reject((("reviewed", "text"), "é" * 144))
    reject((("reviewed", "start"), False))
    if stream:
        reject((("row", "effects", 1, "tool_call", "arguments", "model_effect_id"), "other"))
        reject((result + ("response_id",), "wrong-parent"))
        reject((result + ("terminal_status",), "failed"))
        reject((result + ("raw_evidence", 0, "response", "id"), "another-stream"))
        raw = inputs["row"]["effects"][0]["result"]["raw_evidence"]
        done = dict(type="response.output_item.done", item=deepcopy(call), output_index=0)
        raw.insert(-1, done)
        assert measure_read_continuation(**inputs) == decision
        reject((result + ("raw_evidence", -2, "item", "arguments"), call["arguments"] + " "))
        omitted = {**done, "item": {**call, "id": "other", "call_id": "second"}, "output_index": 1}
        reject((result + ("raw_evidence",), [*raw[:-1], omitted, raw[-1]]))
        raw.remove(done)
        preview = {**omitted, "type": "response.output_item.added", "item": {
            **omitted["item"], "status": "in_progress", "arguments": ""}}
        raw.insert(-1, preview)
        assert measure_read_continuation(**inputs) == decision
        raw.remove(preview)
        reject((("row", "request", "limits", "max_events"), 1))
    args = json.loads(call["arguments"])
    for change in ({"type": "custom_tool_call"}, {"status": "in_progress"}, {"name": "inspect_file"},
                   {"arguments": json.dumps({**args, "end": 16})},
                   {"arguments": json.dumps({**args, "start": 0.0})},
                   {"arguments": '{"start":0,' + json.dumps(args)[1:]}):
        altered = {**call, **change}
        reject((("call",), altered), (pending + ("tool_call",), altered), (terminal + ("output", 0), altered))
    for name in ("call", "row", "reviewed"):
        inputs[name].clear()
    assert decision.call_id == "read_1" and decision.previous_response_id == "resp_1"


@pytest.mark.parametrize("stream", [True], ids=["sse"])
@pytest.mark.parametrize("first_sequence", [None, 7], ids=["ordinary", "numbered"])
@pytest.mark.parametrize("budget,boundary", [("max_output_events", 5), ("max_output_chars", 14)])
def test_stream_output_budgets_reject_impossible_observations(run_host, budget, boundary, first_sequence):
    inputs = run_host(16, 1024, first_sequence=first_sequence)["inputs"]
    raw = inputs["row"]["effects"][0]["result"]["raw_evidence"]
    raw[-1]["response"]["output"].append(events(text="Before reading")[-1]["response"]["output"][0])
    limits = inputs["row"]["request"]["limits"]
    decision = measure_read_continuation(**inputs)
    limits[budget] = boundary
    assert measure_read_continuation(**inputs) == decision and decision.success_fits
    limits[budget] = boundary - 1
    original = deepcopy(inputs)
    with pytest.raises(ValueError):
        measure_read_continuation(**inputs)
    assert inputs == original


@pytest.mark.parametrize("stream", [True], ids=["sse"])
@pytest.mark.parametrize("first_sequence", [0, 7])
def test_numbered_measurement_checks_every_occurrence(run_host, tmp_path, monkeypatch, first_sequence):
    inputs = run_host(16, 1024, first_sequence=first_sequence)["inputs"]
    (tmp_path / "ci.toml").rename(tmp_path / "unavailable.toml")
    raw = inputs["row"]["effects"][0]["result"]["raw_evidence"]
    raw[1:1] = [dict(type="response.in_progress", response={"id": "resp_1", "status": "in_progress"}),
                dict(type="future.provider.metric", value={"preserve": [1, None, True]})]
    for index, event in enumerate(raw):
        event["sequence_number"] = first_sequence + index
    original = deepcopy(inputs)
    decision = measure_read_continuation(**inputs)
    assert decision.success_bytes == 874 and decision.refusal_bytes == 686
    assert inputs == original
    ordinary = deepcopy(inputs)
    ordinary["row"]["request"]["limits"].pop("first_sequence")
    for event in ordinary["row"]["effects"][0]["result"]["raw_evidence"]:
        event.pop("sequence_number")
    assert measure_read_continuation(**ordinary) == decision
    def unexpected_body(*args, **kwargs):
        pytest.fail("Invalid evidence reached request sizing")
    monkeypatch.setattr(ResponsesClient, "_body", unexpected_body)
    for index in range(len(raw)):
        for value in ("missing", None, False, True, float(first_sequence + index), "private sequence",
                      first_sequence + index - 1, first_sequence + index + 1):
            altered = deepcopy(inputs)
            event = altered["row"]["effects"][0]["result"]["raw_evidence"][index]
            if value == "missing":
                event.pop("sequence_number")
            else:
                event["sequence_number"] = value
            before = deepcopy(altered)
            with pytest.raises(ValueError, match="^Invalid or unsupported reviewed read continuation$"):
                measure_read_continuation(**altered)
            assert altered == before
    assert inputs == original


@pytest.mark.parametrize("stream", [True], ids=["sse"])
def test_numbered_measurement_preserves_recorded_ceilings(run_host):
    inputs = run_host(16, 1024, first_sequence=7)["inputs"]
    raw = inputs["row"]["effects"][0]["result"]["raw_evidence"]
    sizes = [len(json.dumps(event, ensure_ascii=True, allow_nan=False, separators=(",", ":")))
             for event in raw]
    limits = inputs["row"]["request"]["limits"]
    decision = measure_read_continuation(**inputs)
    for budget, accepted, rejected in (("max_events", len(raw), len(raw) - 1),
                                       ("max_raw_evidence_chars", sum(sizes), sum(sizes) - 1),
                                       ("max_event_chars", max(sizes), max(sizes) - 1),
                                       ("max_depth", limits["max_depth"], 1),
                                       ("max_nodes", limits["max_nodes"], 1)):
        altered = deepcopy(inputs)
        altered["row"]["request"]["limits"][budget] = accepted
        before = deepcopy(altered)
        assert measure_read_continuation(**altered) == decision and altered == before
        altered["row"]["request"]["limits"][budget] = rejected
        before = deepcopy(altered)
        with pytest.raises(ValueError, match="^Invalid or unsupported reviewed read continuation$"):
            measure_read_continuation(**altered)
        assert altered == before
    malformed = [None, [], {**limits, "extra": 1}, {**limits, "max_events": True},
                 {key: value for key, value in limits.items() if key != "max_raw_evidence_chars"},
                 {**limits, "max_raw_chars": limits["max_raw_evidence_chars"]}]
    malformed.extend({**limits, "first_sequence": value}
                     for value in (True, False, -1, 7.0, None, "private origin", 0, 8))
    for bounds in malformed:
        altered = deepcopy(inputs)
        altered["row"]["request"]["limits"] = bounds
        before = deepcopy(altered)
        with pytest.raises(ValueError, match="^Invalid or unsupported reviewed read continuation$"):
            measure_read_continuation(**altered)
        assert altered == before
