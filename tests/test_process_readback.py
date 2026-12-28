import base64
import inspect
import json
import subprocess
import sys
from copy import deepcopy

import pytest
from test_cli import installed_cli, provider as responses_server, sse_reply, sse_wire, stream_events

from plaino.process_readback import compare_process_readback
from plaino.process_tools import ProcessRequest


def _request(tmp_path):
    return ProcessRequest(sys.executable, ("-I", "-c", "print('verified')"), str(tmp_path), "replace", {},
                          5, "", 0, 256, 256)


def _capture(data=b"verified\n", *, eof=True, observed=None):
    observed = len(data) if observed is None else observed
    return {
        "base64": base64.b64encode(data).decode("ascii"), "retained_bytes": len(data),
        "observed_bytes": observed, "truncated": observed > len(data), "eof": eof,
        "complete": eof and observed == len(data),
    }


def _report(operation_id="verify-7", **updates):
    result = {
        "operation_id": operation_id, "state": "exited", "error": None, "exit_code": 0,
        "direct_child_exited": True, "descendants_quiescent": True, "cancellation_requested": False,
        "deadline_exceeded": False, "stdout": _capture(), "stderr": _capture(b""),
        "input_bytes_written": 0, "input_complete": True,
    }
    result.update(updates)
    return result


def _row(request, *, streamed=False, effect_id="effect-1", call_id="check-1"):
    arguments = {
        "operation_id": "verify-7", "executable": request.executable, "argv": list(request.argv),
        "cwd": request.cwd, "environment_policy": request.environment_policy,
        "environment": dict(request.environment), "timeout_seconds": request.timeout_seconds,
        "stdin": request.stdin, "max_input_bytes": request.max_input_bytes,
        "max_stdout_bytes": request.max_stdout_bytes, "max_stderr_bytes": request.max_stderr_bytes,
    }
    call = {"type": "function_call", "name": "run_process", "call_id": call_id,
            "status": "completed", "arguments": json.dumps(arguments)}
    original = {"operation_id": "verify-7", "state": "unknown", "error": "acceptance_unknown",
                "exit_code": None, "direct_child_exited": False, "descendants_quiescent": None,
                "cancellation_requested": False, "deadline_exceeded": False,
                "stdout": _capture(b"", eof=False), "stderr": _capture(b"", eof=False),
                "input_bytes_written": 0, "input_complete": False}
    output = {"type": "function_call_output", "call_id": call_id, "output": json.dumps(original)}
    captured = {key: call[key] for key in ("name", "call_id", "arguments")}
    completed = {"phase": "completed", "handler_started": True, "call": deepcopy(captured), "result": output}
    failed = {"phase": "failed", "handler_started": True, "call": captured, "result": output,
              "registry_observation": completed}
    observation = {"result": output, "dispatch": failed} if streamed else failed
    diagnostic_id = f"turn-1:dispatch:{effect_id}"
    return {
        "id": 1, "session_id": "session-1", "turn_id": "turn-1", "status": "needs_reconciliation",
        "request": {"model": "loopback"}, "response": None,
        "effects": [
            {"effect_id": effect_id, "call_id": call_id, "status": "unknown", "result": None,
             "tool_call": call},
            {"effect_id": "diagnostic-1", "call_id": diagnostic_id, "status": "observed",
             "result": observation,
             "tool_call": {"type": "dispatch_observation", "call_id": diagnostic_id,
                           "name": "tools.dispatch.observation",
                           "arguments": {"effect_id": effect_id, "observation": observation}}},
        ],
    }


def _compare(row, request, report):
    return compare_process_readback(
        row, session_id="session-1", turn_id="turn-1", effect_id="effect-1", call_id="check-1",
        expected_request=request, expected_operation_id="verify-7", independent_report=report,
        max_effects=2, max_report_bytes=16384,
    )


@pytest.mark.parametrize("streamed", [False, True])
def test_lost_ack_exit_comparison_preserves_original_failure(tmp_path, streamed):
    request = _request(tmp_path)
    row = _row(request, streamed=streamed)
    original = deepcopy(row)

    evidence = _compare(row, request, _report())

    assert row == original
    assert evidence["execution"] == "exited" and evidence["successful"] is True
    assert evidence["stdout"]["prefix"] == "verified\n"
    assert evidence["stdout"]["eof"] and evidence["stderr"]["eof"]
    assert evidence["original_observer_state"] == "unknown"
    assert evidence["effect_settled"] is False and evidence["retry_authorized"] is False


def test_nonzero_exit_is_exited_but_not_success(tmp_path):
    evidence = _compare(_row(_request(tmp_path)), _request(tmp_path), _report(exit_code=7))
    assert evidence["execution"] == "exited" and evidence["successful"] is False
    assert evidence["exit_code"] == 7


@pytest.mark.parametrize("updates", [
    {"state": "unknown", "exit_code": 0},
    {"descendants_quiescent": None},
    {"stdout": _capture(eof=False)},
    {"stderr": _capture(b"", eof=False)},
])
def test_incomplete_native_facts_do_not_confirm_exit(tmp_path, updates):
    evidence = _compare(_row(_request(tmp_path)), _request(tmp_path), _report(**updates))
    assert evidence["execution"] == "unconfirmed" and evidence["exit_code"] is None


def test_readback_output_must_extend_the_original_capture_prefix(tmp_path):
    request = _request(tmp_path)
    row = _row(request)
    _replace_original(row, stdout=_capture(b"v", eof=False))
    with pytest.raises(ValueError, match="regressed"):
        _compare(row, request, _report(stdout=_capture(b"")))
    with pytest.raises(ValueError, match="regressed"):
        _compare(row, request, _report(stdout=_capture(b"other")))


def test_exact_request_identity_and_duplicate_json_are_required(tmp_path):
    request = _request(tmp_path)
    row = _row(request, streamed=True)
    wrong = ProcessRequest(request.executable, request.argv, request.cwd, request.environment_policy,
                           {"EXTRA": "1"}, request.timeout_seconds, request.stdin,
                           request.max_input_bytes, request.max_stdout_bytes, request.max_stderr_bytes)
    with pytest.raises(ValueError, match="exact authorized request"):
        _compare(row, wrong, _report())

    call = row["effects"][0]["tool_call"]
    call["arguments"] = '{"operation_id":"verify-7","operation_id":"other"}'
    terminal = row["effects"][1]["result"]["dispatch"]
    terminal["call"]["arguments"] = call["arguments"]
    terminal["registry_observation"]["call"]["arguments"] = call["arguments"]
    with pytest.raises(ValueError, match="duplicate JSON field"):
        _compare(row, request, _report())


def test_wrong_call_identity_and_capture_budget_are_rejected(tmp_path):
    request = _request(tmp_path)
    with pytest.raises(ValueError, match="requested pending"):
        compare_process_readback(
            _row(request), session_id="session-1", turn_id="turn-1", effect_id="effect-1", call_id="other",
            expected_request=request, expected_operation_id="verify-7", independent_report=_report(),
            max_effects=2, max_report_bytes=16384,
        )
    with pytest.raises(ValueError, match="capture"):
        _compare(_row(request), request, _report(stdout=_capture(b"x" * 257)))


def _replace_original(row, **changes):
    diagnostic = row["effects"][1]["result"]
    terminal = diagnostic.get("dispatch", diagnostic)
    output = terminal["result"]
    output["output"] = json.dumps({**json.loads(output["output"]), **changes})


@pytest.mark.parametrize("fault", ["outer", "nested", "extension", "missing", "typed", "cycle", "incomplete"])
def test_malformed_streamed_diagnostic_is_rejected(tmp_path, fault):
    request = _request(tmp_path)
    row = _row(request, streamed=True)
    effect = row["effects"][1]
    pair = effect["result"]
    arguments = effect["tool_call"]["arguments"]
    if fault == "incomplete":
        del pair["result"]
    elif fault == "outer":
        pair["result"] = dict(pair["result"], output="private")
    elif fault == "nested":
        pair["dispatch"]["registry_observation"]["call"]["arguments"] = "private"
    elif fault == "extension":
        pair["dispatch"]["private"] = 1
    elif fault == "missing":
        del arguments["observation"]
    elif fault == "typed":
        arguments["observation"] = deepcopy(pair)
        arguments["observation"]["dispatch"]["handler_started"] = 1
    else:
        pair["private"] = pair
    with pytest.raises(ValueError) as error:
        _compare(row, request, _report())
    assert "private" not in str(error.value)


def test_conflicting_diagnostic_copy_is_not_repaired(tmp_path):
    request = _request(tmp_path)
    row = _row(request)
    row["effects"][1]["tool_call"]["arguments"]["observation"] = {"tampered": True}
    with pytest.raises(ValueError, match="dispatch observation"):
        _compare(row, request, _report())


def test_original_operation_and_input_progress_are_validated_without_handle(tmp_path):
    request = _request(tmp_path)
    no_handle = {"error": {"code": "unknown_operation", "message": "No retained operation handle."}}
    row = _row(request)
    _replace_original(row, operation_id="other")
    with pytest.raises(ValueError, match="does not identify"):
        _compare(row, request, no_handle)
    row = _row(request)
    _replace_original(row, input_bytes_written=-1)
    with pytest.raises(ValueError, match="invalid process input progress"):
        _compare(row, request, no_handle)


def test_cancellation_history_cannot_regress_but_can_end_in_observed_exit(tmp_path):
    request = _request(tmp_path)
    row = _row(request)
    _replace_original(row, cancellation_requested=True)
    with pytest.raises(ValueError, match="regressed"):
        _compare(row, request, _report(cancellation_requested=False))
    evidence = _compare(row, request, _report(cancellation_requested=True))
    assert evidence["execution"] == "exited" and evidence["successful"]
    assert evidence["cancellation_requested"] is True


def test_unsupported_process_state_is_rejected(tmp_path):
    request = _request(tmp_path)
    with pytest.raises(ValueError, match="invalid process facts"):
        _compare(_row(request), request, _report(state="unrecognized"))


def test_incomplete_capture_and_direct_exit_remain_distinct(tmp_path):
    request = _request(tmp_path)
    row = _row(request)
    report = _report(stdout=_capture(b"ver", observed=9), cancellation_requested=True)
    evidence = _compare(row, request, report)
    assert evidence["successful"] and evidence["cancellation_requested"]
    assert evidence["stdout"]["eof"] and not evidence["stdout"]["complete"]
    report["stdout"]["complete"] = True
    assert not evidence["stdout"]["complete"]
    partial = _compare(row, request, _report(state="running", descendants_quiescent=False))
    assert partial["observed_exit_code"] == 0 and partial["execution"] == "unconfirmed"
    assert not partial["successful"] and partial["direct_child_exited"]


@pytest.mark.parametrize("fault", ["duplicate", "published", "stale", "absent", "oversize", "input", "deadline"])
def test_invalid_recovery_evidence_never_confirms_exit(tmp_path, fault):
    request = _request(tmp_path)
    row = _row(request)
    report = _report()
    if fault == "duplicate":
        row["effects"][1]["effect_id"] = "effect-1"
    elif fault == "published":
        row["response"] = {}
    elif fault == "stale":
        row["session_id"] = "other"
    elif fault == "absent":
        row["effects"].pop()
    elif fault == "oversize":
        _replace_original(row, stderr=_capture(b"x" * 257))
        report = {"error": {"code": "unknown_operation", "message": "No retained operation handle."}}
    elif fault == "input":
        _replace_original(row, input_bytes_written=-1)
    else:
        _replace_original(row, deadline_exceeded=True, cancellation_requested=True)
        report["cancellation_requested"] = True
    with pytest.raises(ValueError):
        _compare(row, request, report)


def _installed_readback_host():
    import sys
    import time
    from copy import deepcopy
    from pathlib import Path

    target, base, mode, scenario = sys.argv[1:]
    sys.path.insert(0, target)
    import plaino.process_readback as readback
    from plaino.process_tools import (
        AmbiguousLaunch, LocalProcessProvider, ProcessRequest, process_turn_observer, register_process_tools,
    )
    from plaino.responses import ResponsesClient
    from plaino.session import ToolObservations, TurnError, TurnRunner
    from plaino.store import TurnStore
    from plaino.streaming_store import DurableStreamingTurnError, DurableStreamingTurnRunner
    from plaino.tools import ToolRegistry

    assert Path(readback.__file__).is_relative_to(target)
    code = "with open('verified.txt', 'a', encoding='utf-8') as receipt: print('verified', file=receipt)\nprint('verified')"
    expected = ProcessRequest(sys.executable, ("-I", "-c", code), str(Path.cwd()), "replace", {}, 5, "", 0, 4096, 4096)
    launches, admissions = [], []
    client = ResponsesClient(base, timeout=5)
    state = 'turns.sqlite'

    def authorize(candidate):
        admissions.append(candidate)
        return candidate == expected and len(admissions) == 1

    class LostAcknowledgement(LocalProcessProvider):
        def launch(self, operation_id, captured):
            launches.append(operation_id)
            assert launches == ['verify-7'] and admissions == [expected] and captured == expected
            handle = super().launch(operation_id, captured)
            raise AmbiguousLaunch(handle)

    def blocked(runner, prompt):
        try:
            runner.run('chat', prompt, max_tool_rounds=1)
        except (TurnError, DurableStreamingTurnError) as error:
            assert error.code == 'needs_reconciliation', error
        else:
            raise AssertionError('unresolved verification allowed continuation')

    with LostAcknowledgement() as provider:
        observations = ToolObservations()
        registry = ToolRegistry(observe=process_turn_observer(observations))
        world = register_process_tools(registry, provider=provider, authorize=authorize)
        with TurnStore(state) as store:
            store.create_session('chat')
            runner_type = DurableStreamingTurnRunner if mode == 'stream' else TurnRunner
            blocked(runner_type(client, store=store, tools=registry, tool_observations=observations), 'Verify once')
        with TurnStore(state, read_only=True) as store:
            row, = store.recovery_page('chat', limit=1, max_effects=20, max_bytes=1_000_000)['rows']
        original = deepcopy(row)
        pending = {item['call_id']: item['effect_id'] for item in row['effects'] if item['status'] == 'unknown'}
        expected_ids = {'check-1'}
        if mode == 'stream':
            expected_ids.add(row['turn_id'] + ':publication')
        assert pending.keys() == expected_ids and row['status'] == 'needs_reconciliation'

        def compare(report):
            return readback.compare_process_readback(
                row, session_id='chat', turn_id=row['turn_id'], effect_id=pending['check-1'], call_id='check-1',
                expected_request=expected, expected_operation_id='verify-7', independent_report=report,
                max_effects=20, max_report_bytes=16384)

        fresh = ToolObservations()
        tools = ToolRegistry(observe=process_turn_observer(fresh))
        replacement = register_process_tools(tools, provider=provider, authorize=authorize)
        missing = compare(replacement.read_process('verify-7'))
        assert missing['process_state'] == 'unknown_operation' and missing['execution'] == 'unconfirmed'
        assert not missing['successful'] and not missing['effect_settled'] and not missing['retry_authorized']
        deadline = time.monotonic() + 5
        report = world.read_process('verify-7')
        while report['state'] != 'exited':
            assert time.monotonic() < deadline, report
            time.sleep(.01)
            report = world.read_process('verify-7')
        assert Path('verified.txt').read_text(encoding='utf-8') == 'verified\n'
        evidence = compare(report)
        assert evidence['execution'] == 'exited' and evidence['successful'] and evidence['exit_code'] == 0
        assert evidence['descendants_quiescent'] and evidence['stdout']['prefix'].strip() == 'verified'
        assert all(evidence[name]['eof'] and evidence[name]['complete'] for name in ('stdout', 'stderr'))
        assert evidence['original_observer_error'] == 'acceptance_unknown'
        assert not evidence['effect_settled'] and not evidence['retry_authorized'] and row == original
        other = register_process_tools(ToolRegistry(), provider=provider, authorize=lambda candidate: False)
        other.run_process('different', expected.executable, list(expected.argv), expected.cwd, 'replace', {},
                          5, '', 0, 4096, 4096)
        different = other.read_process('different')
        assert different['state'] == 'denied' and different['operation_id'] == 'different'
        try:
            compare(different)
        except ValueError:
            pass
        else:
            raise AssertionError('different operation was accepted')
        with TurnStore(state) as store:
            durable = DurableStreamingTurnRunner(client, store, tools=tools, tool_observations=fresh)
            blocked(TurnRunner(client, tools, store, tool_observations=fresh), 'Try direct')
            blocked(durable, 'Try streamed')
            assert not fresh.events() and not store.messages('chat')
            saved, = store.recovery_page('chat', limit=1, max_effects=20, max_bytes=1_000_000)['rows']
            assert saved == original
            print(missing['operation_id'], missing['process_state'], saved['status'])
            print(f"{evidence['operation_id']} exit={evidence['exit_code']} "
                  f"quiescent={str(evidence['descendants_quiescent']).lower()} pending={str('check-1' in pending).lower()}")
            if scenario == 'reconcile':
                durable.reconcile('chat', row['turn_id'], {
                    'effects': pending, 'readback': report, 'publication': 'not published',
                    'decision': 'Allow fresh work without replaying the verifier',
                })
                reconciled, = durable.recover('chat')
                assert reconciled['status'] == 'reconciled' and not store.messages('chat')
                for item in reconciled['effects']:
                    if item['effect_id'] in pending.values():
                        assert item['result']['evidence']['effects'] == pending
                result = durable.run('chat', 'New question')
                assert result.publication['messages'][-1]['content'] == 'New answer'
        assert launches == ['verify-7'] and admissions == [expected]


def _exercise_installed_readback(tmp_path, installed_cli, responses_server, mode, scenario='pending'):
    import sqlite3
    from contextlib import closing

    _, target = installed_cli
    base, requests, replies = responses_server
    code = "with open('verified.txt', 'a', encoding='utf-8') as receipt: print('verified', file=receipt)\nprint('verified')"
    arguments = dict(operation_id='verify-7', executable=sys.executable, argv=['-I', '-c', code], cwd=str(tmp_path),
                     environment_policy='replace', environment={}, timeout_seconds=5, stdin='', max_input_bytes=0,
                     max_stdout_bytes=4096, max_stderr_bytes=4096)
    events = stream_events()
    events[-1]['response']['output'] = [dict(type='function_call', id='item-1', status='completed',
                                            name='run_process', call_id='check-1', arguments=json.dumps(arguments))]
    replies.append(sse_reply(sse_wire(events)) if mode == 'stream' else events[-1]['response'])
    prompts = ['Verify once']
    if scenario == 'reconcile':
        successor = stream_events('New answer')
        successor[0]['response']['id'] = successor[-1]['response']['id'] = 'new-reply'
        replies.append(sse_reply(sse_wire(successor)))
        prompts.append('New question')
    script = inspect.getsource(_installed_readback_host) + '\n_installed_readback_host()'
    run = subprocess.run([sys.executable, '-I', '-S', '-B', '-W', 'error', '-c', script, str(target), base, mode, scenario],
                         cwd=tmp_path, capture_output=True, text=True, timeout=60,
                         creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    print(run.stdout, end='')
    assert run.returncode == 0 and not run.stderr, run.stderr
    assert 'verify-7 exit=0 quiescent=true pending=true' in run.stdout
    assert 'verify-7 unknown_operation needs_reconciliation' in run.stdout
    assert [request['path'] for request in requests] == ['/v1/responses'] * len(prompts)
    assert [request['body']['input'] for request in requests] == [[dict(role='user', content=text)] for text in prompts]
    assert all(request['body'].get('stream', False) is (mode == 'stream') for request in requests)
    assert (tmp_path / 'verified.txt').read_text(encoding='utf-8') == 'verified\n'
    with closing(sqlite3.connect((tmp_path / 'turns.sqlite').as_uri() + '?mode=ro', uri=True)) as database:
        unresolved = database.execute("SELECT count(*) FROM effects WHERE call_id='check-1' AND result_json IS NULL")
        assert unresolved.fetchone() == (int(scenario == 'pending'),)
        published = database.execute("SELECT count(*) FROM events WHERE kind='published'")
        assert published.fetchone() == (int(scenario == 'reconcile'),)


def test_lost_ack_exit_comparison(tmp_path, installed_cli, responses_server):
    _exercise_installed_readback(tmp_path, installed_cli, responses_server, 'stream')


def test_no_handle_no_clearance(tmp_path, installed_cli, responses_server):
    _exercise_installed_readback(tmp_path, installed_cli, responses_server, 'direct')


def test_owner_reconciles_all_unknowns_before_fresh_prompt(tmp_path, installed_cli, responses_server):
    _exercise_installed_readback(tmp_path, installed_cli, responses_server, 'stream', 'reconcile')
