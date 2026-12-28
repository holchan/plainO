"""Read-only comparison of a pending process call with its original owner."""

from __future__ import annotations

import base64
import json
import math
from typing import Any, Mapping

from plaino.process_tools import ProcessRequest
from plaino.recovery import inspect_pending_dispatch


_REPORT_FIELDS = {
    "operation_id", "state", "error", "exit_code", "direct_child_exited", "descendants_quiescent",
    "cancellation_requested", "deadline_exceeded", "stdout", "stderr", "input_bytes_written", "input_complete",
}


def _unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON field")
    return result


def _decode_json(value: str, limit: int) -> dict[str, Any]:
    if len(value.encode('utf-8')) > limit:
        raise ValueError('process evidence exceeds max_report_bytes')
    try:
        decoded = json.loads(value, object_pairs_hook=_unique_fields)
    except (json.JSONDecodeError, RecursionError):
        raise ValueError('invalid process JSON') from None
    if type(decoded) is not dict:
        raise ValueError('expected process JSON object')
    return decoded


def _request_mapping(request: ProcessRequest, operation_id: str) -> dict[str, Any]:
    return {
        "operation_id": operation_id, "executable": request.executable, "argv": list(request.argv),
        "cwd": request.cwd, "environment_policy": request.environment_policy,
        "environment": dict(request.environment), "timeout_seconds": request.timeout_seconds,
        "stdin": request.stdin, "max_input_bytes": request.max_input_bytes,
        "max_stdout_bytes": request.max_stdout_bytes, "max_stderr_bytes": request.max_stderr_bytes,
    }


def _same_json(left: Any, right: Any) -> bool:
    if type(left) is not type(right):
        return False
    if type(left) is dict:
        return left.keys() == right.keys() and all(_same_json(value, right[key]) for key, value in left.items())
    if type(left) is list:
        return len(left) == len(right) and all(_same_json(first, second) for first, second in zip(left, right))
    return left == right


def _capture(report: Any, *, limit: int, name: str) -> dict[str, Any]:
    if type(report) is not dict or set(report) != {
        "base64", "retained_bytes", "observed_bytes", "truncated", "eof", "complete",
    }:
        raise ValueError(f"invalid {name} capture")
    if (type(report["base64"]) is not str or type(report["retained_bytes"]) is not int
            or type(report["observed_bytes"]) is not int or type(report["truncated"]) is not bool
            or type(report["eof"]) is not bool or type(report["complete"]) is not bool):
        raise ValueError(f"invalid {name} capture types")
    try:
        data = base64.b64decode(report["base64"], validate=True)
    except ValueError:
        raise ValueError(f"invalid {name} capture encoding") from None
    if (len(data) > limit or base64.b64encode(data).decode('ascii') != report['base64']
            or report["retained_bytes"] != len(data)
            or report["observed_bytes"] < len(data)
            or report["truncated"] != (report["observed_bytes"] > len(data))
            or report["complete"] != (report["eof"] and report["observed_bytes"] == len(data))):
        raise ValueError(f"inconsistent {name} capture")
    return {"retained_bytes": len(data), "observed_bytes": report["observed_bytes"],
            "eof": report["eof"], "complete": report["complete"], "truncated": report["truncated"],
            "prefix": data.decode("utf-8", errors="replace"), "data": data}


def _snapshot(value: Mapping[str, Any], limit: int) -> dict:
    """Bound traversal and scalar sizes before encoding a detached JSON object."""
    remaining = limit
    nodes = 200_000

    def copy(item, depth):
        nonlocal remaining, nodes
        nodes -= 1
        if depth > 64 or nodes < 0 or remaining < 1:
            raise ValueError("process evidence exceeds bounds")
        remaining -= 1
        if type(item) is str:
            if len(item) > remaining:
                raise ValueError("process evidence exceeds bounds")
            byte_size = 0
            for character in item:
                codepoint = ord(character)
                byte_size += 1 if codepoint < 128 else 2 if codepoint < 2048 else 3 if codepoint < 65536 else 4
                if byte_size > remaining:
                    raise ValueError("process evidence exceeds bounds")
            remaining -= byte_size
            return item
        if item is None or type(item) is bool:
            return item
        if type(item) is int and item.bit_length() <= 4096:
            return item
        if type(item) is float and math.isfinite(item):
            return item
        if type(item) is list:
            return [copy(child, depth + 1) for child in item]
        if isinstance(item, Mapping):
            result = {}
            for key in item:
                if type(key) is not str or copy(key, depth + 1) in result:
                    raise ValueError("invalid process evidence field")
                result[key] = copy(item[key], depth + 1)
            return result
        raise ValueError("invalid process evidence value")

    if not isinstance(value, Mapping):
        raise ValueError("expected process evidence object")
    try:
        result = copy(value, 0)
        encoder = json.JSONEncoder(ensure_ascii=False, separators=(',', ':'))
        for chunk in encoder.iterencode(result):
            limit -= len(chunk.encode('utf-8'))
            if limit < 0:
                raise ValueError("process evidence exceeds byte limit")
        return result
    except (UnicodeError, RecursionError, KeyError):
        raise ValueError("invalid process evidence") from None


def _project_observer_failure(row: dict, turn_id: str, effect_id: str) -> dict:
    """Project only the known observer extension on the detached row."""
    diagnostic_id = f"{turn_id}:dispatch:{effect_id}"
    matches = [effect for effect in row['effects']
               if type(effect) is dict and effect.get('call_id') == diagnostic_id]
    if len(matches) != 1:
        raise ValueError('expected one linked dispatch observation')
    effect = matches[0]
    call = effect.get('tool_call')
    arguments = call.get('arguments') if type(call) is dict else None
    evidence = effect.get('result')
    if (type(evidence) is not dict or type(arguments) is not dict or set(call) != {'type', 'call_id', 'name', 'arguments'}
            or set(arguments) != {'effect_id', 'observation'}
            or not _same_json(arguments['observation'], evidence)):
        raise ValueError('invalid or mismatched dispatch observation')
    streamed = set(evidence) == {'result', 'dispatch'}
    terminal = evidence['dispatch'] if streamed else evidence
    if (type(terminal) is not dict or set(terminal) != {
            'phase', 'handler_started', 'call', 'result', 'registry_observation'}
            or terminal['phase'] != 'failed' or terminal['handler_started'] is not True
            or type(terminal['result']) is not dict or set(terminal['result']) != {'type', 'call_id', 'output'}
            or (streamed and not _same_json(evidence['result'], terminal['result']))):
        raise ValueError('invalid process observer failure')
    registry = terminal['registry_observation']
    if (type(registry) is not dict or set(registry) != {'phase', 'handler_started', 'call', 'result'}
            or registry['phase'] != 'completed' or registry['handler_started'] is not True
            or not _same_json(registry['call'], terminal['call'])
            or not _same_json(registry['result'], terminal['result'])):
        raise ValueError('inconsistent process observer failure')
    for diagnostic in (evidence, arguments['observation']):
        projection = diagnostic['dispatch'] if streamed else diagnostic
        del projection['registry_observation']
    return registry


def _validate_report(report: dict, request: ProcessRequest, operation_id: str) -> dict:
    if (set(report) != _REPORT_FIELDS or report['operation_id'] != operation_id
            or report['state'] not in ('denied', 'launch_failed', 'cancelled_before_launch', 'unknown', 'running', 'exited')
            or type(report['direct_child_exited']) is not bool
            or (report['exit_code'] is not None and type(report['exit_code']) is not int)
            or report['direct_child_exited'] != (report['exit_code'] is not None)
            or type(report['descendants_quiescent']) not in (bool, type(None))
            or type(report['cancellation_requested']) is not bool or type(report['deadline_exceeded']) is not bool
            or (report['deadline_exceeded'] and not report['cancellation_requested'])
            or type(report['input_bytes_written']) is not int or type(report['input_complete']) is not bool):
        raise ValueError('invalid process facts')
    if report['error'] is not None and (report['state'] != 'unknown' or report['error'] not in (
            'acceptance_unknown', 'readback_unknown', 'completion_unknown', 'cancellation_unknown')):
        raise ValueError('inconsistent process error')
    size = len(request.stdin.encode('utf-8'))
    if not 0 <= report['input_bytes_written'] <= size or (report['input_complete'] and report['input_bytes_written'] != size):
        raise ValueError('invalid process input progress')
    return {name: _capture(report[name], limit=limit, name=name) for name, limit in (
        ('stdout', request.max_stdout_bytes), ('stderr', request.max_stderr_bytes))}


def _check_progress(original: dict, report: dict, previous: dict, current: dict) -> None:
    for name, before in previous.items():
        after = current[name]
        if (after['observed_bytes'] < before['observed_bytes'] or not after['data'].startswith(before['data'])
                or (before['eof'] and (not after['eof'] or after['observed_bytes'] != before['observed_bytes']))):
            raise ValueError('independent process output regressed')
    if ((original['direct_child_exited'] and report['exit_code'] != original['exit_code'])
            or original['input_bytes_written'] > report['input_bytes_written']
            or any(original[key] is True and report[key] is not True for key in (
                'descendants_quiescent', 'input_complete', 'deadline_exceeded', 'cancellation_requested'))):
        raise ValueError('independent process facts regressed')


def compare_process_readback(
    recovery_row: Mapping[str, Any], *, session_id: str, turn_id: str, effect_id: str, call_id: str,
    expected_request: ProcessRequest, expected_operation_id: str, independent_report: Mapping[str, Any],
    max_effects: int, max_report_bytes: int,
) -> dict[str, Any]:
    """Compare caller-authenticated process facts without settling, publishing or retrying."""
    if not isinstance(expected_request, ProcessRequest):
        raise TypeError('expected_request must be a ProcessRequest')
    if type(max_effects) is not int or not 1 <= max_effects <= 256:
        raise ValueError('max_effects must be between 1 and 256')
    if type(max_report_bytes) is not int or not 1 <= max_report_bytes <= 1_048_576:
        raise ValueError('max_report_bytes must be between 1 and 1048576')
    if (any(type(identity) is not str or not identity or len(identity) > max_report_bytes or '\0' in identity
            for identity in (session_id, turn_id, effect_id, call_id, expected_operation_id))
            or len(expected_operation_id) > 128):
        raise ValueError('invalid process selection')
    if not isinstance(recovery_row, Mapping) or type(recovery_row.get('effects')) is not list:
        raise TypeError('expected a complete recovery page row')
    if len(recovery_row['effects']) > max_effects:
        raise ValueError('recovery row exceeds max_effects')
    row = _snapshot(recovery_row, 16_777_216)
    registry = _project_observer_failure(row, turn_id, effect_id)
    pending = inspect_pending_dispatch(
        row, session_id=session_id, turn_id=turn_id, effect_id=effect_id, max_effects=max_effects,
    )
    if pending.call_id != call_id or pending.tool_call.get('name') != 'run_process':
        raise ValueError('selected call is not the requested pending run_process')
    captured = {key: pending.tool_call[key] for key in ('call_id', 'name', 'arguments')}
    if not (_same_json(registry['call'], captured) or _same_json(registry['call'], pending.tool_call)):
        raise ValueError('inconsistent process call')
    arguments = _decode_json(captured['arguments'], max_report_bytes)
    if not _same_json(arguments, _request_mapping(expected_request, expected_operation_id)):
        raise ValueError('pending request does not match the exact authorized request')
    original = _decode_json(registry['result']['output'], max_report_bytes)
    if (original.get('state') != 'unknown' or original.get('error') is None
            or original.get('operation_id') != expected_operation_id):
        raise ValueError('original report does not identify the pending unknown operation')
    previous = _validate_report(original, expected_request, expected_operation_id)
    report = _snapshot(independent_report, max_report_bytes)
    evidence = dict(session_id=session_id, turn_id=turn_id, effect_id=effect_id, call_id=call_id,
                    diagnostic_effect_id=pending.diagnostic_effect_id, operation_id=expected_operation_id,
                    observer_phase=pending.phase, registry_phase=registry['phase'],
                    original_observer_state=original['state'], original_observer_error=original['error'],
                    effect_settled=False, retry_authorized=False)
    if report == {'error': {'code': 'unknown_operation', 'message': 'No retained operation handle.'}}:
        return dict(evidence, process_state='unknown_operation', execution='unconfirmed', successful=False,
                    exit_code=None, observed_exit_code=None, direct_child_exited=None, descendants_quiescent=None,
                    stdout=None, stderr=None, input_bytes_written=None, input_complete=None,
                    deadline_exceeded=None, cancellation_requested=None)
    current = _validate_report(report, expected_request, expected_operation_id)
    _check_progress(original, report, previous, current)
    exited = (report['state'] == 'exited' and report['direct_child_exited'] and report['descendants_quiescent'] is True
              and all(stream['eof'] for stream in current.values()))
    for stream in current.values():
        del stream['data']
    return dict(evidence, process_state=report['state'], execution='exited' if exited else 'unconfirmed',
                exit_code=report['exit_code'] if exited else None, observed_exit_code=report['exit_code'],
                successful=exited and report['exit_code'] == 0, direct_child_exited=report['direct_child_exited'],
                descendants_quiescent=report['descendants_quiescent'], input_bytes_written=report['input_bytes_written'],
                input_complete=report['input_complete'], deadline_exceeded=report['deadline_exceeded'],
                cancellation_requested=report['cancellation_requested'], **current)


__all__ = ['compare_process_readback']
