"""Bind an approved UTF-8 file snapshot to one host-configured stdin verifier."""

from copy import deepcopy
from dataclasses import fields
import hashlib
import json
import re
from threading import Lock

from plaino.file_tools import ScopedFiles, _FileError, _parts
from plaino.process_tools import ProcessRequest, ProcessWorld, process_world_tool
from plaino.world_tools import WorldPreconditionError, WorldTool


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def file_verification_tool(files: ScopedFiles, world: ProcessWorld, *,
                           verifier: ProcessRequest, binding: str) -> WorldTool:
    """Select a trusted stdin consumer; configuration does no file or process I/O.

    Use WorldTools for grants and settlement. A direct caller must also consume
    settled(call, result); a serialized result alone does not settle a launch.
    The host owns the files, process provider, launch authority and their lifetime.
    """
    if not isinstance(files, ScopedFiles) or not isinstance(world, ProcessWorld):
        raise TypeError("select existing ScopedFiles and ProcessWorld owners")
    if not isinstance(verifier, ProcessRequest):
        raise TypeError("verifier must be an immutable ProcessRequest")
    if verifier.stdin != "" or verifier.environment_policy != "replace":
        raise ValueError("verifier requires empty stdin and a replacement environment")
    native_tool = process_world_tool(world, binding=binding)
    template = {item.name: getattr(verifier, item.name) for item in fields(verifier)}
    template["environment"] = dict(verifier.environment)
    template["argv"] = list(verifier.argv)
    configuration = {"binding": binding, "root": str(files._root),
                     "root_identity": files._root_identity,
                     "max_source_bytes": files._max_source_bytes,
                     "max_read_bytes": files._max_read_bytes, "verifier": template}
    identity = "file-verification:sha256:" + hashlib.sha256(_json(configuration).encode()).hexdigest()
    projections = {}
    lock = Lock()

    def preflight(operation_id, path, revision):
        native_tool.preflight(operation_id=operation_id, **template)
        try:
            _parts(path)
        except _FileError as error:
            raise WorldPreconditionError(error.code) from None
        if type(revision) is not str or re.fullmatch(r"sha256:[0-9a-f]{64}", revision) is None:
            raise WorldPreconditionError("invalid_arguments")

    def execute(operation_id, path, revision):
        preflight(operation_id, path, revision)
        arguments = {"operation_id": operation_id, "path": path, "revision": revision}
        output = {**arguments, "input_bytes": 0, "verified": False, "native": None, "error": None}
        request = None
        inspected = files.inspect_file(path)
        if "error" in inspected:
            output["error"] = inspected["error"]
        elif inspected["source"]["revision"] != revision:
            output["error"] = {"code": "stale_revision"}
        elif inspected["source"]["bytes"] > verifier.max_input_bytes:
            output["error"] = {"code": "input_too_large"}
        else:
            snapshot = files.read_file(path, revision, 0, inspected["source"]["characters"],
                                       min(verifier.max_input_bytes, files._max_read_bytes))
            if "error" in snapshot:
                output["error"] = snapshot["error"]
            else:
                raw = snapshot["text"].encode("utf-8")
                if (snapshot["source"]["revision"] != revision
                        or snapshot["start"] != 0 or snapshot["end"] != snapshot["source"]["characters"]
                        or snapshot["selected_bytes"] != len(raw) or snapshot["source"]["bytes"] != len(raw)
                        or "sha256:" + hashlib.sha256(raw).hexdigest() != revision
                        or len(raw) > verifier.max_input_bytes):
                    output["error"] = {"code": "incomplete_snapshot"}
                else:
                    request = {"operation_id": operation_id, **template, "stdin": snapshot["text"]}
                    output["input_bytes"] = len(raw)
                    output["native"] = native_tool.execute(**request)
                    native = output["native"]
                    process_call = {"type": "function_call", "call_id": operation_id,
                                    "name": "run_process", "arguments": _json(request)}
                    process_result = {"type": "function_call_output", "call_id": operation_id,
                                      "output": _json(native)}
                    output["verified"] = (native_tool.settled(process_call, process_result) is True
                                          and native.get("state") == "exited" and native.get("exit_code") == 0
                                          and native.get("input_complete") is True
                                          and native.get("input_bytes_written") == len(raw)
                                          and native.get("deadline_exceeded") is False
                                          and native.get("cancellation_requested") is False
                                          and native.get("stdout", {}).get("complete") is True
                                          and native.get("stderr", {}).get("complete") is True)
        with lock:
            projections[_json(arguments)] = (request, deepcopy(output))
        return output

    def settled(call, result):
        try:
            if (call["name"] != "verify_file" or result["type"] != "function_call_output"
                    or result["call_id"] != call["call_id"]):
                return False
            arguments = json.loads(call["arguments"])
            with lock:
                projection = projections.pop(_json(arguments), None)
            if projection is None:
                return False
            request, expected = projection
            output = json.loads(result["output"])
            if _json(output) != _json(expected):
                return False
            if request is None:
                return output["native"] is None and output["error"] is not None
            projected_call = {**call, "name": "run_process", "arguments": _json(request)}
            projected_result = {**result, "output": _json(output["native"])}
            return native_tool.settled(projected_call, projected_result)
        except (KeyError, TypeError, ValueError, RecursionError):
            return False

    parameters = {
        "type": "object", "additionalProperties": False,
        "required": ["operation_id", "path", "revision"],
        "properties": {
            "operation_id": {"type": "string"},
            "path": {"type": "string", "description": "Root-relative UTF-8 file; forward slashes only."},
            "revision": {"type": "string", "description": "Approved whole-file sha256: revision."},
        },
    }
    return WorldTool("verify_file", "Verify approved file bytes through a trusted bounded stdin consumer.",
                     parameters, "external", identity, preflight, execute, settled=settled)
