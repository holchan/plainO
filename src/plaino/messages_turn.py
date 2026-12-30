"""One synchronous Messages activation. The caller owns transport and progression."""

from functools import partial, partialmethod
import inspect
import json
import re
from types import WrapperDescriptorType
from typing import Protocol

from .providers import ProviderCapabilities, SnapshotLimits, UnsupportedCapability, _snapshot
from .responses import ResponsesProtocolError, ResponsesTransportError
from .tools import _schema

_TOOL_TURN = ProviderCapabilities({"user", "assistant"}, function_calls=True)
_INCOMPLETE = ("max_tokens", "stop_sequence", "pause_turn", "refusal", "model_context_window_exceeded")
_REPLY_FIELDS = {"type", "role", "id", "model", "content", "stop_reason", "stop_sequence", "usage",
                 "status", "error", "incomplete_details", "metadata", "request_id", "trace_id",
                 "container", "context_management", "service_tier"}

class MessagesClient(Protocol):
    def create(self, native_request: dict, /) -> dict: ...

def _check_create(target):
    """Check the effective call, not a partial override's unused wrapped function."""
    args, keywords, seen = ({},), {}, {}
    while id(target) not in seen:
        seen[id(target)] = target
        if inspect.ismethod(target):
            args, target = (target.__self__, *args), target.__func__
        elif inspect.isfunction(target):
            binding = getattr(target, "__partialmethod__", getattr(target, "_partialmethod", None))
            if not isinstance(binding, partialmethod):
                break
            args = (args[0], *binding.args, *args[1:])
            keywords, target = binding.keywords | keywords, binding.func
        else:
            method = inspect.getattr_static(type(target), "__call__", None)
            if method is partial.__call__ and isinstance(target, partial):
                args, keywords = (*target.args, *args), target.keywords | keywords
                target = target.func
            elif isinstance(method, (staticmethod, classmethod, partialmethod)) or inspect.isfunction(method):
                target = method.__get__(target, type(target))
            elif method is None or isinstance(method, WrapperDescriptorType):
                break
            else:
                target = method
    if (not callable(target) or inspect.iscoroutinefunction(target) or inspect.isgeneratorfunction(target)
            or inspect.isasyncgenfunction(target)):
        raise TypeError("client must provide a synchronous create")
    try:
        signature = inspect.signature(target, follow_wrapped=False)
    except (TypeError, ValueError):
        return
    signature.bind(*args, **keywords)

def _identity(value):
    return type(value) is str and bool(value.strip())

def _content_kind(blocks):
    if type(blocks) is not list or not blocks or any(type(block) is not dict for block in blocks):
        raise ValueError
    tool_count = 0
    for block in blocks:
        if set(block) == {"type", "text"} and block["type"] == "text" and type(block["text"]) is str:
            continue
        if (set(block) != {"type", "id", "name", "input"} or block["type"] != "tool_use"
                or not _identity(block["id"]) or not _identity(block["name"]) or type(block["input"]) is not dict):
            raise ValueError
        tool_count += 1
        if tool_count > 1:
            raise ValueError
    return "tool_use" if tool_count else "end_turn"

def _definitions(tools):
    selected = {}
    for tool in tools:
        if (type(tool) is not dict or tool.get("type") != "function"
                or tool.keys() - {"type", "name", "description", "parameters", "strict"}
                or tool.get("strict", False) is not False):
            raise UnsupportedCapability("tool_definition")
        name, schema = tool.get("name"), tool.get("parameters")
        if (not _identity(name) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name)
                or name in selected or not _identity(tool.get("description"))
                or type(schema) is not dict or schema.get("type") != "object"):
            raise ValueError("Invalid Messages function definition")
        _schema(schema)
        selected[name] = {"name": name, "description": tool["description"], "input_schema": schema}
    return list(selected.values())

def _message(item, roles):
    if (type(item) is not dict or item.get("type", "message") != "message"
            or item.keys() - {"role", "type", "content"}):
        raise UnsupportedCapability("input_type")
    if type(item.get("role")) is not str or item["role"] not in roles:
        raise UnsupportedCapability("message_roles")
    parts = item.get("content")
    if type(parts) is str:
        parts = [{"type": "input_text", "text": parts}]
    if type(parts) is not list or not parts or any(
        type(part) is not dict or set(part) != {"type", "text"}
        or part["type"] != "input_text" or type(part["text"]) is not str for part in parts
    ):
        raise UnsupportedCapability("content_type")
    return {"role": item["role"], "content": [{"type": "text", "text": part["text"]} for part in parts]}

class MessagesTurn:
    """Use a fresh instance per serialized turn, including its optional tool result."""

    def __init__(self, client: MessagesClient, *, capabilities: ProviderCapabilities,
                 max_tokens: int, request_limits: SnapshotLimits = SnapshotLimits(),
                 result_limits: SnapshotLimits = SnapshotLimits(), namespace: str | None = None):
        if type(max_tokens) is not int or max_tokens <= 0:
            raise ValueError("max_tokens must be a positive integer")
        if not all(isinstance(limit, SnapshotLimits) for limit in (request_limits, result_limits)):
            raise TypeError("request_limits and result_limits must be SnapshotLimits")
        if not isinstance(capabilities, ProviderCapabilities):
            raise TypeError("capabilities must be ProviderCapabilities")
        if namespace is not None:
            if type(namespace) is not str or len(namespace) > 128 or not namespace.strip():
                raise ValueError("namespace requires nonblank text of at most 128 characters")
            namespace = _snapshot(namespace, result_limits)
        self._namespace = namespace
        ProviderCapabilities({"user", "assistant"}, instructions=True, function_calls=True,
                             usage=True).require(capabilities)
        if capabilities.function_calls:
            capabilities.require(_TOOL_TURN)
        self._create = getattr(client, "create", None)
        _check_create(self._create)
        self._capabilities = capabilities
        self._max_tokens = max_tokens
        self._request_limits, self._result_limits = request_limits, result_limits
        self._started, self._pending = False, None

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._capabilities

    @property
    def namespace(self) -> str | None:
        return self._namespace

    def journal_call_id(self, native_call_id: str) -> str:
        """Look up a journal identity without granting or submitting anything."""
        native = _snapshot(native_call_id, self._result_limits)
        if not _identity(native):
            raise ValueError("native call_id must be nonblank text")
        if self.namespace is None:
            return native
        projected = f"plaino:v1:{self.namespace.encode().hex()}:{native.encode().hex()}"
        return _snapshot(projected, self._result_limits)

    def require(self, required: ProviderCapabilities) -> None:
        self.capabilities.require(required)

    def validate_request(self, payload: dict, *, streaming: bool = False) -> dict:
        """Admit both representations without consuming the activation."""
        if streaming is not False:
            raise UnsupportedCapability("streaming")
        return self._prepare(payload)[0]

    def _prepare(self, payload):
        request = _snapshot(payload, self._request_limits)
        if type(request) is not dict or not _identity(request.get("model")):
            raise ValueError("Messages requires an explicit model")
        if request.keys() - {"model", "input", "instructions", "tools", "previous_response_id", "stream"}:
            raise UnsupportedCapability("request_field")
        if request.get("stream", False) is not False:
            raise UnsupportedCapability("streaming")
        if self._started:
            native = self._continue(request)
        else:
            if "previous_response_id" in request:
                raise UnsupportedCapability("previous_response_id")
            inputs = request.get("input")
            if type(inputs) is str:
                inputs = [{"role": "user", "content": inputs}]
            if type(inputs) is not list or not inputs or type(request.get("tools", [])) is not list:
                raise ValueError("Invalid Messages inputs or tools")
            native = {"model": request["model"], "max_tokens": self._max_tokens,
                      "messages": [_message(item, self.capabilities.message_roles) for item in inputs]}
            if "instructions" in request:
                self.require(ProviderCapabilities(instructions=True))
                if type(request["instructions"]) is not str:
                    raise ValueError("instructions must be a string")
                native["system"] = request["instructions"]
            if request.get("tools"):
                self.require(_TOOL_TURN)
                native["tools"] = _definitions(request["tools"])
        return request, native, _snapshot(native, self._request_limits)

    def _continue(self, request):
        if self._pending is None:
            raise ValueError("Messages activation already spent")
        binding, prefix, parent, blocks = self._pending
        call, = (block for block in blocks if block["type"] == "tool_use")
        inputs = request.get("input")
        if (request.get("previous_response_id") != parent or self._binding(request) != binding
                or type(inputs) is not list or len(inputs) != 1 or type(inputs[0]) is not dict
                or set(inputs[0]) != {"type", "call_id", "output"}
                or inputs[0]["type"] != "function_call_output"
                or inputs[0]["call_id"] != self.journal_call_id(call["id"])
                or type(inputs[0]["output"]) is not str):
            raise ValueError("Mismatched Messages continuation")
        result = {"type": "tool_result", "tool_use_id": call["id"], "content": inputs[0]["output"]}
        return {**prefix, "messages": [*prefix["messages"], {"role": "assistant", "content": blocks},
                                      {"role": "user", "content": [result]}]}

    @staticmethod
    def _binding(request):
        fields = {key: request[key] for key in ("model", "instructions", "tools") if key in request}
        return json.dumps(fields, sort_keys=True, allow_nan=False)

    def create(self, payload: dict) -> dict:
        request, native, wire = self._prepare(payload)
        self._started, self._pending = True, None
        try:
            reply = self._create(wire)
        except Exception:
            raise ResponsesTransportError("Messages request outcome is unknown") from None
        if inspect.iscoroutine(reply) and inspect.getcoroutinestate(reply) == inspect.CORO_CREATED:
            reply.close()
        try:
            raw = _snapshot(reply, self._result_limits)
            result = self._decode(raw, native, request.get("previous_response_id"))
            detached = _snapshot(result, self._result_limits)
            if raw["stop_reason"] == "tool_use":
                self._pending = self._binding(request), native, raw["id"], raw["content"]
            return detached
        except (ValueError, TypeError, KeyError, RecursionError):
            raise ResponsesProtocolError("Invalid Messages response") from None

    def _decode(self, raw, native, parent):
        if (type(raw) is not dict or raw.get("type") != "message" or raw.get("role") != "assistant"
                or not _identity(raw.get("id")) or raw["id"] == parent or not _identity(raw.get("model"))
                or raw.get("error") is not None or raw.keys() - _REPLY_FIELDS):
            raise ValueError
        blocks, reason = raw["content"], raw["stop_reason"]
        kind = _content_kind(blocks)
        status = "incomplete" if reason in _INCOMPLETE else "completed"
        sequence = raw.get("stop_sequence")
        matched = type(sequence) is str if reason == "stop_sequence" else sequence is None
        if (not matched or raw.get("status", status) != status or (status == "completed" and reason != kind)
                or (raw.get("incomplete_details") is not None and (
                    status != "incomplete" or raw["incomplete_details"] != {"reason": reason}))):
            raise ValueError
        result = {"id": raw["id"], "status": status, "output": [], "provider_evidence": raw}
        if self.namespace is not None:
            result.update(provider_namespace=self.namespace, native_call_ids={}, model=raw["model"])
        if reason == "end_turn":
            content = [{"type": "output_text", "text": block["text"]} for block in blocks]
            result["output"].append({"type": "message", "role": "assistant", "status": "completed",
                                     "content": content})
        elif reason == "tool_use":
            call, = (block for block in blocks if block["type"] == "tool_use")
            if parent is not None or call["name"] not in [tool["name"] for tool in native.get("tools", [])]:
                raise ValueError
            journal_id = self.journal_call_id(call["id"])
            if self.namespace is not None:
                result["native_call_ids"][journal_id] = call["id"]
            for block in blocks:
                if block["type"] == "text":
                    result["output"].append({"type": "message", "role": "assistant", "status": "completed",
                                             "content": [{"type": "output_text", "text": block["text"]}]})
                else:
                    result["output"].append({"type": "function_call", "call_id": journal_id, "name": block["name"],
                                             "arguments": json.dumps(block["input"], allow_nan=False,
                                                                     separators=(",", ":"))})
        else:
            result["incomplete_details"] = {"reason": reason}
        if raw.get("usage") is not None:
            if type(raw["usage"]) is not dict:
                raise ValueError
            usage = {key: raw["usage"][key] for key in ("input_tokens", "output_tokens") if key in raw["usage"]}
            if (any(type(count) is not int or count < 0 for count in usage.values())
                    or usage.get("output_tokens", 0) > self._max_tokens):
                raise ValueError
            if self.capabilities.usage:
                result["usage"] = usage
        return result
