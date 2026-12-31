"""Synchronous Cohere v2 text conversion for a caller-owned transport."""

import inspect
import json
from typing import Protocol

from plaino.providers import ProviderCapabilities, SnapshotLimits, UnsupportedCapability
from plaino.responses import ResponsesProtocolError, ResponsesTransportError


class CohereChatClient(Protocol):
    """Send one native request and return the decoded JSON object."""

    def create(self, native_request: dict) -> dict: ...


def _snapshot(value, limits):
    """Detach finite JSON, charging each occurrence at its default ASCII JSON size."""
    remaining = limits.max_bytes
    occurrences = limits.max_occurrences
    active = set()

    def charge(size):
        nonlocal remaining
        remaining -= size
        if remaining < 0:
            raise ValueError

    def copy(item, depth):
        nonlocal occurrences
        occurrences -= 1
        if occurrences < 0 or depth > limits.max_depth:
            raise ValueError
        kind = type(item)
        if kind in (dict, list):
            width = len(item) * (2 if kind is dict else 1)
            if id(item) in active or width > occurrences:
                raise ValueError
            active.add(id(item))
            charge(2 + 2 * max(0, width - 1))
            if kind is list:
                result = [copy(child, depth + 1) for child in item]
            else:
                result = {}
                for key, child in item.items():
                    if type(key) is not str:
                        raise ValueError
                    name = copy(key, depth + 1)
                    result[name] = copy(child, depth + 1)
            active.remove(id(item))
            return result
        if kind is str:
            charge(2)
            if len(item) > remaining:
                raise ValueError
            for offset in range(0, len(item), 1024):
                chunk = item[offset:offset + 1024]
                chunk.encode("utf-8")
                charge(len(json.dumps(chunk)) - 2)
        elif kind in (int, float, bool, type(None)):
            if kind is int and item.bit_length() > remaining * 4:
                raise ValueError
            charge(len(json.dumps(item, allow_nan=False)))
        else:
            raise ValueError
        return item

    return copy(value, 0)


def _parts(value, source, target):
    if type(value) is not list or not value:
        raise ValueError
    parts = []
    for part in value:
        if (type(part) is not dict or part.keys() != {"type", "text"}
                or part["type"] != source or type(part["text"]) is not str):
            raise ValueError
        parts.append({"type": target, "text": part["text"]})
    return parts


class CohereChatProvider:
    """Adapt one plainO request to one non-streaming Cohere v2 chat request."""

    def __init__(self, client: CohereChatClient, *, capabilities: ProviderCapabilities,
                 request_limits: SnapshotLimits = SnapshotLimits(),
                 result_limits: SnapshotLimits = SnapshotLimits()):
        ProviderCapabilities(message_roles={"user", "assistant"}, instructions=True,
                             usage=True).require(capabilities)
        if not all(isinstance(limit, SnapshotLimits) for limit in (request_limits, result_limits)):
            raise TypeError("request_limits and result_limits must be SnapshotLimits")
        create = getattr(client, "create", None)
        if not callable(create) or any(
            check(candidate) for candidate in (create, getattr(create, "__call__", None))
            for check in (inspect.iscoroutinefunction, inspect.isgeneratorfunction, inspect.isasyncgenfunction)
        ):
            raise TypeError("client must provide synchronous create(native_request)")
        self._create = create
        self._capabilities = capabilities
        self._request_limits = request_limits
        self._result_limits = result_limits

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._capabilities

    def require(self, required: ProviderCapabilities) -> None:
        self.capabilities.require(required)

    def validate_request(self, payload: dict, *, streaming: bool = False) -> dict:
        """Admit both request shapes without submission; return a detached public request."""
        if type(streaming) is not bool:
            raise ValueError("streaming must be a bool")
        if streaming:
            raise UnsupportedCapability("streaming")
        request, _ = self._prepare(payload)
        return request

    def _prepare(self, payload):
        try:
            request = _snapshot(payload, self._request_limits)
            native = self._encode(request)
            return request, _snapshot(native, self._request_limits)
        except UnsupportedCapability:
            raise
        except (ValueError, TypeError, RecursionError):
            raise ValueError("Invalid Cohere v2 chat request") from None

    def _encode(self, request):
        if type(request) is not dict or type(request.get("model")) is not str or not request["model"].strip():
            raise ValueError
        if "previous_response_id" in request:
            raise UnsupportedCapability("previous_response_id")
        if request.keys() - {"model", "input", "instructions", "tools", "stream"}:
            raise UnsupportedCapability("request_field")
        if request.get("stream", False) is not False:
            raise UnsupportedCapability("streaming")
        if request.get("tools", []) != []:
            raise UnsupportedCapability("function_calls")
        messages = []
        if "instructions" in request:
            if not self.capabilities.instructions:
                raise UnsupportedCapability("instructions")
            if type(request["instructions"]) is not str:
                raise ValueError
            messages.append({"role": "system", "content": request["instructions"]})
        inputs = request.get("input")
        if type(inputs) is str:
            inputs = [{"role": "user", "content": inputs}]
        if type(inputs) is not list or not inputs:
            raise ValueError
        for item in inputs:
            if type(item) is not dict:
                raise ValueError
            if item.get("type", "message") != "message":
                raise UnsupportedCapability("input_type")
            if item.keys() - {"role", "content", "type"}:
                raise UnsupportedCapability("message_field")
            role = item.get("role")
            if role not in self.capabilities.message_roles:
                raise UnsupportedCapability("message_roles")
            content = item.get("content")
            if type(content) is not str:
                try:
                    content = _parts(content, "input_text", "text")
                except ValueError:
                    raise UnsupportedCapability("content_type") from None
            messages.append({"role": role, "content": content})
        return {"model": request["model"], "messages": messages, "stream": False}

    def create(self, payload: dict) -> dict:
        _, native = self._prepare(payload)
        try:
            raw = self._create(native)
        except Exception:
            raise ResponsesTransportError("Cohere v2 chat outcome is unknown") from None
        if type(raw) is not dict:
            if inspect.iscoroutine(raw) and inspect.getcoroutinestate(raw) == inspect.CORO_CREATED:
                raw.close()
            raise ResponsesProtocolError("Invalid Cohere v2 chat response")
        try:
            return _decode(_snapshot(raw, self._result_limits))
        except (ValueError, TypeError, RecursionError):
            raise ResponsesProtocolError("Invalid Cohere v2 chat response") from None


def _reported_tokens(usage):
    if usage is None:
        return {}
    if type(usage) is not dict:
        raise ValueError
    tokens = usage.get("tokens")
    if tokens is None:
        return {}
    if type(tokens) is not dict:
        raise ValueError
    counters = {}
    for name in ("input_tokens", "output_tokens"):
        if name in tokens:
            if type(tokens[name]) is not int or tokens[name] < 0:
                raise ValueError
            counters[name] = tokens[name]
    return counters


def _decode(raw):
    if raw.get("previous_response_id") is not None:
        raise ValueError
    identity, reason, message = raw.get("id"), raw.get("finish_reason"), raw.get("message")
    if type(identity) is not str or not identity.strip() or reason not in ("COMPLETE", "MAX_TOKENS"):
        raise ValueError
    conflicting = {"choices", "output", "messages", "tool_calls", "function_call", "tool_plan",
                   "status", "response_id", "generations", "text", "content"}
    if raw.get("error") is not None or raw.keys() & conflicting:
        raise ValueError
    if type(message) is not dict or message.get("role") != "assistant":
        raise ValueError
    if message.keys() - {"role", "content", "citations", "tool_calls", "tool_plan"}:
        raise ValueError
    if message.get("tool_calls") not in (None, []) or message.get("tool_plan") is not None:
        raise ValueError
    status = "completed" if reason == "COMPLETE" else "incomplete"
    blocks = message.get("content")
    if reason == "MAX_TOKENS" and blocks == []:
        output = []
    else:
        content = _parts(blocks, "text", "output_text")
        output = [{"type": "message", "role": "assistant", "status": status, "content": content}]
    result = {"id": identity, "status": status, "output": output, "provider_evidence": raw}
    if status == "incomplete":
        result["incomplete_details"] = {"reason": reason}
    counters = _reported_tokens(raw.get("usage"))
    if counters:
        result["usage"] = counters
    return result
