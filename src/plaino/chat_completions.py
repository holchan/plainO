"""Bounded, synchronous text conversion for an explicitly injected native client."""

from __future__ import annotations

import inspect
import json
import math
from typing import Protocol

from plaino.providers import ProviderCapabilities, SnapshotLimits, UnsupportedCapability
from plaino.responses import ResponsesProtocolError, ResponsesTransportError


class ChatCompletionsClient(Protocol):
    """Transport is caller-owned; return a decoded JSON object synchronously."""

    def create(self, native_request: dict) -> dict: ...


def _snapshot(value, limits):
    # Admit the expanded JSON spelling before copying. Keys and aliases count
    # again; iterators keep traversal memory proportional to depth, not width.
    def members(item):
        for key, child in item.items():
            if type(key) is not str:
                raise ValueError
            yield key
            yield child

    count = size = 0

    def charge(amount):
        nonlocal size
        size += amount
        if size > limits.max_bytes:
            raise ValueError

    active = set()
    stack = [(iter((value,)), 0, None)]
    while stack:
        children, depth, identity = stack[-1]
        try:
            item = next(children)
        except StopIteration:
            stack.pop()
            if identity is not None:
                active.remove(identity)
            continue
        count += 1
        if count > limits.max_occurrences or depth > limits.max_depth:
            raise ValueError
        kind = type(item)
        if kind in (dict, list):
            identity = id(item)
            if identity in active:
                raise ValueError
            width = len(item) * (2 if kind is dict else 1)
            if width > limits.max_occurrences - count:
                raise ValueError
            # Brackets/braces, comma-space separators and colon-space pairs.
            charge(2 + max(0, len(item) - 1) * 2 + (len(item) * 2 if kind is dict else 0))
            active.add(identity)
            stack.append((members(item) if kind is dict else iter(item), depth + 1, identity))
        elif kind is str:
            # Every character costs at least one encoded byte. Bound escaping
            # work by the remaining aggregate allowance plus one fixed chunk.
            if len(item) + 2 > limits.max_bytes - size:
                raise ValueError
            charge(2)
            for start in range(0, len(item), 1024):
                chunk = item[start:start + 1024]
                if any(0xD800 <= ord(c) <= 0xDFFF for c in chunk):
                    raise ValueError
                charge(len(json.dumps(chunk, ensure_ascii=True)) - 2)
        elif kind in (int, float, bool, type(None)):
            if kind is float and not math.isfinite(item):
                raise ValueError
            if kind is int and (item.bit_length() - 1) * 3 // 10 + 1 > limits.max_bytes - size:
                raise ValueError
            charge(len(json.dumps(item, allow_nan=False)))
        else:
            raise ValueError
    # Only admitted graphs reach serialization; its ASCII spelling is bounded.
    return json.loads(json.dumps(value, ensure_ascii=True, allow_nan=False))


def _identity(value):
    return type(value) is str and bool(value.strip())


class ChatCompletionsProvider:
    """Create-only Chat Completions adapter for the public Responses turn shape.

    No continuation, tools, streaming, cancellation or inspection is implemented.
    Separate instructions use only the explicitly declared native role.
    include_usage_details opts into reported total and reasoning token counters.
    """

    def __init__(self, client: ChatCompletionsClient, *, capabilities: ProviderCapabilities,
                 instruction_role: str, request_limits: SnapshotLimits = SnapshotLimits(),
                 result_limits: SnapshotLimits = SnapshotLimits(),
                 include_usage_details: bool = False):
        if type(include_usage_details) is not bool:
            raise TypeError("include_usage_details must be a bool")
        if not isinstance(capabilities, ProviderCapabilities):
            raise TypeError("capabilities must be ProviderCapabilities")
        if instruction_role not in ("system", "developer"):
            raise ValueError("instruction_role must be system or developer")
        if capabilities.instructions and instruction_role not in capabilities.message_roles:
            raise ValueError("instruction_role must be declared in message_roles")
        for flag in ("streaming", "function_calls", "cancellation", "outcome_inspection"):
            if getattr(capabilities, flag):
                raise UnsupportedCapability(flag)
        if not all(isinstance(limit, SnapshotLimits) for limit in (request_limits, result_limits)):
            raise TypeError("request_limits and result_limits must be SnapshotLimits")
        create = getattr(client, "create", None)
        if not callable(create) or any(
            check(candidate) for candidate in (create, getattr(create, "__call__", None))
            for check in (inspect.iscoroutinefunction, inspect.isgeneratorfunction, inspect.isasyncgenfunction)
        ):
            raise TypeError("client must provide synchronous create(native_request)")
        self._client = client
        self._capabilities = capabilities
        self._instruction_role = instruction_role
        self._request_limits = request_limits
        self._result_limits = result_limits
        self._include_usage_details = include_usage_details

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._capabilities

    def require(self, required: ProviderCapabilities) -> None:
        self.capabilities.require(required)

    def validate_request(self, payload: dict, *, streaming: bool = False) -> dict:
        """Return a detached public request after admission, without client I/O."""
        if type(streaming) is not bool:
            raise ValueError("streaming must be a bool")
        if streaming:
            raise UnsupportedCapability("streaming")
        try:
            request = _snapshot(payload, self._request_limits)
            self._encode(request)
        except UnsupportedCapability:
            raise
        except (ValueError, TypeError, RecursionError):
            # UnsupportedCapability is intentionally kept distinct and fixed.
            raise ValueError("Invalid Chat Completions request") from None
        return request

    def _encode(self, payload):
        if type(payload) is not dict or not _identity(payload.get("model")):
            raise ValueError
        if "previous_response_id" in payload:
            raise UnsupportedCapability("previous_response_id")
        if payload.keys() - {"model", "input", "instructions", "tools", "stream"}:
            raise UnsupportedCapability("request_field")
        if "stream" in payload and payload["stream"] is not False:
            raise UnsupportedCapability("streaming")
        if "tools" in payload and payload["tools"] != []:
            raise UnsupportedCapability("function_calls")
        messages = []
        if "instructions" in payload:
            if not self.capabilities.instructions:
                raise UnsupportedCapability("instructions")
            if type(payload["instructions"]) is not str:
                raise ValueError
            messages.append({"role": self._instruction_role, "content": payload["instructions"]})
        inputs = payload.get("input")
        if type(inputs) is str:
            inputs = [{"role": "user", "content": inputs}]
        if type(inputs) is not list:
            raise ValueError
        for item in inputs:
            if type(item) is not dict:
                raise ValueError
            if item.get("type", "message") != "message":
                raise UnsupportedCapability("input_type")
            if item.keys() - {"type", "role", "content"}:
                raise UnsupportedCapability("message_field")
            role = item.get("role")
            if role not in self.capabilities.message_roles:
                raise UnsupportedCapability("message_roles")
            content = item.get("content")
            if type(content) is list:
                parts = []
                for part in content:
                    if (type(part) is not dict or set(part) != {"type", "text"}
                            or part["type"] != "input_text" or type(part["text"]) is not str):
                        raise UnsupportedCapability("content_type")
                    parts.append({"type": "text", "text": part["text"]})
                content = parts
            elif type(content) is not str:
                raise ValueError
            messages.append({"role": role, "content": content})
        return _snapshot({"model": payload["model"], "stream": False, "messages": messages},
                         self._request_limits)

    def create(self, payload: dict) -> dict:
        request = self._encode(self.validate_request(payload))
        try:
            raw = self._client.create(request)
        except Exception:
            # Client exception text may contain transport payloads or secrets.
            # No response receipt is attached: the runner keeps its attempt unknown.
            raise ResponsesTransportError("Chat Completions client outcome is unknown") from None
        if type(raw) is not dict:
            if ((inspect.iscoroutine(raw) and inspect.getcoroutinestate(raw) == inspect.CORO_CREATED)
                    or (inspect.isgenerator(raw) and inspect.getgeneratorstate(raw) == inspect.GEN_CREATED)):
                raw.close()
            raise ResponsesProtocolError("Invalid Chat Completions response") from None
        try:
            return self._decode(_snapshot(raw, self._result_limits))
        except (ValueError, TypeError, KeyError, RecursionError):
            raise ResponsesProtocolError("Invalid Chat Completions response") from None

    def _decode(self, raw):
        if raw.get("error") is not None:
            raise ValueError
        if not _identity(raw.get("id")) or ("model" in raw and not _identity(raw["model"])):
            raise ValueError
        choices = raw.get("choices")
        if type(choices) is not list or len(choices) != 1 or type(choices[0]) is not dict:
            raise ValueError
        choice = choices[0]
        if type(choice.get("index")) is not int or choice["index"] != 0:
            raise ValueError
        reason, message = choice.get("finish_reason"), choice.get("message")
        if reason not in ("stop", "length", "content_filter", "tool_calls", "function_call"):
            raise ValueError
        if type(message) is not dict or message.get("role") != "assistant":
            raise ValueError
        complete = reason == "stop"
        if complete and (message.get("tool_calls") or message.get("function_call")):
            raise ValueError
        content = []
        for key, kind in (("content", "output_text"), ("refusal", "refusal")):
            value = message.get(key)
            if value is not None:
                if type(value) is not str:
                    raise ValueError
                content.append({"type": kind, "text" if key == "content" else "refusal": value})
        if complete and not content:
            raise ValueError
        status = "completed" if complete else "incomplete"
        result = {"id": raw["id"], "status": status, "output": [], "provider_evidence": raw}
        if content:
            result["output"].append({"type": "message", "role": "assistant",
                                     "status": status, "content": content})
        if not complete:
            result["incomplete_details"] = {"reason": reason}
        if "usage" in raw and raw["usage"] is not None:
            native = raw["usage"]
            if type(native) is not dict:
                raise ValueError
            usage = {}
            for source, target in (("prompt_tokens", "input_tokens"), ("completion_tokens", "output_tokens")):
                if source in native:
                    self._counter(native[source])
                    usage[target] = native[source]
            details = native.get("prompt_tokens_details")
            if details is not None:
                if type(details) is not dict:
                    raise ValueError
                if details.get("cached_tokens") is not None:
                    self._counter(details["cached_tokens"])
                    usage["input_tokens_details"] = {"cached_tokens": details["cached_tokens"]}
            if self._include_usage_details:
                if native.get("total_tokens") is not None:
                    self._counter(native["total_tokens"])
                    usage["total_tokens"] = native["total_tokens"]
                output_details = native.get("completion_tokens_details")
                if output_details is not None:
                    if type(output_details) is not dict:
                        raise ValueError
                    if output_details.get("reasoning_tokens") is not None:
                        self._counter(output_details["reasoning_tokens"])
                        usage["output_tokens_details"] = {"reasoning_tokens": output_details["reasoning_tokens"]}
            result["usage"] = usage
        return result

    @staticmethod
    def _counter(value):
        if type(value) is not int or value < 0:
            raise ValueError
