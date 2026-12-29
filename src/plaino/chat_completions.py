"""Bounded, synchronous Chat Completions conversion for an injected client."""

from __future__ import annotations

from dataclasses import dataclass
import inspect
import json
import math
import re
from typing import Protocol

from plaino.providers import ProviderCapabilities, SnapshotLimits, UnsupportedCapability
from plaino.responses import ResponsesProtocolError, ResponsesTransportError
from plaino.tools import _schema as _validate_parameter_schema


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
        if capabilities.streaming:
            raise UnsupportedCapability("streaming")
        self._check_functions(capabilities)
        for flag in ("cancellation", "outcome_inspection"):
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

    @staticmethod
    def _check_functions(capabilities):
        if capabilities.function_calls:
            raise UnsupportedCapability("function_calls")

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
        return self._submit(self._encode(self.validate_request(payload)))

    def _submit(self, request):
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


def _native_tools(definitions):
    if type(definitions) is not list:
        raise ValueError
    tools = []
    names = set()
    for tool in definitions:
        if (type(tool) is not dict or tool.get("type") != "function"
                or tool.keys() - {"type", "name", "description", "parameters", "strict"}
                or not _identity(tool.get("name"))
                or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", tool["name"])
                or tool["name"] in names or type(tool.get("description", "")) is not str
                or type(tool.get("strict", False)) is not bool
                or type(tool.get("parameters")) is not dict
                or tool["parameters"].get("type") != "object"):
            raise UnsupportedCapability("function_definition")
        _validate_parameter_schema(tool["parameters"])
        if tool.get("strict", False):
            _validate_strict_schema(tool["parameters"])
        names.add(tool["name"])
        function = {key: value for key, value in tool.items() if key != "type"}
        tools.append({"type": "function", "function": function})
    return tools


def _validate_strict_schema(schema):
    property_count = enum_count = characters = 0
    pending = [(schema, 1)]
    while pending:
        node, depth = pending.pop()
        values = node.get("enum", ())
        enum_count += len(values)
        enum_chars = sum(len(value) for value in values if isinstance(value, str))
        characters += enum_chars
        if len(values) > 250 and enum_chars > 15_000:
            raise UnsupportedCapability("strict_function_schema")
        if node["type"] in ("object", "array") and depth > 10:
            raise UnsupportedCapability("strict_function_schema")
        if node["type"] == "object":
            properties = node.get("properties", {})
            if node.get("additionalProperties") is not False or set(node.get("required", [])) != properties.keys():
                raise UnsupportedCapability("strict_function_schema")
            property_count += len(properties)
            characters += sum(map(len, properties))
            pending.extend((child, depth + 1) for child in properties.values())
        elif node["type"] == "array":
            pending.append((node["items"], depth + 1))
        if property_count > 5000 or enum_count > 1000 or characters > 120_000:
            raise UnsupportedCapability("strict_function_schema")


def _tool_signature(tools):
    def property_order(schema):
        if schema["type"] == "array":
            return property_order(schema["items"])
        return [(name, property_order(child)) for name, child in schema.get("properties", {}).items()]

    strict_orders = [property_order(tool["function"]["parameters"]) for tool in tools if tool["function"].get("strict")]
    return json.dumps(tools, sort_keys=True), strict_orders


def _unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError
    return result


@dataclass(frozen=True)
class _PendingCall:
    prefix: dict
    instructions: str | None
    response_id: str
    assistant: dict
    call_id: str


class ChatCompletionsToolTurn(ChatCompletionsProvider):
    """Translate one serialized activation: a stop or one runner-owned tool round."""

    _closed = False
    _pending: _PendingCall | None = None

    @staticmethod
    def _check_functions(capabilities):
        capabilities.require(ProviderCapabilities(message_roles={"assistant"}, function_calls=True))

    def _encode(self, payload):
        if self._closed or type(payload) is not dict:
            raise ValueError
        text = payload.copy()
        tools = _native_tools(text.pop("tools", []))
        pending = self._pending
        if pending is None:
            native = super()._encode(text)
            if tools:
                native["tools"] = tools
        else:
            if text.pop("previous_response_id", None) != pending.response_id:
                raise ValueError
            outputs = text.get("input")
            if type(outputs) is not list or len(outputs) != 1:
                raise ValueError
            item = outputs[0]
            if (type(item) is not dict or item.keys() != {"type", "call_id", "output"}
                    or item["type"] != "function_call_output" or item["call_id"] != pending.call_id
                    or type(item["output"]) is not str):
                raise ValueError
            text["input"] = []
            super()._encode(text)
            if (text["model"] != pending.prefix["model"] or text.get("instructions") != pending.instructions
                    or _tool_signature(tools) != _tool_signature(pending.prefix["tools"])):
                raise ValueError
            tool = {"role": "tool", "tool_call_id": pending.call_id, "content": item["output"]}
            native = {**pending.prefix, "messages": [*pending.prefix["messages"], pending.assistant, tool]}
        return _snapshot(native, self._request_limits)

    def create(self, payload: dict) -> dict:
        request = self.validate_request(payload)
        native = self._encode(request)
        continuing = self._pending is not None
        self._closed = True
        self._pending = None
        result = self._submit(native if continuing else _snapshot(native, self._request_limits))
        raw = result["provider_evidence"]
        choice = raw["choices"][0]
        message = choice["message"]
        try:
            if (raw.get("error") is not None or message.get("function_call") is not None
                    or message.get("audio") is not None):
                raise ValueError
            has_text = message.get("content") not in (None, "")
            has_refusal = message.get("refusal") is not None
            if choice["finish_reason"] == "stop":
                if message.get("tool_calls") not in (None, []) or (has_text and has_refusal):
                    raise ValueError
                if has_refusal and message.get("content") == "":
                    parts = result["output"][0]["content"]
                    parts[:] = [part for part in parts if part["type"] == "refusal"]
                return result
            if (continuing or choice["finish_reason"] != "tool_calls" or has_text or has_refusal
                    or message.get("annotations") not in (None, [])
                    or message.keys() - {"role", "content", "refusal", "tool_calls", "function_call",
                                         "annotations", "audio"}):
                raise ValueError
            call = self._call(message.get("tool_calls"), native.get("tools", []))
            assistant = {key: message[key] for key in ("role", "content", "tool_calls") if key in message}
            self._pending = _PendingCall(native, request.get("instructions"), result["id"],
                                         _snapshot(assistant, self._result_limits), call["call_id"])
            self._closed = False
            del result["incomplete_details"]
            result.update(status="completed", output=[call])
            return result
        except (ValueError, TypeError, RecursionError):
            raise ResponsesProtocolError("Invalid Chat Completions response") from None

    def _call(self, calls, tools):
        if type(calls) is not list or len(calls) != 1:
            raise ValueError
        call = calls[0]
        if (type(call) is not dict or call.keys() != {"id", "type", "function"}
                or call["type"] != "function" or not _identity(call["id"])):
            raise ValueError
        function = call["function"]
        if (type(function) is not dict or function.keys() != {"name", "arguments"}
                or function["name"] not in [tool["function"]["name"] for tool in tools]
                or type(function["arguments"]) is not str):
            raise ValueError
        arguments = json.loads(function["arguments"], object_pairs_hook=_unique_object)
        if type(arguments) is not dict:
            raise ValueError
        _snapshot(arguments, self._result_limits)
        return {"type": "function_call", "call_id": call["id"], **function}
