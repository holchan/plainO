"""Bounded text conversion for an explicitly injected generateContent client."""

import inspect
from types import CoroutineType, FunctionType, GeneratorType, MethodType
from typing import Protocol

from plaino.providers import ProviderCapabilities, SnapshotLimits, UnsupportedCapability, _snapshot
from plaino.responses import ResponsesProtocolError, ResponsesTransportError


class GenerateContentClient(Protocol):
    """Caller-owned synchronous native text endpoint."""

    def generate_content(self, model: str, body: dict) -> dict: ...


def _identity(value):
    return type(value) is str and bool(value.strip())


def _check_safety(metadata):
    if (type(metadata) is not dict or "blockReason" in metadata or metadata.get("blockReasonMessage", "") != ""
            or metadata.get("blocked", False) is not False):
        raise ValueError
    ratings = metadata.get("safetyRatings", [])
    if type(ratings) is not list or any(
            type(rating) is not dict or rating.get("blocked", False) is not False for rating in ratings):
        raise ValueError


class GenerateContentProvider:
    """Map native text replies, optionally including reported total/reasoning usage."""

    def __init__(self, client: GenerateContentClient, *, capabilities: ProviderCapabilities,
                 request_limits: SnapshotLimits = SnapshotLimits(),
                 result_limits: SnapshotLimits = SnapshotLimits(),
                 include_usage_details: bool = False):
        if type(include_usage_details) is not bool:
            raise TypeError("include_usage_details must be a bool")
        if not isinstance(capabilities, ProviderCapabilities):
            raise TypeError("capabilities must be ProviderCapabilities")
        if capabilities.message_roles - {"user", "assistant"}:
            raise UnsupportedCapability("message_roles")
        for name in ("function_calls", "streaming", "cancellation", "outcome_inspection"):
            if getattr(capabilities, name):
                raise UnsupportedCapability(name)
        if not isinstance(request_limits, SnapshotLimits) or not isinstance(result_limits, SnapshotLimits):
            raise TypeError("request_limits and result_limits must be SnapshotLimits")
        method = inspect.getattr_static(client, "generate_content", None)
        if type(method) in (staticmethod, classmethod, MethodType):
            method = method.__func__
        deferred = inspect.CO_COROUTINE | inspect.CO_GENERATOR | inspect.CO_ASYNC_GENERATOR
        function = method if type(method) is FunctionType else inspect.getattr_static(
            type(method), "__call__", None)
        if (not callable(method) and inspect.getattr_static(type(method), "__get__", None) is None
                or type(function) is FunctionType and function.__code__.co_flags & deferred):
            raise TypeError("client must provide synchronous generate_content(model, body)")
        self._client = client
        self._capabilities = capabilities
        self._request_limits = request_limits
        self._result_limits = result_limits
        self._include_usage_details = include_usage_details

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._capabilities

    def require(self, required: ProviderCapabilities) -> None:
        self.capabilities.require(required)

    def validate_request(self, payload: dict, *, streaming: bool = False) -> dict:
        """Return the detached canonical request without contacting the client."""
        if type(streaming) is not bool:
            raise ValueError("streaming must be a bool")
        if streaming:
            raise UnsupportedCapability("streaming")
        return self._prepare(payload)[0]

    def native_request(self, payload: dict) -> tuple[str, dict]:
        """Preview the exact detached arguments to generate_content without sending."""
        request, body = self._prepare(payload)
        return request["model"], body

    def _prepare(self, payload):
        try:
            request = _snapshot(payload, self._request_limits)
            return request, _snapshot(self._encode(request), self._request_limits)
        except UnsupportedCapability:
            raise
        except (ValueError, TypeError, RecursionError):
            raise ValueError("Invalid generateContent request") from None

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
        contents = []
        inputs = payload.get("input")
        if type(inputs) is str:
            inputs = [{"role": "user", "content": inputs}]
        if type(inputs) is not list or not inputs:
            raise ValueError
        for item in inputs:
            if type(item) is not dict:
                raise ValueError
            if item.get("type", "message") != "message":
                raise UnsupportedCapability("input_type")
            if item.keys() - {"type", "role", "content"}:
                raise UnsupportedCapability("message_field")
            role = item.get("role")
            if role not in ("user", "assistant") or role not in self.capabilities.message_roles:
                raise UnsupportedCapability("message_roles")
            content = item.get("content")
            if type(content) is str:
                parts = [{"text": content}]
            elif type(content) is list and content:
                parts = []
                for part in content:
                    if (type(part) is not dict or set(part) != {"type", "text"}
                            or part["type"] != "input_text" or type(part["text"]) is not str):
                        raise UnsupportedCapability("content_type")
                    parts.append({"text": part["text"]})
            else:
                raise ValueError
            contents.append({"role": "model" if role == "assistant" else "user", "parts": parts})
        body = {"contents": contents}
        if "instructions" in payload:
            if not self.capabilities.instructions:
                raise UnsupportedCapability("instructions")
            if type(payload["instructions"]) is not str:
                raise ValueError
            body["systemInstruction"] = {"parts": [{"text": payload["instructions"]}]}
        return body

    def create(self, payload: dict) -> dict:
        model, body = self.native_request(payload)
        try:
            raw = self._client.generate_content(model, body)
        except Exception:
            raise ResponsesTransportError("generateContent client outcome is unknown") from None
        if type(raw) is not dict:
            if ((type(raw) is CoroutineType and inspect.getcoroutinestate(raw) == inspect.CORO_CREATED)
                    or (type(raw) is GeneratorType and inspect.getgeneratorstate(raw) == inspect.GEN_CREATED)):
                raw.close()
            raise ResponsesProtocolError("Invalid generateContent response")
        try:
            return self._decode(_snapshot(raw, self._result_limits))
        except (ValueError, TypeError, KeyError, RecursionError):
            raise ResponsesProtocolError("Invalid generateContent response") from None

    def _decode(self, raw):
        response_id = raw.get("responseId")
        if not _identity(response_id) or raw.get("error") is not None:
            raise ValueError
        if "modelVersion" in raw and not _identity(raw["modelVersion"]):
            raise ValueError
        _check_safety(raw.get("promptFeedback", {}))
        candidates = raw.get("candidates")
        if type(candidates) is not list or len(candidates) != 1 or type(candidates[0]) is not dict:
            raise ValueError
        candidate = candidates[0]
        _check_safety(candidate)
        if type(candidate.get("index")) is not int or candidate["index"] != 0:
            raise ValueError
        finish = candidate.get("finishReason")
        if finish not in ("STOP", "MAX_TOKENS"):
            raise ValueError
        complete = finish == "STOP"
        content = candidate.get("content", {})
        parts = []
        if complete or content not in ({}, {"parts": []}):
            if (type(content) is not dict or content.get("role") != "model"
                    or content.keys() - {"role", "parts"}):
                raise ValueError
            parts = content.get("parts", [])
            if type(parts) is not list:
                raise ValueError
        output = []
        for part in parts:
            if (type(part) is not dict or type(part.get("text")) is not str
                    or part.keys() - {"text", "thought", "thoughtSignature"}
                    or type(part.get("thought", False)) is not bool
                    or type(part.get("thoughtSignature", "")) is not str):
                raise ValueError
            if not part.get("thought"):
                output.append({"type": "output_text", "text": part["text"]})
        if complete and not any(part["text"].strip() for part in output):
            raise ValueError
        result = {"id": response_id, "status": "completed" if complete else "incomplete",
                  "output": [], "provider_evidence": raw}
        if output:
            result["output"].append({"type": "message", "role": "assistant",
                                     "status": result["status"], "content": output})
        if not complete:
            result["incomplete_details"] = {"reason": "MAX_TOKENS"}
        if "usageMetadata" in raw:
            usage = raw["usageMetadata"]
            if type(usage) is not dict:
                raise ValueError
            mapped = {}
            for source, target in (("promptTokenCount", "input_tokens"),
                                   ("candidatesTokenCount", "output_tokens")):
                if source in usage:
                    self._counter(usage[source])
                    mapped[target] = usage[source]
            if "cachedContentTokenCount" in usage:
                self._counter(usage["cachedContentTokenCount"])
                mapped["input_tokens_details"] = {"cached_tokens": usage["cachedContentTokenCount"]}
            if self._include_usage_details:
                if usage.get("totalTokenCount") is not None:
                    self._counter(usage["totalTokenCount"])
                    mapped["total_tokens"] = usage["totalTokenCount"]
                if usage.get("thoughtsTokenCount") is not None:
                    self._counter(usage["thoughtsTokenCount"])
                    mapped["output_tokens_details"] = {"reasoning_tokens": usage["thoughtsTokenCount"]}
            if mapped and self.capabilities.usage:
                result["usage"] = mapped
        return result

    @staticmethod
    def _counter(value):
        if type(value) is not int or value < 0:
            raise ValueError
