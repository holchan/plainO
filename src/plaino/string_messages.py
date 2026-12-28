"""Opt-in scalar message content for text-only Responses conversations."""

from collections.abc import Iterator
from dataclasses import replace

from .providers import ProviderCapabilities, ResponsesProvider, SnapshotLimits, UnsupportedCapability


class StringMessageResponses:
    """Project admitted conversation messages without changing canonical context."""

    def __init__(self, provider: ResponsesProvider):
        if not isinstance(provider, ResponsesProvider):
            raise TypeError("provider must be a ResponsesProvider")
        self._provider = provider
        self._capabilities = replace(
            provider.capabilities, function_calls=False,
            message_roles=provider.capabilities.message_roles & {"user", "assistant"},
        )

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._capabilities

    @property
    def snapshot_limits(self) -> SnapshotLimits:
        return self._provider.snapshot_limits

    def require(self, required: ProviderCapabilities) -> None:
        self.capabilities.require(required)

    def validate_request(self, payload: dict, *, streaming: bool = False) -> dict:
        """Admit a detached canonical request, including its original part arrays."""
        if type(streaming) is not bool:
            raise ValueError("streaming must be a bool")
        request = self._provider.validate_request(payload, streaming=streaming)
        if request.keys() - {"model", "input", "instructions", "stream", "tools"}:
            raise UnsupportedCapability("request_field")
        if request.get("tools"):
            raise UnsupportedCapability("function_calls")
        if isinstance(request["input"], str):
            return request
        for message in request["input"]:
            if message.get("type", "message") != "message":
                raise UnsupportedCapability("input_type")
            if message.keys() - {"type", "role", "content"}:
                raise UnsupportedCapability("message_field")
            if message["role"] not in self.capabilities.message_roles:
                raise UnsupportedCapability("message_roles")
            content = message.get("content")
            if isinstance(content, str):
                continue
            if not isinstance(content, list) or len(content) != 1:
                raise UnsupportedCapability("content_type")
            part = content[0]
            if (not isinstance(part, dict) or part.keys() != {"type", "text"}
                    or part["type"] != "input_text" or not isinstance(part["text"], str)):
                raise UnsupportedCapability("content_type")
        return request

    def native_request(self, payload: dict, *, streaming: bool = False) -> dict:
        """Inspect the detached request passed to the provider, without sending it."""
        request = self.validate_request(payload, streaming=streaming)
        if isinstance(request["input"], list):
            for message in request["input"]:
                if isinstance(message["content"], list):
                    message["content"] = message["content"][0]["text"]
        return request

    def create(self, payload: dict) -> dict:
        return self._provider.create(self.native_request(payload))

    def stream(self, payload: dict) -> Iterator[dict]:
        return self._provider.stream(self.native_request(payload, streaming=True))

    def cancel_response(self, response_id: str) -> dict:
        return self._provider.cancel_response(response_id)

    def inspect_response(self, response_id: str) -> dict:
        return self._provider.inspect_response(response_id)
