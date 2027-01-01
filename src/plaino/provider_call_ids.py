"""One synchronous Responses exchange with provider-scoped function identities."""

from __future__ import annotations


from .providers import (
    ProviderCapabilities, ResponsesProvider, SnapshotLimits, UnsupportedCapability,
    _remote_observation, _snapshot,
)
from .responses import ResponsesProtocolError, ResponsesProviderError


def _identity(value):
    return type(value) is str and bool(value.strip())


class ScopedCallProvider:
    """Bind a direct provider to a stable host namespace for one serialized exchange."""

    def __init__(self, provider: ResponsesProvider, namespace: str):
        if not isinstance(provider, ResponsesProvider):
            raise TypeError("provider must be a direct ResponsesProvider")
        provider.require(ProviderCapabilities(function_calls=True))
        if type(namespace) is not str or len(namespace) > 128 or not namespace.strip():
            raise ValueError("namespace requires nonblank text of at most 128 characters")
        self._namespace = _snapshot(namespace, provider.snapshot_limits)
        self._provider = provider
        self._capabilities = ProviderCapabilities(
            message_roles=provider.capabilities.message_roles & {"user", "assistant"},
            function_calls=True, instructions=provider.capabilities.instructions,
            usage=provider.capabilities.usage,
        )
        self._started = False
        self._parent: str | None = None
        self._pending: dict[str, str] = {}

    @property
    def namespace(self) -> str:
        return self._namespace

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._capabilities

    @property
    def snapshot_limits(self) -> SnapshotLimits:
        return self._provider.snapshot_limits

    def require(self, required: ProviderCapabilities) -> None:
        self.capabilities.require(required)

    def journal_call_id(self, native_call_id: str) -> str:
        """Project a native ID without granting permission or admitting an output."""
        native = _snapshot(native_call_id, self.snapshot_limits)
        if not _identity(native):
            raise ValueError("native call_id must be nonblank text")
        return f"plaino:v1:{self.namespace.encode().hex()}:{native.encode().hex()}"

    def validate_request(self, payload: dict, *, streaming: bool = False) -> dict:
        """Admit a detached journal-side request without consuming the exchange."""
        if streaming is not False:
            raise UnsupportedCapability("streaming")
        request = self._provider.validate_request(payload)
        if request.keys() - {"model", "input", "instructions", "tools", "stream", "previous_response_id"}:
            raise UnsupportedCapability("request_field")
        names = set()
        for tool in request.get("tools", []):
            name = tool.get("name")
            if (not _identity(name) or name in names
                    or tool.keys() - {"type", "name", "description", "parameters", "strict"}
                    or type(tool.get("description", "")) is not str
                    or type(tool.get("parameters", {})) is not dict
                    or type(tool.get("strict", False)) is not bool):
                raise ValueError("invalid function definition")
            names.add(name)
        inputs = request["input"]
        if "previous_response_id" not in request:
            if self._started:
                raise ValueError("exchange already started")
            if type(inputs) is str:
                return request
            if not inputs or inputs[-1].get("role") != "user":
                raise UnsupportedCapability("initial_history")
            for item in inputs:
                if (item.keys() - {"type", "role", "content"}
                        or item.get("type", "message") != "message"
                        or item.get("role") not in self.capabilities.message_roles
                        or type(item.get("content")) is not str):
                    raise UnsupportedCapability("initial_history")
        else:
            if not self._pending or request["previous_response_id"] != self._parent:
                raise ValueError("no matching pending parent")
            if type(inputs) is not list or len(inputs) != len(self._pending):
                raise ValueError("expected one output per pending call")
            for item, expected in zip(inputs, self._pending):
                if (item.keys() != {"type", "call_id", "output"}
                        or item["type"] != "function_call_output" or item["call_id"] != expected
                        or type(item["output"]) is not str):
                    raise ValueError("expected exact pending function outputs in call order")
        self._native_request(request)
        return request

    def _native_request(self, request: dict) -> dict:
        native = _snapshot(request, self.snapshot_limits)
        if "previous_response_id" in native:
            for item in native["input"]:
                item["call_id"] = self._pending[item["call_id"]]
        return self._provider.validate_request(native)

    def _observation(self, original: dict, *, include_usage: bool = True) -> dict:
        native_call_ids = {}
        output = original.get("output")
        if type(output) is list:
            for item in output:
                if type(item) is dict and item.get("type") == "function_call":
                    native = item.get("call_id")
                    if _identity(native):
                        native_call_ids[self.journal_call_id(native)] = native
        observation = {
            "id": original.get("id"), "status": original.get("status"),
            "provider_namespace": self.namespace, "provider_evidence": original,
            "native_call_ids": native_call_ids,
        }
        if include_usage and "usage" in original:
            observation["usage"] = original["usage"]
        return _snapshot(observation, self.snapshot_limits)

    def _project(self, original: dict, *, followup: bool) -> dict:
        output = original.get("output")
        if (not _identity(original.get("id")) or type(output) is not list
                or any(type(item) is not dict for item in output)):
            raise ResponsesProtocolError("Invalid direct Responses envelope")
        projected = []
        pending = {}
        for item in output:
            kind = item.get("type")
            if kind in ("message", "reasoning"):
                projected.append(item)
                continue
            if kind != "function_call" or followup:
                raise ResponsesProtocolError("Unsupported output or additional function round")
            native = item.get("call_id")
            if (not _identity(native) or not _identity(item.get("name"))
                    or type(item.get("arguments")) is not str
                    or item.get("status", "completed") != "completed"
                    or ("id" in item and not _identity(item["id"]))):
                raise ResponsesProtocolError("Invalid function call")
            journal = self.journal_call_id(native)
            if journal in pending:
                raise ResponsesProtocolError("Duplicate native call_id")
            pending[journal] = native
            projected.append({**item, "call_id": journal})
        response = _snapshot({
            **original, "output": projected, "provider_evidence": original,
            "provider_namespace": self.namespace, "native_call_ids": pending,
        }, self.snapshot_limits)
        if pending and original.get("status") == "completed" and original.get("error") is None:
            self._parent = original["id"]
            self._pending = pending
        return response

    def create(self, payload: dict) -> dict:
        request = self.validate_request(payload)
        followup = "previous_response_id" in request
        native_request = self._native_request(request)
        self._started = True
        if followup:
            self._pending = {}
        try:
            raw = self._provider.create(native_request)
        except ResponsesProviderError as error:
            if error.response is None:
                raise
            original = _remote_observation(error.response, self.snapshot_limits)
            try:
                observation = self._observation(original)
            except ValueError:
                try:
                    observation = self._observation(original, include_usage=False)
                except ValueError as overflow:
                    raise ResponsesProtocolError("Provider error evidence exceeds snapshot limits") from overflow
            raise ResponsesProviderError(response=observation) from error
        original = _remote_observation(raw, self.snapshot_limits)
        try:
            return self._project(original, followup=followup)
        except (ResponsesProtocolError, ValueError) as error:
            try:
                observation = self._observation(original)
            except ValueError:
                try:
                    observation = self._observation(original, include_usage=False)
                except ValueError as overflow:
                    raise ResponsesProtocolError("Provider evidence exceeds snapshot limits") from overflow
            error.response = observation
            if isinstance(error, ValueError):
                protocol_error = ResponsesProtocolError(
                    "Expanded provider response exceeds snapshot limits")
                protocol_error.response = observation
                raise protocol_error from error
            raise
