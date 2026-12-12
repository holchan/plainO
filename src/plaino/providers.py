"""Explicit provider capability admission at the public client injection boundary.

Adapters own protocol conversion only. Existing runners own continuation,
stream validation, telemetry and recovery; ResponsesClient owns HTTP and SSE.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
import inspect
import json
from typing import Protocol

from .responses import ResponsesProtocolError, ResponsesProviderError


class UnsupportedCapability(ValueError):
    """A required capability is unavailable; no submission has occurred."""

    def __init__(self, capability: str):
        self.capability = capability
        super().__init__(f"Provider does not support required capability: {capability}")


class ProviderOutcomeUnknown(ResponsesProtocolError):
    """An unresolved submission, with native evidence separate from a receipt.

    There is deliberately no ``response`` attribute: the public runner treats
    that attribute as a settled observation and would discharge its attempt.
    Callers own evidence retention, inspection and eventual reconciliation.
    """

    def __init__(self, response_id: str, provider_evidence: dict):
        self.response_id = response_id
        self.provider_evidence = _snapshot(provider_evidence)
        super().__init__("Provider submission outcome is unknown; reconcile before resubmitting")


@dataclass(frozen=True, slots=True)
class ProviderCapabilities:
    """Declared support, never inferred from a model name or endpoint.

    ``instructions`` means a separate current-instruction channel. System and
    developer messages require their exact entries in ``message_roles``.
    Cancellation means a remote request operation, not iterator.close().
    Usage means provider counters are available, not guaranteed on every reply.
    """

    message_roles: frozenset[str] = frozenset()
    instructions: bool = False
    function_calls: bool = False
    streaming: bool = False
    usage: bool = False
    cancellation: bool = False
    outcome_inspection: bool = False

    def __post_init__(self):
        if not isinstance(self.message_roles, (set, frozenset)) or any(
            role not in ("user", "assistant", "system", "developer")
            for role in self.message_roles
        ):
            raise ValueError("message_roles must contain supported exact role names")
        object.__setattr__(self, "message_roles", frozenset(self.message_roles))
        for name in ("instructions", "function_calls", "streaming", "usage",
                     "cancellation", "outcome_inspection"):
            if type(getattr(self, name)) is not bool:
                raise TypeError("capability flags must be bools")

    def require(self, required: ProviderCapabilities) -> None:
        """Check an explicit workflow requirement before invoking a runner."""
        if not isinstance(required, ProviderCapabilities):
            raise TypeError("required must be ProviderCapabilities")
        if not required.message_roles <= self.message_roles:
            raise UnsupportedCapability("message_roles")
        for name in ("instructions", "function_calls", "streaming", "usage",
                     "cancellation", "outcome_inspection"):
            if getattr(required, name) and not getattr(self, name):
                raise UnsupportedCapability(name)


class ResponsesProtocol(Protocol):
    """Existing public ResponsesClient shape, also usable by injected clients."""

    def create(self, payload: dict) -> dict: ...
    def stream(self, payload: dict) -> Iterator[dict]: ...


class FixtureProtocol(Protocol):
    """In-process fixture protocol v1; no HTTP or real-model support implied."""

    def submit(self, request: dict) -> dict: ...
    def events(self, request: dict) -> Iterator[dict]: ...
    def cancel(self, turn: str) -> dict: ...
    def inspect(self, turn: str) -> dict: ...


def _snapshot(value):
    """Admit detached finite JSON without coercing keys or leaking payloads."""
    def validate(item):
        if type(item) is dict:
            for key, child in item.items():
                if type(key) is not str:
                    raise ValueError
                validate(key)
                validate(child)
        elif type(item) is list:
            for child in item:
                validate(child)
        elif type(item) is str:
            if any(0xD800 <= ord(c) <= 0xDFFF for c in item):
                raise ValueError
        elif type(item) not in (int, float, bool, type(None)):
            raise ValueError

    try:
        validate(value)
        return json.loads(json.dumps(value, allow_nan=False, ensure_ascii=True))
    except (ValueError, TypeError, RecursionError):
        raise ValueError("Provider values must be finite scalar-Unicode JSON with string keys") from None


def _identifier(value):
    if not isinstance(value, str) or not value.strip():
        raise ResponsesProtocolError("Provider identity must be a nonempty string")
    if any(0xD800 <= ord(c) <= 0xDFFF for c in value):
        raise ResponsesProtocolError("Provider identity must contain Unicode scalar values")
    return value


def _remote_observation(value) -> dict:
    """Admit completed callback evidence without entering deferred work."""
    if type(value) is not dict:
        # Dispose only fresh native coroutines, without running body or finalizer
        # code. Started work and other deferred values stay caller-owned.
        if inspect.iscoroutine(value) and inspect.getcoroutinestate(value) == inspect.CORO_CREATED:
            value.close()
        raise ResponsesProtocolError("Invalid provider remote operation evidence") from None
    try:
        return _snapshot(value)
    except ValueError:
        raise ResponsesProtocolError("Invalid provider remote operation evidence") from None


class _CapabilityBoundary:
    def __init__(self, capabilities):
        if not isinstance(capabilities, ProviderCapabilities):
            raise TypeError("capabilities must be ProviderCapabilities")
        self._capabilities = capabilities

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._capabilities

    def require(self, required: ProviderCapabilities) -> None:
        self.capabilities.require(required)

    def validate_request(self, payload: dict, *, streaming: bool = False) -> dict:
        """Return an admitted copy without I/O; use before durable runners too."""
        payload = _snapshot(payload)
        if type(payload) is not dict:
            raise TypeError("payload must be a dict")
        if not isinstance(payload.get("model"), str) or not payload["model"].strip():
            raise ValueError("payload requires an explicit model")
        if streaming and not self.capabilities.streaming:
            raise UnsupportedCapability("streaming")
        if "stream" in payload and payload["stream"] is not streaming:
            raise ValueError("stream field conflicts with the requested operation")
        if "instructions" in payload and payload["instructions"] is not None:
            if not isinstance(payload["instructions"], str):
                raise ValueError("instructions must be a string or null")
            if not self.capabilities.instructions:
                raise UnsupportedCapability("instructions")
        if "previous_response_id" in payload:
            _identifier(payload["previous_response_id"])
        tools = payload.get("tools", [])
        if type(tools) is not list or any(type(tool) is not dict for tool in tools):
            raise ValueError("tools must be an array of objects")
        if tools and not self.capabilities.function_calls:
            raise UnsupportedCapability("function_calls")
        if any(tool.get("type") != "function" for tool in tools):
            raise UnsupportedCapability("tool_type")
        inputs = payload.get("input")
        if isinstance(inputs, str):
            inputs = [{"role": "user", "content": inputs}]
        if type(inputs) is not list:
            raise ValueError("input must be a string or array")
        for item in inputs:
            if type(item) is not dict:
                raise ValueError("input items must be objects")
            kind = item.get("type", "message")
            if kind in ("function_call", "function_call_output"):
                if not self.capabilities.function_calls:
                    raise UnsupportedCapability("function_calls")
            elif kind == "message":
                if item.get("role") not in self.capabilities.message_roles:
                    raise UnsupportedCapability("message_roles")
            else:
                raise UnsupportedCapability("input_type")
        return payload


class ResponsesProvider(_CapabilityBoundary):
    """Admit capabilities, then delegate unchanged to an existing client.

    Optional remote operations are injected deliberately. ResponsesClient itself
    implements neither cancellation nor outcome retrieval.
    """

    def __init__(self, client: ResponsesProtocol, *, capabilities: ProviderCapabilities,
                 cancel: Callable[[str], dict] | None = None,
                 inspect: Callable[[str], dict] | None = None):
        super().__init__(capabilities)
        if not callable(getattr(client, "create", None)):
            raise TypeError("client must provide create(payload)")
        if capabilities.streaming and not callable(getattr(client, "stream", None)):
            raise TypeError("streaming capability requires stream(payload)")
        for flag, operation in ((capabilities.cancellation, cancel),
                                (capabilities.outcome_inspection, inspect)):
            if flag != callable(operation):
                raise ValueError("remote operation must match its capability declaration")
        self._client = client
        self._cancel = cancel
        self._inspect = inspect

    def create(self, payload: dict) -> dict:
        return self._client.create(self.validate_request(payload))

    def stream(self, payload: dict) -> Iterator[dict]:
        # Validate eagerly, even though the underlying transport may be lazy.
        request = self.validate_request(payload, streaming=True)
        return self._client.stream(request)

    def cancel_response(self, response_id: str) -> dict:
        """Return detached acknowledgement evidence; do not assert quiescence."""
        if not self.capabilities.cancellation:
            raise UnsupportedCapability("cancellation")
        return _remote_observation(self._cancel(_identifier(response_id)))

    def inspect_response(self, response_id: str) -> dict:
        if not self.capabilities.outcome_inspection:
            raise UnsupportedCapability("outcome_inspection")
        result = _remote_observation(self._inspect(_identifier(response_id)))
        if result.get("id") != response_id:
            raise ResponsesProtocolError("Inspection response identity mismatch")
        return result


_FIXTURE_STATES = {"done": "completed", "limited": "incomplete", "waiting": "queued",
                   "working": "in_progress", "failed": "failed", "cancelled": "cancelled",
                   "unknown": "unknown"}


class FixtureProvider(_CapabilityBoundary):
    """Convert fixture protocol v1 to the same public runner client contract.

    This adapter is deterministic protocol evidence, not an adapter for a named
    commercial service. The injected protocol owns fixture replies and effects.
    """

    def __init__(self, protocol: FixtureProtocol, *, capabilities: ProviderCapabilities):
        super().__init__(capabilities)
        for needed, method in ((True, "submit"), (capabilities.streaming, "events"),
                               (capabilities.cancellation, "cancel"),
                               (capabilities.outcome_inspection, "inspect")):
            if needed and not callable(getattr(protocol, method, None)):
                raise TypeError("fixture protocol lacks a declared operation")
        self._protocol = protocol

    def validate_request(self, payload: dict, *, streaming: bool = False) -> dict:
        payload = super().validate_request(payload, streaming=streaming)
        self._encode(payload)  # Reject unrepresentable content before submission.
        return payload

    @staticmethod
    def _encode(payload):
        if payload.keys() - {"model", "input", "instructions", "tools", "previous_response_id", "stream"}:
            raise UnsupportedCapability("request_field")
        inputs = payload["input"]
        if isinstance(inputs, str):
            inputs = [{"role": "user", "content": inputs}]
        dialogue = []
        for item in inputs:
            kind = item.get("type", "message")
            if kind == "message":
                if item.keys() - {"type", "role", "content"}:
                    raise UnsupportedCapability("message_field")
                content = item.get("content")
                if not isinstance(content, str):
                    if type(content) is not list or any(
                        type(part) is not dict or set(part) != {"type", "text"}
                        or part["type"] not in ("input_text", "output_text")
                        or not isinstance(part["text"], str) for part in content
                    ):
                        raise UnsupportedCapability("content_type")
                dialogue.append({"speaker": item["role"], "parts": content})
            elif kind == "function_call_output":
                if set(item) != {"type", "call_id", "output"} or not isinstance(item["output"], str):
                    raise UnsupportedCapability("tool_result_shape")
                dialogue.append({"speaker": "tool", "correlation": _identifier(item["call_id"]),
                                 "value": item["output"]})
            else:
                # No flattening historical calls into text or invented replay.
                raise UnsupportedCapability("historical_function_call")
        request = {"model": payload["model"], "dialogue": dialogue}
        for source, target in (("instructions", "governing"), ("tools", "functions"),
                               ("previous_response_id", "parent")):
            if source in payload:
                request[target] = payload[source]
        return request

    def _decode(self, raw):
        try:
            raw = _snapshot(raw)
        except ValueError:
            raise ResponsesProtocolError("Invalid fixture JSON result") from None
        if (type(raw) is not dict or not isinstance(raw.get("state"), str)
                or raw["state"] not in _FIXTURE_STATES):
            raise ResponsesProtocolError("Invalid fixture result state")
        identifier = _identifier(raw.get("turn"))
        segments = raw.get("segments")
        if type(segments) is not list:
            raise ResponsesProtocolError("Fixture segments must be an array")
        output = []
        item_ids, call_ids = set(), set()
        for segment in segments:
            if type(segment) is not dict:
                raise ResponsesProtocolError("Invalid fixture segment")
            item_id = _identifier(segment.get("key"))
            if item_id in item_ids:
                raise ResponsesProtocolError("Duplicate fixture item identity")
            item_ids.add(item_id)
            if segment.get("kind") == "text" and isinstance(segment.get("value"), str):
                output.append({"id": item_id, "type": "message", "role": "assistant",
                               "status": "completed" if raw["state"] == "done" else "incomplete",
                               "content": [{"type": "output_text", "text": segment["value"]}]})
            elif segment.get("kind") == "call" and isinstance(segment.get("json"), str):
                if not self.capabilities.function_calls:
                    raise ResponsesProtocolError("Fixture returned undeclared function calls")
                call_id = _identifier(segment.get("correlation"))
                if call_id in call_ids:
                    raise ResponsesProtocolError("Duplicate fixture call identity")
                call_ids.add(call_id)
                output.append({"id": item_id, "type": "function_call", "call_id": call_id,
                               "name": _identifier(segment.get("function")), "arguments": segment["json"]})
            else:
                raise ResponsesProtocolError("Unsupported fixture segment")
        result = {"id": identifier, "status": _FIXTURE_STATES[raw["state"]],
                  "output": output, "provider_evidence": raw}
        if "tokens" in raw:
            tokens = raw["tokens"]
            if type(tokens) is not dict or tokens.keys() - {"read", "written", "reused"} or any(
                value is not None and (type(value) is not int or value < 0)
                for value in tokens.values()
            ):
                raise ResponsesProtocolError("Invalid fixture usage counters")
            result["usage"] = {"input_tokens": tokens.get("read"), "output_tokens": tokens.get("written"),
                               "input_tokens_details": {"cached_tokens": tokens.get("reused")}}
        return result

    def create(self, payload: dict) -> dict:
        request = self._encode(self.validate_request(payload))
        result = self._decode(self._protocol.submit(request))
        if result["status"] == "unknown":
            raise ProviderOutcomeUnknown(result["id"], result["provider_evidence"])
        if result["status"] in ("failed", "cancelled"):
            raise ResponsesProviderError(response=result)
        return result

    def stream(self, payload: dict) -> Iterator[dict]:
        request = self._encode(self.validate_request(payload, streaming=True))

        def converted():
            stream = self._protocol.events(request)
            primary = None
            try:
                for raw in stream:
                    try:
                        raw = _snapshot(raw)
                    except ValueError:
                        raise ResponsesProtocolError("Invalid fixture event JSON") from None
                    if type(raw) is not dict:
                        raise ResponsesProtocolError("Invalid fixture event")
                    kind = raw.get("event")
                    if kind == "opened":
                        yield {"type": "response.created", "response": {
                            "id": _identifier(raw.get("turn")), "status": "in_progress"},
                            "provider_evidence": raw}
                    elif kind == "text" and isinstance(raw.get("value"), str):
                        output_index = raw.get("output_index", 0)
                        if type(output_index) is not int or output_index < 0:
                            raise ResponsesProtocolError("Invalid fixture output index")
                        yield {"type": "response.output_text.delta", "response_id": _identifier(raw.get("turn")),
                               "item_id": _identifier(raw.get("key")), "output_index": output_index, "content_index": 0,
                               "delta": raw["value"], "provider_evidence": raw}
                    elif kind == "ended":
                        result = self._decode(raw.get("result"))
                        event = {"type": "response." + result["status"], "response": result,
                                 "provider_evidence": raw}
                        if result["status"] in ("failed", "cancelled"):
                            raise ResponsesProviderError(response=result, event=event)
                        if result["status"] not in ("completed", "incomplete"):
                            # Preserve the original observation without promoting
                            # it to a terminal. The existing stream owner then
                            # records the protocol failure and closes resources.
                            yield event
                            raise ResponsesProtocolError("Fixture end does not establish a terminal outcome")
                        yield event
                        return
                    else:
                        raise ResponsesProtocolError("Unsupported fixture event")
            except BaseException as error:
                primary = error
                raise
            finally:
                try:
                    close = getattr(stream, "close", None)
                    if callable(close):
                        work = close()
                        if (inspect.isawaitable(work) or inspect.isgenerator(work)
                                or inspect.isasyncgen(work)):
                            # Dispose only fresh native work whose body cannot
                            # have acquired resources. Other work remains owned
                            # by the protocol; never enter or schedule it here.
                            if ((inspect.iscoroutine(work)
                                 and inspect.getcoroutinestate(work) == inspect.CORO_CREATED)
                                    or (inspect.isgenerator(work)
                                        and inspect.getgeneratorstate(work) == inspect.GEN_CREATED)):
                                work.close()
                            raise TypeError("fixture stream cleanup must be synchronous") from None
                except BaseException as cleanup_error:
                    # Local close injects GeneratorExit; it must not hide a
                    # failed finalizer. Process-control failures still escape.
                    if (primary is not None and not isinstance(primary, GeneratorExit)
                            and (isinstance(cleanup_error, Exception)
                                 or not isinstance(primary, Exception))):
                        raise primary from cleanup_error
                    raise

        return converted()

    def cancel_response(self, response_id: str) -> dict:
        if not self.capabilities.cancellation:
            raise UnsupportedCapability("cancellation")
        # Acknowledgement is original evidence, not a fabricated terminal result.
        return _snapshot(self._protocol.cancel(_identifier(response_id)))

    def inspect_response(self, response_id: str) -> dict:
        if not self.capabilities.outcome_inspection:
            raise UnsupportedCapability("outcome_inspection")
        result = self._decode(self._protocol.inspect(_identifier(response_id)))
        if result["id"] != response_id:
            raise ResponsesProtocolError("Inspection response identity mismatch")
        return result
