"""Explicit provider capability admission at the public client injection boundary.

Adapters own protocol conversion only. Existing runners own continuation,
stream validation, telemetry and recovery; ResponsesClient owns HTTP and SSE.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
import inspect
import json
import math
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

    def __init__(self, response_id: str, provider_evidence: dict, *,
                 snapshot_limits: SnapshotLimits | None = None):
        self.response_id = response_id
        self.provider_evidence = _snapshot(provider_evidence, snapshot_limits or SnapshotLimits())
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
    def events(self, request: dict) -> Iterable[dict]: ...
    def cancel(self, turn: str) -> dict: ...
    def inspect(self, turn: str) -> dict: ...


@dataclass(frozen=True, slots=True)
class SnapshotLimits:
    """Per-value JSON admission budgets; root depth is zero, aliases count again."""

    max_depth: int = 64
    max_occurrences: int = 100_000
    max_bytes: int = 8 * 1024 * 1024

    def __post_init__(self):
        for name in ("max_depth", "max_occurrences", "max_bytes"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError("snapshot allowances must be finite nonnegative integers")


def _snapshot(value, limits: SnapshotLimits):
    """Bound expanded JSON before copying, with iterative, chunked admission.

    Count the ASCII spelling of json.dumps(allow_nan=False, ensure_ascii=True)
    with its default separators. No complete serialized string is necessary.
    """
    def members(item):
        for key, child in item.items():
            if type(key) is not str:
                raise ValueError
            yield key
            yield child

    size = occurrences = 0

    def charge(amount):
        nonlocal size
        size += amount
        if size > limits.max_bytes:
            raise ValueError

    active = set()
    stack = [(iter((value,)), 0, None)]
    try:
        while stack:
            children, depth, identity = stack[-1]
            try:
                item = next(children)
            except StopIteration:
                stack.pop()
                if identity is not None:
                    active.remove(identity)
                continue
            occurrences += 1
            if occurrences > limits.max_occurrences or depth > limits.max_depth:
                raise ValueError
            kind = type(item)
            if kind in (dict, list):
                identity = id(item)
                if identity in active:
                    raise ValueError
                # Brackets/braces, comma-space separators, and colon-space pairs.
                charge(2 + max(0, len(item) - 1) * 2 + (len(item) * 2 if kind is dict else 0))
                active.add(identity)
                stack.append((members(item) if kind is dict else iter(item), depth + 1, identity))
            elif kind is str:
                # Every scalar needs at least one ASCII byte; reject huge source
                # strings before even slicing them. Escaping uses fixed chunks.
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
                # Avoid decimal conversion of a giant integer under a tiny cap.
                if kind is int and (item.bit_length() - 1) * 3 // 10 + 1 > limits.max_bytes - size:
                    raise ValueError
                charge(len(json.dumps(item, allow_nan=False)))
            else:
                raise ValueError

        # Only admitted graphs are expanded. Iterative copying also supports
        # explicitly larger depth budgets without relying on Python recursion.
        def shell(item):
            return {} if type(item) is dict else [] if type(item) is list else item

        result = shell(value)
        copies = []
        if type(value) in (dict, list):
            copies.append((value, result, iter(value.items()) if type(value) is dict else enumerate(value)))
        while copies:
            source, target, children = copies[-1]
            try:
                key, child = next(children)
            except StopIteration:
                copies.pop()
                continue
            detached = shell(child)
            if type(source) is dict:
                target[key] = detached
            else:
                target.append(detached)
            if type(child) in (dict, list):
                copies.append((child, detached, iter(child.items()) if type(child) is dict else enumerate(child)))
        return result
    except (ValueError, TypeError, RecursionError):
        raise ValueError("Provider values must be finite scalar-Unicode JSON with string keys within snapshot allowances") from None


def _identifier(value):
    if not isinstance(value, str) or not value.strip():
        raise ResponsesProtocolError("Provider identity must be a nonempty string")
    if any(0xD800 <= ord(c) <= 0xDFFF for c in value):
        raise ResponsesProtocolError("Provider identity must contain Unicode scalar values")
    return value


def _remote_observation(value, limits: SnapshotLimits) -> dict:
    """Admit completed callback evidence without entering deferred work."""
    if type(value) is not dict:
        # Dispose only fresh native coroutines, without running body or finalizer
        # code. Started work and other deferred values stay caller-owned.
        if inspect.iscoroutine(value) and inspect.getcoroutinestate(value) == inspect.CORO_CREATED:
            value.close()
        raise ResponsesProtocolError("Invalid provider remote operation evidence") from None
    try:
        return _snapshot(value, limits)
    except ValueError:
        raise ResponsesProtocolError("Invalid provider remote operation evidence") from None


class _CapabilityBoundary:
    def __init__(self, capabilities, snapshot_limits):
        if not isinstance(capabilities, ProviderCapabilities):
            raise TypeError("capabilities must be ProviderCapabilities")
        self._capabilities = capabilities
        if not isinstance(snapshot_limits, SnapshotLimits):
            raise TypeError("snapshot_limits must be SnapshotLimits")
        self._snapshot_limits = snapshot_limits

    @property
    def snapshot_limits(self) -> SnapshotLimits:
        return self._snapshot_limits

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._capabilities

    def require(self, required: ProviderCapabilities) -> None:
        self.capabilities.require(required)

    def validate_request(self, payload: dict, *, streaming: bool = False) -> dict:
        """Return an admitted copy without I/O; use before durable runners too."""
        payload = _snapshot(payload, self.snapshot_limits)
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


def _check_child(parent: str | None, child) -> None:
    if parent is not None and child == parent:
        raise ResponsesProtocolError("Streamed response cannot be its own parent") from None


def _check_parent(expected: str | None, response, *, streaming: bool = False) -> None:
    if not isinstance(response, dict):
        return
    if streaming:
        _check_child(expected, response.get("id"))
    if "previous_response_id" in response:
        actual = response["previous_response_id"]
        if type(actual) is not type(expected) or actual != expected:
            raise ResponsesProtocolError("Response previous_response_id mismatch") from None


def _check_event_parent(expected: str | None, event, *, streaming: bool) -> None:
    if isinstance(event, dict):
        if streaming:
            _check_child(expected, event.get("response_id"))
        _check_parent(expected, event.get("response"), streaming=streaming)


@contextmanager
def _check_failure_parent(expected: str | None, *, streaming: bool = False):
    try:
        yield
    except Exception as error:
        _check_parent(expected, getattr(error, "response", None), streaming=streaming)
        _check_event_parent(expected, getattr(error, "event", None), streaming=streaming)
        raise


def _check_cleanup(work, message):
    if inspect.isawaitable(work) or inspect.isgenerator(work) or inspect.isasyncgen(work):
        if ((inspect.iscoroutine(work) and inspect.getcoroutinestate(work) == inspect.CORO_CREATED)
                or (inspect.isgenerator(work) and inspect.getgeneratorstate(work) == inspect.GEN_CREATED)):
            work.close()
        raise TypeError(message) from None


class _ParentCheckedEvents(Iterator[dict]):
    """Acquire before the owner's cancellation checkpoint; never prefetch."""

    def __init__(self, stream, parent: str | None, snapshot_limits: SnapshotLimits):
        if not callable(getattr(stream, "close", None)):
            raise TypeError("client.stream(payload) must return a closeable stream")
        self._parent = parent
        self._snapshot_limits = snapshot_limits
        self._resources = [stream]
        self._reader = None
        self._cleanup_error = None

    @contextmanager
    def _guard(self):
        try:
            with _check_failure_parent(self._parent, streaming=True):
                yield
        except BaseException as error:
            primary, evidence = error, None
            try:
                if isinstance(error, ResponsesProviderError):
                    try:
                        evidence = _snapshot({"response": error.response, "event": error.event}, self._snapshot_limits)
                    except ValueError:
                        primary = ResponsesProtocolError("Invalid linked failure evidence")
                        raise primary from None
            finally:
                try:
                    self._release()
                except BaseException as cleanup_error:
                    raise primary from cleanup_error
                finally:
                    if evidence is not None:
                        error.response, error.event = evidence["response"], evidence["event"]
            raise

    def __iter__(self):
        if self._resources and self._reader is None:
            with self._guard():
                stream = self._resources[0]
                self._reader = iter(stream)
                if self._reader is not stream:
                    self._resources.append(self._reader)
        return self

    def __next__(self):
        if not self._resources:
            raise StopIteration
        iter(self)
        with self._guard():
            event = next(self._reader)
            _check_event_parent(self._parent, event, streaming=True)
            return event

    def _release(self):
        if not self._resources:
            return
        resource = self._resources.pop()
        try:
            with _check_failure_parent(self._parent, streaming=True):
                close = getattr(resource, "close", None)
                if not self._resources or callable(close):
                    _check_cleanup(close(), "stream close must complete synchronously")
        except BaseException as error:
            if self._cleanup_error is None or (isinstance(self._cleanup_error, Exception)
                                               and not isinstance(error, Exception)):
                self._cleanup_error = error
            raise self._cleanup_error
        finally:
            self._reader = None
            self._release()

    def close(self):
        try:
            self._release()
            if self._cleanup_error is not None:
                raise self._cleanup_error
        finally:
            self._cleanup_error = None


class ResponsesProvider(_CapabilityBoundary):
    """Admit capabilities and correlate supplied continuation parent echoes.

    Optional remote operations are injected deliberately. ResponsesClient itself
    implements neither cancellation nor outcome retrieval.
    """

    def __init__(self, client: ResponsesProtocol, *, capabilities: ProviderCapabilities,
                 verify_tool_root: bool = False,
                 snapshot_limits: SnapshotLimits = SnapshotLimits(),
                 cancel: Callable[[str], dict] | None = None,
                 inspect: Callable[[str], dict] | None = None):
        super().__init__(capabilities, snapshot_limits)
        if type(verify_tool_root) is not bool:
            raise TypeError("verify_tool_root must be a bool")
        self._verify_tool_root = verify_tool_root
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

    def _requires_parent_check(self, request: dict) -> bool:
        return "previous_response_id" in request or (self._verify_tool_root and bool(request.get("tools")))

    def create(self, payload: dict) -> dict:
        request = self.validate_request(payload)
        if not self._requires_parent_check(request):
            return self._client.create(request)
        parent = request.get("previous_response_id")
        with _check_failure_parent(parent):
            response = self._client.create(request)
        _check_parent(parent, response)
        return response

    def stream(self, payload: dict) -> Iterator[dict]:
        # Validate eagerly, even though the underlying transport may be lazy.
        request = self.validate_request(payload, streaming=True)
        if not self._requires_parent_check(request):
            return self._client.stream(request)
        parent = request.get("previous_response_id")
        with _check_failure_parent(parent, streaming=True):
            return _ParentCheckedEvents(self._client.stream(request), parent, self.snapshot_limits)

    def cancel_response(self, response_id: str) -> dict:
        """Return detached acknowledgement evidence; do not assert quiescence."""
        if not self.capabilities.cancellation:
            raise UnsupportedCapability("cancellation")
        return _remote_observation(self._cancel(_identifier(response_id)), self.snapshot_limits)

    def inspect_response(self, response_id: str) -> dict:
        if not self.capabilities.outcome_inspection:
            raise UnsupportedCapability("outcome_inspection")
        result = _remote_observation(self._inspect(_identifier(response_id)), self.snapshot_limits)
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

    def __init__(self, protocol: FixtureProtocol, *, capabilities: ProviderCapabilities,
                 snapshot_limits: SnapshotLimits = SnapshotLimits(), include_usage_details: bool = False):
        super().__init__(capabilities, snapshot_limits)
        if type(include_usage_details) is not bool:
            raise TypeError("include_usage_details must be a bool")
        self._include_usage_details = include_usage_details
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
            raw = _snapshot(raw, self.snapshot_limits)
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
                               "status": "completed" if raw["state"] == "done" else "incomplete",
                               "name": _identifier(segment.get("function")), "arguments": segment["json"]})
            else:
                raise ResponsesProtocolError("Unsupported fixture segment")
        result = {"id": identifier, "status": _FIXTURE_STATES[raw["state"]],
                  "output": output, "provider_evidence": raw}
        if "tokens" in raw:
            tokens = raw["tokens"]
            allowed = {"read", "written", "reused"}
            if self._include_usage_details:
                allowed.update({"total", "reasoning"})
            if type(tokens) is not dict or tokens.keys() - allowed or any(
                value is not None and (type(value) is not int or value < 0)
                for value in tokens.values()
            ):
                raise ResponsesProtocolError("Invalid fixture usage counters")
            result["usage"] = {"input_tokens": tokens.get("read"), "output_tokens": tokens.get("written"),
                               "input_tokens_details": {"cached_tokens": tokens.get("reused")}}
            if self._include_usage_details:
                result["usage"]["total_tokens"] = tokens.get("total")
                result["usage"]["output_tokens_details"] = {"reasoning_tokens": tokens.get("reasoning")}
        return result

    def create(self, payload: dict) -> dict:
        request = self._encode(self.validate_request(payload))
        result = self._decode(self._protocol.submit(request))
        if result["status"] == "unknown":
            raise ProviderOutcomeUnknown(result["id"], result["provider_evidence"],
                                         snapshot_limits=self.snapshot_limits)
        if result["status"] in ("failed", "cancelled"):
            raise ResponsesProviderError(response=result)
        return result

    def stream(self, payload: dict) -> Iterator[dict]:
        request = self._encode(self.validate_request(payload, streaming=True))

        def converted():
            stream = iter(self._protocol.events(request))
            primary = None
            try:
                while True:
                    try:
                        raw = next(stream)
                    except StopIteration:
                        return
                    try:
                        raw = _snapshot(raw, self.snapshot_limits)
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
        return _snapshot(self._protocol.cancel(_identifier(response_id)), self.snapshot_limits)

    def inspect_response(self, response_id: str) -> dict:
        if not self.capabilities.outcome_inspection:
            raise UnsupportedCapability("outcome_inspection")
        result = self._decode(self._protocol.inspect(_identifier(response_id)))
        if result["id"] != response_id:
            raise ResponsesProtocolError("Inspection response identity mismatch")
        return result
