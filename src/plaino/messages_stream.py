"""Translate one native Messages text stream for plainO's existing stream owners."""

from collections.abc import Iterable, Iterator
from contextlib import ExitStack
import inspect
from typing import Protocol

from .providers import (
    ProviderCapabilities, SnapshotLimits, UnsupportedCapability, _CapabilityBoundary,
    _identifier, _snapshot,
)
from .responses import ResponsesProtocolError


class MessagesStreamClient(Protocol):
    """The host owns transport and SSE framing; yield decoded native data objects."""

    def stream(self, native_request: dict) -> Iterable[dict]: ...


_SUPPORTED = ProviderCapabilities(message_roles={"user", "assistant"}, instructions=True,
                                  streaming=True, usage=True)


def _check(condition):
    if not condition:
        raise ResponsesProtocolError("Invalid Messages text stream sequence")


def _object(value):
    _check(type(value) is dict)
    return value


def _usage(counters, native):
    if native is None:
        return
    for key, value in _object(native).items():
        if key in ("input_tokens", "output_tokens", "cache_creation_input_tokens",
                   "cache_read_input_tokens", "total_tokens"):
            _check(type(value) is int and value >= 0)
            counters[key] = value
    if "cache_read_input_tokens" in counters:
        counters["input_tokens_details"] = {"cached_tokens": counters["cache_read_input_tokens"]}


def _match_identity(event, identity):
    for key in ("id", "message_id", "response_id"):
        _check(event.get(key, identity) == identity)


class _Message:
    def __init__(self, start, max_text_bytes):
        _check(start.get("type") == "message_start" and start.get("stop_reason") is None)
        message = _object(start.get("message"))
        self.identity = _identifier(message.get("id"))
        _match_identity(start, self.identity)
        _match_identity(message, self.identity)
        _check(message.get("type", "message") == "message" and
               message.get("role", "assistant") == "assistant" and
               message.get("content", []) == [] and message.get("stop_reason") is None and
               message.get("error") is None and start.get("error") is None)
        self.model = {} if "model" not in message else {"model": _identifier(message["model"])}
        self.usage = {}
        _usage(self.usage, message.get("usage"))
        self.remaining = max_text_bytes
        self.content = []
        self.fragments = None
        self.finish = None

    def accept(self, event):
        kind = event.get("type")
        _match_identity(event, self.identity)
        _check("message" not in event and event.get("error") is None)
        _check("content_block" not in event or kind == "content_block_start")
        _check("delta" not in event or kind in ("content_block_delta", "message_delta"))
        _check(event.get("stop_reason") is None or kind in ("message_delta", "message_stop"))
        if kind == "ping":
            return None
        if kind == "message_stop":
            _check(self.finish is not None)
            return self._terminal(event)
        _check(self.finish is None)
        if kind == "message_delta":
            delta = _object(event.get("delta"))
            _match_identity(delta, self.identity)
            _check(self.fragments is None and
                   delta.get("stop_reason") in ("end_turn", "max_tokens"))
            _check(self.content or delta["stop_reason"] == "max_tokens")
            _check(event.get("stop_reason", delta["stop_reason"]) == delta["stop_reason"])
            _check(delta.get("stop_sequence") is None
                   or isinstance(delta.get("stop_sequence"), str))
            _usage(self.usage, event.get("usage"))
            self.finish = event
            return None

        index = event.get("index")
        _check(type(index) is int and index == len(self.content))
        if kind == "content_block_start":
            part = _object(event.get("content_block"))
            _check(self.fragments is None and part.get("type") == "text")
            self.fragments = []
        elif kind == "content_block_delta":
            part = _object(event.get("delta"))
            _check(self.fragments is not None and part.get("type") == "text_delta")
        else:
            _check(kind == "content_block_stop" and self.fragments is not None)
            self.content.append({"type": "output_text", "text": "".join(self.fragments)})
            self.fragments = None
            return None
        _match_identity(part, self.identity)
        text = part.get("text")
        _check(type(text) is str)
        self.remaining -= len(text.encode("utf-8"))
        if self.remaining < 0:
            raise ResponsesProtocolError("Messages stream exceeds text bound")
        if text:
            self.fragments.append(text)
            return {"type": "response.output_text.delta", "response_id": self.identity,
                    "item_id": self.identity, "output_index": 0, "content_index": index,
                    "delta": text, "provider_evidence": event}
        return None

    def _terminal(self, stop):
        reason = self.finish["delta"]["stop_reason"]
        _check(stop.get("stop_reason", reason) == reason)
        status = "completed" if reason == "end_turn" else "incomplete"
        message = {"id": self.identity, "type": "message", "role": "assistant",
                   "status": status, "content": self.content}
        response = {"id": self.identity, **self.model, "status": status,
                    "output": [message] if self.content else []}
        if self.usage:
            response["usage"] = self.usage
        if status == "incomplete":
            response["incomplete_details"] = {"reason": "max_output_tokens"}
        return {"type": "response." + status, "response": response,
                "provider_evidence": {"message_delta": self.finish, "message_stop": stop}}


def _close(resource):
    close = getattr(resource, "close", None)
    if callable(close):
        result = close()
        if inspect.iscoroutine(result) and inspect.getcoroutinestate(result) == inspect.CORO_CREATED:
            result.close()
        if inspect.isawaitable(result) or inspect.isgenerator(result) or inspect.isasyncgen(result):
            raise TypeError("Messages reader cleanup must be synchronous")


class MessagesTextStream(_CapabilityBoundary):
    """Opt-in synchronous, stateless Messages adapter. No tools or remote cancellation."""

    def __init__(self, client: MessagesStreamClient, *, max_tokens: int,
                 capabilities: ProviderCapabilities,
                 request_limits: SnapshotLimits = SnapshotLimits(),
                 event_limits: SnapshotLimits = SnapshotLimits(max_bytes=1024 * 1024),
                 max_events: int = 10_000, max_text_bytes: int = 4 * 1024 * 1024):
        super().__init__(capabilities, request_limits)
        _SUPPORTED.require(capabilities)
        self.require(ProviderCapabilities(streaming=True))
        if not isinstance(event_limits, SnapshotLimits):
            raise TypeError("event_limits must be SnapshotLimits")
        for limit in (max_tokens, max_events, max_text_bytes):
            if type(limit) is not int or limit <= 0:
                raise ValueError("Messages limits must be positive integers")
        stream = getattr(client, "stream", None)
        if not callable(stream) or any(inspect.iscoroutinefunction(method) or
                                       inspect.isasyncgenfunction(method)
                                       for method in (stream, getattr(stream, "__call__", None))):
            raise TypeError("client must provide synchronous stream(native_request)")
        self._client = client
        self._max_tokens = max_tokens
        self._event_limits = event_limits
        self._max_events = max_events
        self._max_text_bytes = max_text_bytes

    def validate_request(self, payload: dict, *, streaming: bool = True) -> dict:
        """Check both request shapes without opening the client; return a canonical copy."""
        if streaming is not True:
            raise UnsupportedCapability("non_streaming")
        return self._prepare(payload)[0]

    def _prepare(self, payload):
        request = super().validate_request(payload, streaming=True)
        if "previous_response_id" in request:
            raise UnsupportedCapability("previous_response_id")
        if request.keys() - {"model", "input", "instructions", "stream", "tools"}:
            raise UnsupportedCapability("request_field")
        if request.get("tools", []) != []:
            raise UnsupportedCapability("function_calls")
        if "instructions" in request and not self.capabilities.instructions:
            raise UnsupportedCapability("instructions")
        inputs = request["input"]
        if type(inputs) is str:
            inputs = [{"role": "user", "content": inputs}]
        if not inputs:
            raise ValueError("Messages requires input")
        messages = []
        for item in inputs:
            if type(item) is not dict:
                raise ValueError("Messages input entries must be dictionaries")
            if item.get("type", "message") != "message":
                raise UnsupportedCapability("input_type")
            if item.keys() - {"type", "role", "content"}:
                raise UnsupportedCapability("message_field")
            if item.get("role") not in self.capabilities.message_roles:
                raise UnsupportedCapability("message_roles")
            content = item.get("content")
            if type(content) is str:
                content = [{"type": "input_text", "text": content}]
            if type(content) is not list or not content:
                raise UnsupportedCapability("content_type")
            blocks = []
            for part in content:
                if (type(part) is not dict or set(part) != {"type", "text"} or
                        part["type"] != "input_text" or type(part["text"]) is not str):
                    raise UnsupportedCapability("content_type")
                blocks.append({"type": "text", "text": part["text"]})
            messages.append({"role": item["role"], "content": blocks})
        native = {"model": request["model"], "stream": True, "max_tokens": self._max_tokens,
                  "messages": messages}
        if request.get("instructions") is not None:
            native["system"] = request["instructions"]
        return request, _snapshot(native, self.snapshot_limits)

    def stream(self, payload: dict) -> Iterator[dict]:
        """Detach the request now; first pull opens exactly one native reader."""
        return self._events(self._prepare(payload)[1])

    def _events(self, native):
        message = None
        with ExitStack() as owned:
            source = self._client.stream(native)
            owned.callback(_close, source)
            reader = iter(source)
            if reader is not source:
                owned.callback(_close, reader)
            for _ in range(self._max_events):
                try:
                    raw = next(reader)
                except StopIteration:
                    raise ResponsesProtocolError("Messages stream ended before message_stop") from None
                try:
                    event = _object(_snapshot(raw, self._event_limits))
                except ValueError:
                    raise ResponsesProtocolError("Invalid or oversized Messages event") from None
                if message is None:
                    if event == {"type": "ping"}:
                        continue
                    message = _Message(event, self._max_text_bytes)
                    yield {"type": "response.created", "response": {
                        "id": message.identity, "status": "in_progress", **message.model},
                        "provider_evidence": event}
                    continue
                output = message.accept(event)
                if event["type"] == "message_stop":
                    break
                if output is not None:
                    yield output
            else:
                raise ResponsesProtocolError("Messages stream exceeds event bound")
        yield output
