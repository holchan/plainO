"""Compose one closeable Responses stream into bounded turn evidence.

This module owns the local lifecycle of a single caller-owned model turn.  It
does not retry, dispatch tool proposals, publish effects, or turn text deltas
into a completed answer.  The transport, event adapter, and telemetry remain
separate boundaries; this module only routes one explicit payload through them.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
import copy
import json
import time
from typing import Any

from .event_output import EventOutputLimits, OutputEvent, ResponsesEventAdapter
from .telemetry import TurnTelemetry


def _json_snapshot(value: object, *, label: str) -> object:
    """Validate strict JSON and return a detached value without echoing it."""
    try:
        encoded = json.dumps(value, ensure_ascii=False, allow_nan=False,
                             separators=(",", ":"))
        return json.loads(encoded)
    except (TypeError, ValueError, UnicodeError, RecursionError):
        raise ValueError(f"{label} must contain finite JSON values") from None


def _event_raw(event: dict) -> tuple[dict, str]:
    """Make the event evidence independent from provider-owned dictionaries."""
    try:
        encoded = json.dumps(event, ensure_ascii=True, allow_nan=False,
                             separators=(",", ":"))
        detached = json.loads(encoded)
    except (TypeError, ValueError, UnicodeError, RecursionError):
        raise ValueError("stream event must contain finite JSON values") from None
    if type(detached) is not dict:
        raise TypeError("stream event must be a JSON object")
    return detached, encoded


@dataclass(frozen=True, slots=True, init=False)
class StreamingTurnLimits:
    """Finite admission budgets for one stream composition.

    Character budgets count compact JSON/code points, matching the existing
    event adapter and formatter contracts.  ``max_raw_chars`` and
    ``max_raw_evidence_chars`` are accepted as equivalent names so callers can
    use the terminology from either boundary.
    """

    max_events: int
    max_raw_evidence_chars: int
    max_output_events: int
    max_output_chars: int
    max_event_chars: int
    max_depth: int
    max_nodes: int

    def __init__(
        self,
        max_events: int = 1000,
        max_raw_evidence_chars: int = 1_000_000,
        max_output_events: int = 1000,
        max_output_chars: int = 100_000,
        max_event_chars: int = 100_000,
        max_depth: int = 32,
        max_nodes: int = 10_000,
        *,
        max_raw_chars: int | None = None,
    ) -> None:
        if max_raw_chars is not None:
            if max_raw_evidence_chars != 1_000_000 and max_raw_chars != max_raw_evidence_chars:
                raise ValueError("max_raw_chars conflicts with max_raw_evidence_chars")
            max_raw_evidence_chars = max_raw_chars
        values = {
            "max_events": max_events,
            "max_raw_evidence_chars": max_raw_evidence_chars,
            "max_output_events": max_output_events,
            "max_output_chars": max_output_chars,
            "max_event_chars": max_event_chars,
            "max_depth": max_depth,
            "max_nodes": max_nodes,
        }
        for name, value in values.items():
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name, value in values.items():
            object.__setattr__(self, name, value)


@dataclass(frozen=True, slots=True)
class StreamingTurnResult:
    """Detached evidence and measurements for one consumed stream.

    ``status`` is ``completed`` or ``incomplete`` only after the corresponding
    validated provider terminal event.  ``partial`` means the iterator ended
    without that evidence; ``failed`` means a transport, provider, cancellation
    or validation boundary failed.  ``error`` is a content-free diagnostic
    category, never provider payload text.
    """

    status: str
    terminal_status: str | None
    response_id: str | None
    raw_evidence: tuple[dict, ...]
    output_events: tuple[OutputEvent, ...]
    telemetry: dict[str, object]
    error: str | None = None

    @property
    def raw_events(self) -> tuple[dict, ...]:
        return self.raw_evidence

    @property
    def outputs(self) -> tuple[OutputEvent, ...]:
        return self.output_events

    @property
    def evidence(self) -> tuple[dict, ...]:
        return self.raw_evidence

    @property
    def metrics(self) -> dict[str, object]:
        return dict(self.telemetry)

    @property
    def usage(self) -> object:
        return self.telemetry["usage"]


class StreamingTurnError(RuntimeError):
    """Optional wrapper for callers that request exception-based failures."""

    def __init__(self, message: str, *, result: StreamingTurnResult,
                 cause: BaseException | None = None) -> None:
        super().__init__(message)
        self.result = result
        self.cause = cause


def _response_identity(event: Mapping[str, object]) -> str | None:
    response = event.get("response")
    if isinstance(response, Mapping) and isinstance(response.get("id"), str):
        if response["id"]:
            return response["id"]
    value = event.get("response_id")
    return value if isinstance(value, str) and value else None


def _error_category(error: BaseException) -> str:
    message = str(error)
    if isinstance(error, ValueError) and message.startswith("stream exceeds "):
        return message
    name = type(error).__name__.lower()
    if "cancel" in name or "interrupt" in name:
        return "cancelled"
    if "provider" in name:
        return "provider_error"
    if "protocol" in name or "json" in name or "value" in name or "type" in name:
        return "malformed_event"
    if "transport" in name or "connection" in name or "timeout" in name:
        return "transport_failure"
    return "failed"


class StreamingTurn:
    """Own one explicit closeable stream and compose its accepted events.

    ``client.stream(payload)`` is called once during construction, while the
    provider's iterator remains lazy.  ``run`` closes that iterator on every
    exit, including adapter failure and local cancellation.  A failed ``run``
    re-raises its original exception; the detached partial result is available
    as ``result`` (and ``run(..., raise_errors=False)`` returns it instead).
    """

    def __init__(
        self,
        client: object,
        payload: Mapping[str, object],
        *,
        response_id: str | None = None,
        origin: str = "responses",
        turn: str | None = None,
        limits: StreamingTurnLimits = StreamingTurnLimits(),
        clock: Callable[[], float] = time.monotonic,
        cancellation: object | None = None,
    ) -> None:
        if not callable(getattr(client, "stream", None)):
            raise TypeError("client must provide stream(payload)")
        if type(payload) is not dict:
            raise TypeError("payload must be a dict")
        snapshot = _json_snapshot(payload, label="payload")
        if type(snapshot) is not dict:
            raise TypeError("payload must be a dict")
        if not isinstance(origin, str) or not origin:
            raise ValueError("origin must be a nonempty string")
        if turn is not None and (not isinstance(turn, str) or not turn):
            raise ValueError("turn must be a nonempty string or None")
        if response_id is not None and (not isinstance(response_id, str) or not response_id):
            raise ValueError("response_id must be a nonempty string or None")
        if not isinstance(limits, StreamingTurnLimits):
            raise TypeError("limits must be StreamingTurnLimits")
        if not callable(clock):
            raise TypeError("clock must be callable")

        self.client = client
        self.payload = snapshot
        self.response_id = response_id
        self.origin = origin
        self.turn = turn
        self.limits = limits
        self.cancellation = cancellation
        self.telemetry = TurnTelemetry(clock=clock)
        self._stream = client.stream(copy.deepcopy(snapshot))
        self._closed = False
        self._started = False
        self._result: StreamingTurnResult | None = None
        self._raw: list[dict] = []
        self._outputs: list[OutputEvent] = []
        self._raw_chars = 0
        self._output_chars = 0
        self._adapter: ResponsesEventAdapter | None = None
        self._terminal_status: str | None = None
        self._provider_failure: str | None = None

    @property
    def result(self) -> StreamingTurnResult | None:
        return self._result

    def _check_cancelled(self) -> None:
        token = self.cancellation
        if token is None:
            return
        checkpoint = getattr(token, "checkpoint", None)
        if callable(checkpoint):
            checkpoint()
            return
        is_set = getattr(token, "is_set", None)
        if callable(is_set) and is_set():
            raise RuntimeError("stream cancelled")
        if callable(token) and token():
            raise RuntimeError("stream cancelled")

    def _make_adapter(self, event: dict) -> ResponsesEventAdapter:
        response_id = self.response_id or _response_identity(event) or "response"
        self.response_id = response_id
        return ResponsesEventAdapter(
            response_id, origin=self.origin, turn=self.turn,
            limits=EventOutputLimits(
                max_events=self.limits.max_events,
                max_event_chars=self.limits.max_event_chars,
                max_total_chars=self.limits.max_raw_evidence_chars,
                max_depth=self.limits.max_depth,
                max_nodes=self.limits.max_nodes,
            ),
        )

    def _bind_adapter(self, event: dict) -> ResponsesEventAdapter:
        """Bind the adapter once an omitted early identity becomes known."""
        identity = _response_identity(event)
        if self._adapter is not None and self.response_id == "response" and identity:
            prior = self._raw
            self.response_id = identity
            self._adapter = self._make_adapter(event)
            self._outputs = []
            self._output_chars = 0
            for item in prior:
                outputs = self._adapter.feed(item)
                self._outputs.extend(outputs)
                self._output_chars += sum(len(output.event.text or "") for output in outputs)
        elif self._adapter is None:
            self._adapter = self._make_adapter(event)
        return self._adapter

    def _accept(self, event: object) -> None:
        """Admit one event and update the bounded owners only after validation."""
        if len(self._raw) >= self.limits.max_events:
            raise ValueError("stream exceeds event budget")
        if type(event) is not dict:
            raise TypeError("stream event must be a JSON object")
        detached, encoded = _event_raw(event)
        if self._raw_chars + len(encoded) > self.limits.max_raw_evidence_chars:
            raise ValueError("stream exceeds raw evidence budget")
        self._bind_adapter(detached)
        outputs = self._adapter.feed(detached)
        if len(self._outputs) + len(outputs) > self.limits.max_output_events:
            raise ValueError("stream exceeds output event budget")
        output_chars = sum(len(item.event.text or "") for item in outputs)
        if self._output_chars + output_chars > self.limits.max_output_chars:
            raise ValueError("stream exceeds output character budget")
        self.telemetry.record(detached)
        self._raw.append(detached)
        self._raw_chars += len(encoded)
        self._outputs.extend(outputs)
        self._output_chars += output_chars
        kind = detached.get("type")
        if kind in ("response.completed", "response.incomplete"):
            self._terminal_status = kind.removeprefix("response.")
        elif kind in ("error", "response.failed", "response.cancelled"):
            self._provider_failure = kind

    def _partial_result(self, status: str, error: str | None = None) -> StreamingTurnResult:
        telemetry = self.telemetry.snapshot()
        if status == "partial" and telemetry["status"] == "in_progress":
            telemetry["status"] = "incomplete"
        elif status == "failed" and telemetry["status"] == "in_progress":
            telemetry["status"] = "failed"
        elif status == "cancelled" and telemetry["status"] == "in_progress":
            telemetry["status"] = "cancelled"
        raw = _json_snapshot(self._raw, label="raw evidence")
        return StreamingTurnResult(
            status, self._terminal_status, self.response_id,
            tuple(raw),
            tuple(self._outputs), telemetry, error,
        )

    def _finish(self, status: str, error: str | None = None) -> StreamingTurnResult:
        if self._result is not None:
            return self._result
        try:
            if status == "partial":
                self.telemetry.finish("incomplete")
            elif status == "failed":
                self.telemetry.finish("failed")
            elif status == "cancelled":
                self.telemetry.finish("cancelled")
        except Exception:
            # A supplied clock is a measurement boundary.  It must not prevent
            # detached evidence and cleanup from being returned.
            if error is None:
                error = "telemetry_failure"
        self._result = self._partial_result(status, error)
        return self._result

    def close(self) -> StreamingTurnResult:
        """Close the provider iterator and record a local cancellation if needed."""
        if not self._closed:
            self._closed = True
            close = getattr(self._stream, "close", None)
            if callable(close):
                close()
        if self._result is None:
            self._finish("cancelled", "cancelled")
        return self._result

    def run(self, *, raise_errors: bool = False) -> StreamingTurnResult:
        """Consume events in arrival order and return detached composition state."""
        if type(raise_errors) is not bool:
            raise TypeError("raise_errors must be a bool")
        if self._result is not None:
            return self._result
        original_error: BaseException | None = None
        try:
            self._check_cancelled()
            self._started = True
            iterator: Iterator[object] = iter(self._stream)
            for event in iterator:
                self._check_cancelled()
                self._accept(event)
            status = self._terminal_status or ("failed" if self._provider_failure else "partial")
            result = self._finish(status)
        except Exception as error:
            original_error = error
            provider_event = getattr(error, "event", None)
            if isinstance(provider_event, dict):
                try:
                    self._accept(provider_event)
                except BaseException:
                    pass
            category = _error_category(error)
            status = "cancelled" if category == "cancelled" else "failed"
            result = self._finish(status, category)
        finally:
            close_error: BaseException | None = None
            if not self._closed:
                self._closed = True
                close = getattr(self._stream, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception as error:
                        close_error = error
            if original_error is None and close_error is not None:
                result = self._finish("failed", "stream_close_failure")
                original_error = close_error
        if original_error is not None and raise_errors:
            raise original_error
        return result

    consume = run


def compose_streamed_turn(
    client: object,
    payload: Mapping[str, object],
    **kwargs: Any,
) -> StreamingTurnResult:
    """Compose one stream; keyword options are those of :class:`StreamingTurn`."""
    return StreamingTurn(client, payload, **kwargs).run()


stream_turn = compose_streamed_turn
run_streaming_turn = compose_streamed_turn


__all__ = [
    "StreamingTurnLimits", "StreamingTurnResult", "StreamingTurnError",
    "StreamingTurn", "compose_streamed_turn", "stream_turn",
    "run_streaming_turn",
]
