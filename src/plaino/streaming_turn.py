"""Compose one closeable Responses stream into bounded turn evidence.

This module owns the local lifecycle of a single caller-owned model turn.  It
does not retry, dispatch tool proposals, publish effects, or turn text deltas
into a completed answer.  The transport, event adapter, and telemetry remain
separate boundaries; this module only routes one explicit payload through them.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from functools import partial
import copy
import inspect
import json
import time
import types
from typing import Any

from .cancellation import CancellationRequested
from .event_output import EventOutputLimits, OutputEvent, ResponsesEventAdapter
from .responses import ResponsesProtocolError, ResponsesProviderError, ResponsesTransportError
from .telemetry import TurnTelemetry


def _validate_request_keys(value: object, ancestors: set[int]) -> None:
    """Reject key coercion before serialization, allowing acyclic sharing."""
    if not isinstance(value, (dict, list, tuple)):
        return
    identity = id(value)
    if identity in ancestors:
        raise ValueError("Circular JSON container")
    ancestors.add(identity)
    try:
        if isinstance(value, dict):
            for key, member in value.items():
                if not isinstance(key, str):
                    raise ValueError("JSON object keys must be strings")
                _validate_request_keys(member, ancestors)
        else:
            for member in value:
                _validate_request_keys(member, ancestors)
    finally:
        ancestors.remove(identity)


def _json_snapshot(value: object, *, label: str) -> object:
    """Validate lossless UTF-8 JSON admission and detach without echoing it."""
    try:
        _validate_request_keys(value, set())
        encoded = json.dumps(value, ensure_ascii=False, allow_nan=False,
                             separators=(",", ":"))
        # A text-only round trip accepts lone surrogates that UTF-8 cannot carry.
        return json.loads(encoded.encode("utf-8"))
    except (TypeError, ValueError, UnicodeError, RecursionError):
        raise ValueError(
            f"{label} must contain finite, UTF-8 JSON values with string object keys"
        ) from None


class _BudgetExceeded(ValueError):
    """A composition admission limit, with a fixed content-free category."""


class _SequenceDiscontinuity(ValueError):
    """The next occurrence did not carry its promised sequence number."""


def _synchronous_stream(value: Any) -> Any:
    if inspect.isawaitable(value) or inspect.isasyncgen(value):
        if ((inspect.iscoroutine(value) and inspect.getcoroutinestate(value) == inspect.CORO_CREATED)
                or (inspect.isgenerator(value) and inspect.getgeneratorstate(value) == inspect.GEN_CREATED)):
            value.close()
        raise TypeError("stream and reader must be synchronous")
    return value


def _is_deferred_probe(probe: object, *, allow_generator: bool = False) -> bool:
    """Inspect effective Python invocation without calling or unwrapping wrappers."""
    # Binding descriptors can create temporary bound methods at each step.
    # Retain them so a later binding cannot reuse an earlier object's identity
    # and appear to be a cycle. Compare identity without caller-defined equality.
    seen: list[object] = []
    while not any(probe is visited for visited in seen):
        seen.append(probe)
        if allow_generator and (inspect.iscoroutinefunction(probe) or inspect.isasyncgenfunction(probe)):
            return True
        if inspect.ismethod(probe):
            # Descriptors can bind callable instances as well as functions.
            # Continue through their effective invocation implementation.
            probe = probe.__func__
        elif inspect.isfunction(probe) or inspect.isbuiltin(probe):
            if allow_generator:
                return inspect.isfunction(probe) and bool(probe.__code__.co_flags & inspect.CO_ITERABLE_COROUTINE)
            return (inspect.iscoroutinefunction(probe)
                    or inspect.isasyncgenfunction(probe)
                    or inspect.isgeneratorfunction(probe))
        else:
            # Special invocation looks up the raw descriptor on the type's MRO
            # and binds it to the instance. Class access can return a different
            # implementation, and an instance __call__ attribute is irrelevant.
            owner = type(probe)
            implementation = next((vars(base)["__call__"] for base in owner.__mro__
                                   if "__call__" in vars(base)), None)
            if implementation is None:
                return False
            if isinstance(probe, partial) and implementation is partial.__call__:
                # Native partial invocation uses its stored target, even if a
                # subclass shadows func via a property or __getattribute__.
                probe = partial.func.__get__(probe)
            elif (inspect.isbuiltin(implementation)
                  or type(implementation) in (
                      types.WrapperDescriptorType, types.MethodDescriptorType,
                      types.ClassMethodDescriptorType,
                  )):
                # C-level invocation descriptors are terminal. Binding one
                # creates a fresh method-wrapper whose own __call__ is another
                # C descriptor; traversing those wrappers never reaches a new
                # implementation and can retain an unbounded chain.
                return False
            else:
                bind = getattr(type(implementation), "__get__", None)
                probe = (bind(implementation, probe, owner) if bind is not None
                         else implementation)
    return False


def _validate_cancellation(token: object | None) -> None:
    if token is None:
        return
    checkpoint = getattr(token, "checkpoint", None)
    if callable(checkpoint):
        probes = (checkpoint,)
    else:
        # is_set can be false, so a callable predicate remains a possible probe.
        probes = (getattr(token, "is_set", None), token)
    if not any(callable(probe) for probe in probes):
        raise TypeError("cancellation must provide checkpoint(), is_set(), or be callable")
    for probe in probes:
        if callable(probe) and _is_deferred_probe(probe):
            raise TypeError("cancellation probes must be synchronous") from None


def _validate_on_output(callback: object | None) -> None:
    if callback is not None:
        if not callable(callback):
            raise TypeError("on_output must be callable or None") from None
        if _is_deferred_probe(callback):
            raise TypeError("on_output must be synchronous") from None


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


@dataclass(frozen=True, slots=True, init=False)
class NumberedStreamingTurnLimits(StreamingTurnLimits):
    """Require consecutive input events from first_sequence on each response."""

    first_sequence: int

    def __init__(self, first_sequence: int = 0, **budgets: int) -> None:
        if type(first_sequence) is not int or first_sequence < 0:
            raise ValueError("first_sequence must be a nonnegative integer")
        StreamingTurnLimits.__init__(self, **budgets)
        object.__setattr__(self, "first_sequence", first_sequence)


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
    cleanup_error: str | None = None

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
        return copy.deepcopy(self.telemetry)

    @property
    def usage(self) -> object:
        return copy.deepcopy(self.telemetry["usage"])


class StreamingTurnError(RuntimeError):
    """Optional wrapper for callers that request exception-based failures."""

    def __init__(self, message: str, *, result: StreamingTurnResult | None,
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
    if isinstance(error, (_BudgetExceeded, _SequenceDiscontinuity)):
        return str(error)
    if isinstance(error, (CancellationRequested, KeyboardInterrupt, GeneratorExit)):
        return "cancelled"
    if isinstance(error, ResponsesProviderError):
        return "provider_error"
    if isinstance(error, (ResponsesProtocolError, ValueError, TypeError)):
        return "malformed_event"
    if isinstance(error, (ResponsesTransportError, OSError)):
        return "transport_failure"
    return "failed"


class StreamingTurn:
    """Own one explicit closeable stream and compose its accepted events.

    The request is validated and detached, and provenance labels are admitted,
    before the clock is sampled or ``client.stream(payload)`` is called once
    during construction, while the provider's iterator remains lazy.
    ``run`` records the acquired event iterator once and closes it, then the
    distinct provider stream, on every exit, including adapter failure and
    local cancellation. ``run`` returns a
    detached result by default; ``raise_errors=True`` also re-raises the original
    exception after cleanup. Process-control exceptions always propagate.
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
        include_usage_details: bool = False,
        on_output: Callable[[OutputEvent], object] | None = None,
    ) -> None:
        _validate_on_output(on_output)
        if not callable(getattr(client, "stream", None)):
            raise TypeError("client must provide stream(payload)")
        if type(payload) is not dict:
            raise TypeError("payload must be a dict")
        snapshot = _json_snapshot(payload, label="payload")
        if type(snapshot) is not dict:
            raise TypeError("payload must be a dict")
        for name, value in (("origin", origin), ("turn", turn), ("response_id", response_id)):
            if value is None and name != "origin":
                continue
            if not isinstance(value, str) or not value or len(value) > 512:
                raise ValueError(
                    f"{name} must be a nonempty string of at most 512 characters"
                ) from None
            if any(0xD800 <= ord(character) <= 0xDFFF for character in value):
                raise ValueError(f"{name} must contain only Unicode scalar values") from None
        if not isinstance(limits, StreamingTurnLimits):
            raise TypeError("limits must be StreamingTurnLimits")
        if not callable(clock):
            raise TypeError("clock must be callable")
        _validate_cancellation(cancellation)

        self.client = client
        self.payload = snapshot
        self.response_id = response_id
        self.origin = origin
        self.turn = turn
        self.limits = limits
        self.cancellation = cancellation
        self._on_output = on_output
        self._observing = False
        self.telemetry = TurnTelemetry(clock=clock, include_usage_details=include_usage_details)
        self._stream = client.stream(copy.deepcopy(snapshot))
        if not callable(getattr(self._stream, "close", None)):
            raise TypeError("client.stream(payload) must return a closeable stream")
        self._closed = False
        self._iterator: Iterator[object] | None = None
        self._running = False
        self._result: StreamingTurnResult | None = None
        self._raw: list[dict] = []
        self._outputs: list[OutputEvent] = []
        self._output_chars = 0
        self._adapter: ResponsesEventAdapter | None = None
        self._terminal_status: str | None = None
        self._provider_failure: str | None = None
        self._measuring = False
        self._finish_error: BaseException | None = None
        self._invalid_cancellation = False

    @property
    def result(self) -> StreamingTurnResult | None:
        return self._result

    @staticmethod
    def _probe(probe: Callable[[], object], turn: StreamingTurn | None) -> object:
        value = probe()
        if (inspect.isawaitable(value) or inspect.isgenerator(value)
                or inspect.isasyncgen(value)):
            if turn is not None:
                turn._invalid_cancellation = True
            # Only unstarted native objects can be closed without entering
            # caller code. Started resources stay caller-owned: closing a
            # suspended one runs its finally blocks; a running one cannot close.
            # Async generators have no synchronous close; never run aclose().
            if ((inspect.iscoroutine(value)
                 and inspect.getcoroutinestate(value) == inspect.CORO_CREATED)
                    or (inspect.isgenerator(value)
                        and inspect.getgeneratorstate(value) == inspect.GEN_CREATED)):
                value.close()
            raise TypeError("cancellation probes must be synchronous") from None
        return value

    @classmethod
    def _check_cancelled(cls, token: object | None, turn: StreamingTurn | None = None) -> None:
        if token is None:
            return
        checkpoint = getattr(token, "checkpoint", None)
        if callable(checkpoint):
            cls._probe(checkpoint, turn)
            return
        is_set = getattr(token, "is_set", None)
        if callable(is_set) and cls._probe(is_set, turn):
            raise CancellationRequested("cancelled")
        if callable(token) and cls._probe(token, turn):
            raise CancellationRequested("cancelled")

    def _make_adapter(self, identity: str | None) -> ResponsesEventAdapter:
        return ResponsesEventAdapter(
            identity or "response", origin=self.origin, turn=self.turn,
            limits=EventOutputLimits(
                max_events=self.limits.max_events,
                max_event_chars=min(self.limits.max_event_chars,
                                    self.limits.max_raw_evidence_chars),
                max_total_chars=self.limits.max_raw_evidence_chars,
                max_depth=self.limits.max_depth,
                max_nodes=self.limits.max_nodes,
            ),
        )

    def _bind_adapter(self, event: dict) -> tuple[
        ResponsesEventAdapter, list[OutputEvent] | None, str | None,
    ]:
        """Stage identity binding without letting rejected evidence change it."""
        identity = self.response_id or _response_identity(event)
        if self._adapter is not None and (self.response_id is not None or identity is None):
            return self._adapter, None, identity
        adapter = self._make_adapter(identity)
        prior_outputs = []
        for item in self._raw:
            prior_outputs.extend(adapter.feed(item))
        return adapter, prior_outputs, identity

    def _accept(self, event: object) -> None:
        """Admit one event and update the bounded owners only after validation."""
        if len(self._raw) >= self.limits.max_events:
            raise _BudgetExceeded("stream exceeds event budget")
        if type(event) is not dict:
            raise TypeError("stream event must be a JSON object")
        if isinstance(self.limits, NumberedStreamingTurnLimits):
            sequence = event.get("sequence_number")
            if type(sequence) is not int or sequence != self.limits.first_sequence + len(self._raw):
                raise _SequenceDiscontinuity("sequence_discontinuity")
        # Validate shape, depth, width and size before serializing or copying.
        # The adapter's first output contains the detached canonical JSON.
        adapter, prior_outputs, identity = self._bind_adapter(event)
        try:
            outputs = adapter.feed(event)
        except ValueError as error:
            if str(error) == "stream exceeds total character budget" or (
                str(error) == "event exceeds character budget"
                and self.limits.max_raw_evidence_chars < self.limits.max_event_chars
            ):
                raise _BudgetExceeded("stream exceeds raw evidence budget") from error
            raise
        detached = json.loads(outputs[0].event.raw)
        kind = detached["type"]
        if kind in ("response.completed", "response.incomplete"):
            response = detached.get("response", {})
            if (not isinstance(response.get("id"), str) or not response["id"]
                    or type(response.get("output")) is not list
                    or response.get("error") is not None):
                raise ValueError("terminal event requires a valid response snapshot")
            if kind == "response.completed" and response.get("incomplete_details") is not None:
                raise ValueError("completed response declares incomplete details")
        if len(self._outputs) + len(outputs) > self.limits.max_output_events:
            raise _BudgetExceeded("stream exceeds output event budget")
        output_chars = sum(len(item.event.text or "") for item in outputs)
        if self._output_chars + output_chars > self.limits.max_output_chars:
            raise _BudgetExceeded("stream exceeds output character budget")
        self._measuring = True
        self.telemetry.record(detached)
        self._measuring = False
        self._adapter = adapter
        self.response_id = identity
        if prior_outputs is not None:
            self._outputs = prior_outputs
        self._raw.append(detached)
        self._outputs.extend(outputs)
        self._output_chars += output_chars
        if kind in ("response.completed", "response.incomplete"):
            self._terminal_status = kind.removeprefix("response.")
        elif kind in ("error", "response.failed", "response.cancelled"):
            self._provider_failure = kind
        if self._on_output is not None:
            for output in outputs:
                self._observing = True
                value = self._on_output(copy.deepcopy(output))
                if (inspect.isawaitable(value) or inspect.isgenerator(value)
                        or inspect.isasyncgen(value)):
                    # Dispose unstarted native objects without running caller
                    # bodies/finalizers. Other deferred resources stay caller-owned.
                    if ((inspect.iscoroutine(value)
                         and inspect.getcoroutinestate(value) == inspect.CORO_CREATED)
                            or (inspect.isgenerator(value)
                                and inspect.getgeneratorstate(value) == inspect.GEN_CREATED)):
                        value.close()
                    raise TypeError("on_output must be synchronous") from None
                self._observing = False

    def _finish(self, status: str, error: str | None = None, *,
                cleanup_error: str | None = None) -> StreamingTurnResult:
        if self._result is not None:
            return self._result
        try:
            if status == "partial":
                self.telemetry.finish("incomplete")
            elif status == "failed":
                self.telemetry.finish("failed")
            elif status == "cancelled":
                self.telemetry.finish("cancelled")
        except BaseException as measurement_error:
            # A supplied clock is a measurement boundary.  It must not prevent
            # detached evidence and cleanup from being returned.
            self._finish_error = measurement_error
            if error is None:
                error = "telemetry_failure"
            status = "failed"
        self._result = StreamingTurnResult(
            status, self._terminal_status, self.response_id,
            tuple(copy.deepcopy(self._raw)), tuple(self._outputs),
            self.telemetry.snapshot(), error, cleanup_error,
        )
        return self._result

    def _release(self) -> BaseException | None:
        if self._closed:
            return None
        self._closed = True
        error: BaseException | None = None
        # A wrapper may own resources independently of its consumed reader.
        # Release in acquisition order reversed, deduplicating by identity.
        resources = ((self._iterator, self._stream)
                     if self._iterator is not None and self._iterator is not self._stream
                     else (self._stream,))
        for resource in resources:
            release_error = self._close_resource(resource)
            if release_error is not None and (
                error is None or (isinstance(error, Exception)
                                  and not isinstance(release_error, Exception))
            ):
                # A later process-control exception must not be hidden by an
                # ordinary cleanup failure. Both releases are still attempted.
                error = release_error
        return error

    def _close_resource(self, resource: object) -> BaseException | None:
        try:
            close = getattr(resource, "close", None)
            if not callable(close) and resource is not self._stream:
                return None
            value = close()
            if (inspect.isawaitable(value) or inspect.isgenerator(value)
                    or inspect.isasyncgen(value)):
                # Dispose only native objects whose bodies have not started.
                # Closing suspended resources can run caller finalizers; custom
                # awaitables and async generators retain caller ownership.
                if ((inspect.iscoroutine(value)
                     and inspect.getcoroutinestate(value) == inspect.CORO_CREATED)
                        or (inspect.isgenerator(value)
                            and inspect.getgeneratorstate(value) == inspect.GEN_CREATED)):
                    value.close()
                raise TypeError("stream close must complete synchronously") from None
        except BaseException as error:
            return error
        return None

    def close(self) -> StreamingTurnResult:
        """Release owned resources without acquiring an iterator; record the result."""
        if self._result is not None:
            return self._result
        if self._running:
            raise RuntimeError("use cooperative cancellation while run() is active")
        error = self._release()
        result = self._finish(
            "failed" if error else "cancelled",
            "stream_close_failure" if error else "cancelled",
            cleanup_error="stream_close_failure" if error else None,
        )
        if error is not None and not isinstance(error, Exception):
            raise error
        if self._finish_error is not None and not isinstance(self._finish_error, Exception):
            raise self._finish_error
        return result

    def run(self, *, raise_errors: bool = False) -> StreamingTurnResult:
        """Consume events in arrival order and return detached composition state."""
        if type(raise_errors) is not bool:
            raise TypeError("raise_errors must be a bool")
        if self._result is not None:
            return self._result
        if self._running:
            raise RuntimeError("run() already owns this turn")
        self._running = True
        original_error: BaseException | None = None
        status, category = "partial", None
        try:
            self._iterator = _synchronous_stream(iter(self._stream))
            while True:
                self._check_cancelled(self.cancellation, self)
                try:
                    event = next(self._iterator)
                except StopIteration:
                    break
                self._check_cancelled(self.cancellation, self)
                self._accept(event)
                if self._terminal_status or self._provider_failure:
                    break
            if self._terminal_status:
                status = self._terminal_status
            elif self._provider_failure:
                status, category = "failed", "provider_error"
        except BaseException as error:
            original_error = error
            category = ("output_callback_failure" if self._observing else
                        "invalid_cancellation" if self._invalid_cancellation else
                        "telemetry_failure" if self._measuring else _error_category(error))
            if (not self._observing and isinstance(error, ResponsesProviderError)
                    and isinstance(error.event, dict)):
                try:
                    self._accept(error.event)
                except BaseException as evidence_error:
                    category = ("output_callback_failure" if self._observing else
                                "telemetry_failure" if self._measuring
                                else _error_category(evidence_error))
                    if self._observing or not isinstance(evidence_error, Exception):
                        original_error = evidence_error
            status = "cancelled" if category == "cancelled" else "failed"
        finally:
            close_error = self._release()
            if original_error is None and close_error is not None:
                status = "failed"
                if category is None:
                    category = "stream_close_failure"
                original_error = close_error
            result = self._finish(status, category,
                                  cleanup_error="stream_close_failure" if close_error else None)
            self._running = False
        for error in (original_error, close_error, self._finish_error):
            if error is not None and not isinstance(error, Exception):
                raise error
        if raise_errors:
            if original_error is not None:
                raise original_error
            if self._finish_error is not None:
                raise self._finish_error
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


@dataclass(frozen=True)
class _CheckedStream:
    open_stream: Callable[[dict], object]
    cancellation: object | None

    def stream(self, payload: dict) -> object:
        StreamingTurn._check_cancelled(self.cancellation)
        return _synchronous_stream(self.open_stream(payload))


class StreamedResponsesClient:
    """Expose one bounded synchronous stream per create, without owning continuation."""

    def __init__(
        self,
        client: object,
        *,
        limits: StreamingTurnLimits = StreamingTurnLimits(),
        on_output: Callable[[OutputEvent], object] | None = None,
        cancellation: object | None = None,
    ) -> None:
        stream = getattr(client, "stream", None)
        if not callable(stream) or _is_deferred_probe(stream, allow_generator=True):
            raise TypeError("client must provide synchronous stream(payload)")
        if not isinstance(limits, StreamingTurnLimits):
            raise TypeError("limits must be StreamingTurnLimits")
        _validate_on_output(on_output)
        _validate_cancellation(cancellation)
        self._client = _CheckedStream(stream, cancellation)
        self._limits = limits
        self._on_output = on_output

    def create(self, payload: dict) -> dict:
        """Return the admitted terminal snapshot only after successful stream cleanup."""
        if type(payload) is not dict:
            raise TypeError("payload must be a dict")
        if payload.get("stream", True) is not True:
            raise ValueError("stream must be true when supplied")
        turn = None
        try:
            StreamingTurn._check_cancelled(self._client.cancellation)
            turn = StreamingTurn(
                self._client, {**payload, "stream": True}, limits=self._limits,
                on_output=self._on_output, cancellation=self._client.cancellation,
            )
            result = turn.run(raise_errors=True)
        except Exception as error:
            result = turn.result if turn is not None else None
            raise StreamingTurnError("stream did not finish cleanly", result=result, cause=error) from error

        if (result.status not in ("completed", "incomplete") or result.terminal_status != result.status
                or result.error is not None or result.cleanup_error is not None):
            raise StreamingTurnError("stream has no clean terminal response", result=result)
        response = result.raw_evidence[-1]["response"]
        if not response["id"].strip():
            raise StreamingTurnError("terminal response requires a nonblank id", result=result)
        if result.status == "completed":
            has_answer = any(output.event.complete and output.event.kind == "assistant"
                             for output in result.output_events)
            if not has_answer and not any(item.get("type") == "function_call" for item in response["output"]):
                raise StreamingTurnError("expected assistant text, refusal or function call", result=result)
            for item in response["output"]:
                if item.get("type") == "message" and (
                    item.get("role") != "assistant" or item.get("status") != "completed"
                ):
                    raise StreamingTurnError("expected completed assistant message", result=result)
                if item.get("type") == "function_call" and (
                    item.get("status") != "completed"
                    or not isinstance(item.get("arguments"), str)
                    or any(not isinstance(item.get(key), str) or not item[key].strip()
                           for key in ("call_id", "name"))
                ):
                    raise StreamingTurnError("expected completed function call", result=result)
        return copy.deepcopy(response)


__all__ = [
    "StreamingTurnLimits", "NumberedStreamingTurnLimits", "StreamingTurnResult", "StreamingTurnError",
    "StreamingTurn", "StreamedResponsesClient", "compose_streamed_turn", "stream_turn",
    "run_streaming_turn",
]
