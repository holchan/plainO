"""Caller-owned, cooperative cancellation at explicit adapter checkpoints."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
import inspect
import math
import threading


class CancellationRequested(Exception):
    """A checkpoint observed a request; this is not evidence of remote stop."""

    def __init__(self, reason: str, *, turn_id: str | None = None) -> None:
        self.reason = reason
        self.turn_id = turn_id
        super().__init__(reason)


@dataclass(frozen=True, slots=True)
class CancellationSnapshot:
    """Independent local observations, recorded by the operation's owner."""

    turn_id: str | None
    requested: bool
    reason: str | None
    stopped: bool
    external_outcome_unknown: bool
    closed: bool

    def to_mapping(self) -> dict[str, object]:
        """Return a detached JSON-compatible mapping."""
        return asdict(self)


def _invoke(callback: Callable[[str], object], reason: str) -> None:
    result = callback(reason)
    if inspect.isawaitable(result) or inspect.isasyncgen(result) or inspect.isgenerator(result):
        if inspect.iscoroutine(result):
            result.close()
        elif inspect.isgenerator(result):
            result.close()
        raise TypeError("cancellation callbacks must be synchronous")


def _validate_unicode_scalars(value: str, *, name: str) -> None:
    # Avoid an encoding exception that could expose caller text in its chain.
    if any("\ud800" <= character <= "\udfff" for character in value):
        raise ValueError(f"{name} must contain only Unicode scalar values")


class CancellationToken:
    """One independent, thread-safe scope; no threads or I/O are started.

    The first request wins. Adapters check before new work and between stream
    items, then record actual local stop and external ambiguity independently.
    A checkpoint is cooperative, not atomic admission to an external service.
    """

    def __init__(self, *, turn_id: str | None = None) -> None:
        if turn_id is not None and (not isinstance(turn_id, str) or not turn_id.strip()):
            raise ValueError("turn_id must be a nonempty string or None")
        if turn_id is not None:
            _validate_unicode_scalars(turn_id, name="turn_id")
        self._turn_id = turn_id
        self._condition = threading.Condition(threading.Lock())
        self._requested = False
        self._reason: str | None = None
        self._stopped = False
        self._external_outcome_unknown = False
        self._closed = False
        self._callbacks: dict[object, Callable[[str], object]] = {}

    @property
    def turn_id(self) -> str | None:
        return self._turn_id

    @property
    def requested(self) -> bool:
        with self._condition:
            return self._requested

    @property
    def reason(self) -> str | None:
        with self._condition:
            return self._reason

    def request(self, reason: str = "cancelled") -> bool:
        """Store the first reason, wake waiters, then notify outside the lock.

        Return True for the first request and False thereafter, including after
        close. All eligible callbacks are attempted before failures are raised
        as an ExceptionGroup (BaseExceptionGroup for process-control failures).
        A failure never erases the request or enables a notification retry.
        """
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("cancellation reason must be a nonempty string")
        _validate_unicode_scalars(reason, name="cancellation reason")
        with self._condition:
            if self._requested:
                return False
            self._requested = True
            self._reason = reason
            pending = tuple(self._callbacks)
            self._condition.notify_all()

        errors: list[BaseException] = []
        for key in pending:
            # Claim one callback at a time so teardown can discard pending ones.
            with self._condition:
                callback = self._callbacks.pop(key, None)
            if callback is not None:
                try:
                    _invoke(callback, reason)
                except BaseException as error:
                    errors.append(error)
            # Dropping a caller-owned callback can run its resource finalizer.
            del callback
        if errors:
            raise BaseExceptionGroup("cancellation callbacks failed", errors)
        return True

    def checkpoint(self) -> None:
        """Raise CancellationRequested when requested; never record a stop."""
        with self._condition:
            reason = self._reason
        if reason is not None:
            raise CancellationRequested(reason, turn_id=self._turn_id)

    def subscribe(self, callback: Callable[[str], object]) -> Callable[[], None]:
        """Return an idempotent unsubscribe; notify late subscribers immediately.

        Callbacks are synchronous and receive the first reason once, outside
        locks. Unsubscribe/close discard unclaimed callbacks without joining
        those already claimed. A late callback failure also raises a group.
        """
        if not callable(callback):
            raise TypeError("callback must be callable")
        if (inspect.iscoroutinefunction(callback)
                or inspect.isasyncgenfunction(callback)
                or inspect.isgeneratorfunction(callback)
                or inspect.iscoroutinefunction(getattr(callback, "__call__", None))
                or inspect.isasyncgenfunction(getattr(callback, "__call__", None))
                or inspect.isgeneratorfunction(getattr(callback, "__call__", None))):
            raise TypeError("cancellation callbacks must be synchronous")
        key = object()
        with self._condition:
            if self._closed:
                raise RuntimeError("cancellation token is closed")
            reason = self._reason
            if reason is None:
                self._callbacks[key] = callback

        if reason is not None:
            try:
                _invoke(callback, reason)
            except BaseException as error:
                raise BaseExceptionGroup("cancellation callbacks failed", [error])

        def unsubscribe() -> None:
            with self._condition:
                removed = self._callbacks.pop(key, None)
            del removed

        return unsubscribe

    def mark_stopped(self) -> bool:
        """Record observed local exit after a request, independently of effects."""
        with self._condition:
            if not self._requested:
                raise RuntimeError("record local stop only after requesting cancellation")
            if self._stopped:
                return False
            self._stopped = True
            return True

    def mark_unknown(self) -> bool:
        """Record external ambiguity after a request; never infer it from stop.

        This observation is sticky. Store later reconciliation evidence in the
        caller's effect records rather than rewriting this cancellation scope.
        """
        with self._condition:
            if not self._requested:
                raise RuntimeError("record external ambiguity only after requesting cancellation")
            if self._external_outcome_unknown:
                return False
            self._external_outcome_unknown = True
            return True

    def snapshot(self) -> CancellationSnapshot:
        """Read all local facts together without calling user code."""
        with self._condition:
            return CancellationSnapshot(
                self._turn_id, self._requested, self._reason, self._stopped,
                self._external_outcome_unknown, self._closed,
            )

    def wait(self, timeout: float | None = None) -> bool:
        """Wait for request or teardown; return whether a request was observed.

        Closing an active token wakes waiters with False. A closed requested
        token returns True. Timeout is finite seconds in [0, TIMEOUT_MAX], or
        None for no deadline. Waiters wake before request callbacks finish.
        """
        if timeout is not None and (
            type(timeout) not in (int, float) or not 0 <= timeout <= threading.TIMEOUT_MAX
            or not math.isfinite(timeout)
        ):
            raise ValueError("timeout must be finite seconds in [0, TIMEOUT_MAX] or None")
        with self._condition:
            self._condition.wait_for(lambda: self._requested or self._closed, timeout)
            return self._requested

    def close(self) -> None:
        """Release pending callbacks and wake waiters, without claiming stop.

        Repeated close is harmless. Requests, checkpoints and observations still
        work after close; new subscriptions are rejected. Close never waits for
        a callback that has already been claimed by another thread.
        """
        with self._condition:
            self._closed = True
            pending = self._callbacks
            self._callbacks = {}
            self._condition.notify_all()
        pending.clear()


__all__ = ["CancellationRequested", "CancellationSnapshot", "CancellationToken"]
