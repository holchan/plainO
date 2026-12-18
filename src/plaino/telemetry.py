"""Caller-owned, content-free measurements and usage across Responses rounds."""

from collections.abc import Callable, Mapping
from fractions import Fraction
import math
from types import CoroutineType, GeneratorType
from typing import Literal


FinalStatus = Literal["completed", "failed", "cancelled", "incomplete"]
_FINAL_STATUSES = ("completed", "failed", "cancelled", "incomplete")
_TOKEN_FIELDS = ("input_tokens", "output_tokens", "cached_tokens", "total_tokens", "reasoning_tokens")
_EVENT_TYPES = frozenset({
    "response.created", "response.queued", "response.in_progress",
    "response.completed", "response.failed", "response.cancelled",
    "response.incomplete", "error",
    "response.output_item.added", "response.output_item.done",
    "response.content_part.added", "response.content_part.done",
    "response.output_text.delta", "response.output_text.done",
    "response.output_text.annotation.added",
    "response.refusal.delta", "response.refusal.done",
    "response.function_call_arguments.delta", "response.function_call_arguments.done",
    "response.reasoning_summary_part.added", "response.reasoning_summary_part.done",
    "response.reasoning_summary_text.delta", "response.reasoning_summary_text.done",
})


def _validate_count(value: object) -> None:
    if value is not None and (type(value) is not int or value < 0):
        raise ValueError("token counts must be nonnegative integers or None")


def _usage(response: object, *, include_usage_details: bool) -> dict[str, int | None]:
    """Read only reported counters; neither estimate nor coerce missing usage."""
    if response is None:
        response = {}
    if not isinstance(response, Mapping):
        raise ValueError("terminal response must be a mapping or None")
    usage = response.get("usage")
    if usage is None:
        usage = {}
    if not isinstance(usage, Mapping):
        raise ValueError("usage must be a mapping or None")
    details = usage.get("input_tokens_details")
    if details is None:
        details = {}
    if not isinstance(details, Mapping):
        raise ValueError("input_tokens_details must be a mapping or None")
    result = {
        "input_tokens": usage.get("input_tokens"),
        "output_tokens": usage.get("output_tokens"),
        "cached_tokens": details.get("cached_tokens"),
    }
    if include_usage_details:
        output_details = usage.get("output_tokens_details")
        if output_details is None:
            output_details = {}
        if not isinstance(output_details, Mapping):
            raise ValueError("output_tokens_details must be a mapping or None")
        result["total_tokens"] = usage.get("total_tokens")
        result["reasoning_tokens"] = output_details.get("reasoning_tokens")
    for value in result.values():
        _validate_count(value)
    return result


def summarize_usage(
    rounds: tuple[tuple[str, Mapping[str, object]], ...], *, max_rounds: int,
) -> dict[str, dict[str, int | None]]:
    """Summarize reported counters from distinct (round ID, snapshot) pairs.

    A complete total requires a report from every round and at least one
    report. Only the five known snapshot counters contribute to the result.
    """
    if type(max_rounds) is not int or max_rounds < 1:
        raise ValueError("max_rounds must be a positive integer")
    if type(rounds) is not tuple:
        raise TypeError("rounds must be a tuple")
    if len(rounds) > max_rounds:
        raise ValueError("round count exceeds max_rounds")

    seen = set()
    subtotals = dict.fromkeys(_TOKEN_FIELDS, 0)
    reports = dict.fromkeys(_TOKEN_FIELDS, 0)
    for pair in rounds:
        if type(pair) is not tuple or len(pair) != 2:
            raise ValueError("each round must be a (round ID, snapshot) pair")
        identity, snapshot = pair
        if type(identity) is not str or not identity.strip():
            raise ValueError("round ID must be a nonblank string")
        if identity in seen:
            raise ValueError("duplicate round ID")
        seen.add(identity)
        if not isinstance(snapshot, Mapping):
            raise ValueError("round snapshot must be a mapping")
        usage = snapshot.get("usage")
        if usage is None:
            continue
        if not isinstance(usage, Mapping):
            raise ValueError("usage must be a mapping or None")
        for field in _TOKEN_FIELDS:
            value = usage.get(field)
            _validate_count(value)
            if value is not None:
                subtotals[field] += value
                reports[field] += 1

    return {
        field: {
            "reported_subtotal": subtotals[field],
            "reporting_rounds": reports[field],
            "total": subtotals[field] if rounds and reports[field] == len(rounds) else None,
        }
        for field in _TOKEN_FIELDS
    }


class TurnTelemetry:
    """Own one turn's metrics, with a required monotonic clock in seconds.

    Construct immediately before submission. Call record for each decoded event,
    and finish when a local stop has no terminal event. The first terminal fact
    wins. This object does not own transport, cancellation, storage or dispatch;
    callers serialize access and route only this turn's events here.
    """

    def __init__(self, *, clock: Callable[[], int | float],
                 include_usage_details: bool = False) -> None:
        if not callable(clock):
            raise TypeError("clock must be callable")
        if type(include_usage_details) is not bool:
            raise TypeError("include_usage_details must be a bool")
        self._include_usage_details = include_usage_details
        self._clock = clock
        self._last_time: int | float | None = None
        self._started, _ = self._sample_time()
        self._last_time = self._started
        self._first_event: float | None = None
        self._first_text: float | None = None
        self._total: float | None = None
        self._status = "in_progress"
        self._usage: dict[str, int | None] = _usage(
            None, include_usage_details=self._include_usage_details,
        )
        self._event_count = 0
        self._event_counts: dict[str, int] = {}

    def _sample_time(self) -> tuple[int | float, float]:
        value = self._clock()
        if type(value) not in (int, float):
            # Close only native deferred results. A wrapper may have started one,
            # so cleanup can run caller code; its failure must not replace the
            # fixed admission error. Async finalization stays caller-owned.
            if type(value) in (CoroutineType, GeneratorType):
                try:
                    value.close()
                except BaseException:
                    pass
            raise ValueError("clock must return finite monotonic seconds") from None
        try:
            now = float(value)
        except OverflowError:
            raise ValueError("clock must return finite monotonic seconds") from None
        if not math.isfinite(now):
            raise ValueError("clock must return finite monotonic seconds")
        elapsed = 0.0
        if self._last_time is not None:
            if value < self._last_time:
                raise ValueError("clock must return nondecreasing finite elapsed seconds")
            # Subtract before float conversion. Mixed arithmetic otherwise rounds
            # the integer operand; Fraction preserves only the supplied float bits.
            difference = (value - self._started if type(value) is type(self._started)
                          else Fraction(value) - Fraction(self._started))
            try:
                elapsed = float(difference)
            except OverflowError:
                raise ValueError("clock must return nondecreasing finite elapsed seconds") from None
            if not math.isfinite(elapsed):
                raise ValueError("clock must return nondecreasing finite elapsed seconds")
        return value, elapsed

    def record(self, event: Mapping[str, object]) -> None:
        """Observe an event without retaining its contents or arbitrary names.

        Counts include duplicates and late deliveries. Once terminal, later
        events cannot change latency, text timing, usage or status.
        Required mapping reads and validation precede clock sampling and state
        changes. Lookup exceptions propagate; invalid measurements raise ValueError.
        """
        if not isinstance(event, Mapping):
            raise TypeError("event must be a mapping")
        event_type = event.get("type")
        if not isinstance(event_type, str) or not event_type:
            raise ValueError("event type must be a nonempty string")
        status = None
        if event_type == "error":
            status = "failed"
        elif event_type.startswith("response."):
            suffix = event_type.removeprefix("response.")
            if suffix in _FINAL_STATUSES:
                status = suffix
        usage = self._usage
        active = self._status == "in_progress"
        if active and status is not None:
            usage = _usage(
                event.get("response"), include_usage_details=self._include_usage_details,
            )
        first_text = False
        if active and self._first_text is None and event_type == "response.output_text.delta":
            delta = event.get("delta")
            first_text = isinstance(delta, str) and bool(delta)
        bucket = event_type if event_type in _EVENT_TYPES else "other"
        now, elapsed = self._sample_time()
        self._last_time = now
        self._event_count += 1
        self._event_counts[bucket] = self._event_counts.get(bucket, 0) + 1
        if active:
            if self._first_event is None:
                self._first_event = elapsed
            if first_text:
                self._first_text = elapsed
            if status is not None:
                self._status = status
                self._total = elapsed
                self._usage = usage

    def finish(self, status: FinalStatus) -> None:
        """Record a local outcome; a repeated finalization is a no-op.

        cancelled describes the caller's local stop, not remote quiescence.
        Usage stays unknown if no terminal provider event supplied it.
        """
        if status not in _FINAL_STATUSES:
            raise ValueError("status must be completed, failed, cancelled or incomplete")
        if self._status != "in_progress":
            return
        now, elapsed = self._sample_time()
        self._last_time = now
        self._status = status
        self._total = elapsed

    def snapshot(self) -> dict[str, object]:
        """Return a detached JSON-compatible measurement, without reading time."""
        return {
            "status": self._status,
            "time_to_first_event_seconds": self._first_event,
            "time_to_first_text_seconds": self._first_text,
            "total_latency_seconds": self._total,
            "usage": dict(self._usage),
            "event_count": self._event_count,
            "event_counts": dict(self._event_counts),
        }
