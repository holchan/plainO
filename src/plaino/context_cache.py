"""Optional caller-owned storage of derived context, never source authority."""

from collections import OrderedDict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
import inspect
import json

from .context import ContextItem, Passage, Source


def _bound(name: str, value: int) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


def _scalar_text(name: str, value: str) -> None:
    # Inspect code points without creating a payload-bearing encoding exception.
    if any("\ud800" <= char <= "\udfff" for char in value):
        raise ValueError(f"{name} must contain only Unicode scalar values")


def _label(name: str, value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    _scalar_text(name, value)


@dataclass(frozen=True, slots=True)
class PassageRevision:
    """Exact source identity and half-open character range, without source text."""

    source: Source
    start: int
    end: int

    def __post_init__(self) -> None:
        if not isinstance(self.source, Source):
            raise TypeError("source must be a Source")
        for name in ("scope", "key", "revision", "role"):
            _label(f"source {name}", getattr(self.source, name))
        _bound("start", self.start)
        _bound("end", self.end)
        if self.end < self.start:
            raise ValueError("end must be at least start")

    @classmethod
    def from_passage(cls, passage: Passage) -> "PassageRevision":
        if not isinstance(passage, Passage):
            raise TypeError("expected a Passage")
        return cls(passage.source, passage.start, passage.end)


def _check_scope(scope: str, group: str, ref: PassageRevision) -> None:
    if group != "selected" and ref.source.scope != scope:
        raise ValueError(f"{group} scope must match the context scope")


def _passage_revisions(
    scope: str, group: str, passages: Iterable[Passage],
) -> tuple[PassageRevision, ...]:
    iterator = iter(passages)
    try:
        refs = []
        while True:
            try:
                passage = next(iterator)
            except StopIteration:
                break
            ref = PassageRevision.from_passage(passage)
            _check_scope(scope, group, ref)
            refs.append(ref)
    except BaseException as primary:
        try:
            _close_input(iterator)
        except BaseException as cleanup:
            raise primary from cleanup
        raise
    _close_input(iterator)
    return tuple(refs)


@dataclass(frozen=True, slots=True)
class ContextKey:
    """Ordered assembly inputs and the caller's governing instruction revision.

    Group iterables are copied to tuples; order and duplicates are significant.
    Revisions are opaque and are neither authenticated nor ordered by the cache.
    """

    scope: str
    instruction_revision: str
    instructions: tuple[PassageRevision, ...] = ()
    selected: tuple[PassageRevision, ...] = ()
    messages: tuple[PassageRevision, ...] = ()

    def __post_init__(self) -> None:
        for name in ("scope", "instruction_revision"):
            _label(name, getattr(self, name))
        for name in ("instructions", "selected", "messages"):
            refs = tuple(getattr(self, name))
            for ref in refs:
                if not isinstance(ref, PassageRevision):
                    raise TypeError("key groups must contain PassageRevision values")
                _check_scope(self.scope, name, ref)
            object.__setattr__(self, name, refs)

    @classmethod
    def from_passages(
        cls,
        scope: str,
        *,
        instruction_revision: str,
        instructions: Iterable[Passage] = (),
        selected: Iterable[Passage] = (),
        messages: Iterable[Passage] = (),
    ) -> "ContextKey":
        """Convert and synchronously release each passage iterator in group order.

        Stop at the first failure, chaining any cleanup error to the original.
        """
        _label("scope", scope)
        _label("instruction_revision", instruction_revision)
        return cls(
            scope, instruction_revision,
            _passage_revisions(scope, "instructions", instructions),
            _passage_revisions(scope, "selected", selected),
            _passage_revisions(scope, "messages", messages),
        )


def _key(value: ContextKey) -> None:
    if not isinstance(value, ContextKey):
        raise TypeError("key must be a ContextKey")


def _json_string_size(encoder: json.JSONEncoder, value: str) -> int:
    # JSON escapes each scalar independently. Count the enclosing quotes once,
    # discarding each chunk's quotes. At 256 characters, even six-character
    # escapes in a four-byte Python string leave encoding scratch below 64 KiB.
    size = 2
    for start in range(0, len(value), 256):
        size += len(encoder.encode(value[start:start + 256]).encode("utf-8")) - 2
    return size


def _entry_size(key: ContextKey, items: tuple[ContextItem, ...]) -> int:
    encoder = json.JSONEncoder(ensure_ascii=False, separators=(",", ":"))
    # [scope,revision,[...]] has six framing bytes, excluding string quotes.
    size = 6 + _json_string_size(encoder, key.scope)
    size += _json_string_size(encoder, key.instruction_revision)
    for index, item in enumerate(items):
        passage = item.passage
        source = passage.source
        # Eight fields: two brackets, seven commas, and an inter-item comma.
        size += 9 + int(index > 0)
        for value in (item.kind, source.scope, source.key, source.revision,
                      source.role, passage.text):
            size += _json_string_size(encoder, value)
        size += len(str(passage.start)) + len(str(passage.end))
    return size


def _close_input(iterator: Iterator[object]) -> None:
    close = getattr(iterator, "close", None)
    if close is None:
        return
    for probe in (close, getattr(close, "__call__", None)):
        if (inspect.iscoroutinefunction(probe) or inspect.isgeneratorfunction(probe)
                or inspect.isasyncgenfunction(probe)):
            raise TypeError("context cache input cleanup must be synchronous")
    result = close()
    if (inspect.isawaitable(result) or inspect.isgenerator(result)
            or inspect.isasyncgen(result)):
        # Dispose only fresh native work: closing suspended work can execute
        # caller-owned finalizers. Never drive deferred cleanup to completion.
        if ((inspect.iscoroutine(result)
             and inspect.getcoroutinestate(result) == inspect.CORO_CREATED)
                or (inspect.isgenerator(result)
                    and inspect.getgeneratorstate(result) == inspect.GEN_CREATED)):
            result.close()
        raise TypeError("context cache input cleanup must be synchronous") from None


class ContextCache:
    """In-memory LRU cache; callers own currentness, synchronization and lifetime.

    Only explicit put/get/invalidate/clear operations change this instance. There
    is no global cache, I/O, expiration, source resolution or assembly callback.
    """

    def __init__(self, *, max_entries: int, max_bytes: int) -> None:
        _bound("max_entries", max_entries)
        _bound("max_bytes", max_bytes)
        self._max_entries = max_entries
        self._max_bytes = max_bytes
        self._entries: OrderedDict[
            ContextKey, tuple[tuple[ContextItem, ...], int]
        ] = OrderedDict()
        self._size_bytes = 0

    @property
    def max_entries(self) -> int:
        return self._max_entries

    @property
    def max_bytes(self) -> int:
        return self._max_bytes

    @property
    def size_bytes(self) -> int:
        """Accounted UTF-8 payload bytes, excluding Python object overhead."""
        return self._size_bytes

    def __len__(self) -> int:
        return len(self._entries)

    def get(self, key: ContextKey) -> tuple[ContextItem, ...] | None:
        """Return an exact match and mark it recently used; None means a miss."""
        _key(key)
        entry = self._entries.get(key)
        if entry is None:
            return None
        self._entries.move_to_end(key)
        return entry[0]

    def put(self, key: ContextKey, context: Iterable[ContextItem]) -> bool:
        """Validate and retain assembled context, evicting least recently used.

        Return False if disabled or this entry alone exceeds max_bytes; existing
        entries then remain unchanged. Invalid input raises before any mutation.
        Release the acquired iterator with its optional synchronous close before
        returning or mutating. Cleanup failure propagates, or becomes the cause
        of an existing validation/iteration failure.
        """
        _key(key)
        expected = [
            (kind, ref)
            for kind, refs in (("instruction", key.instructions),
                               ("evidence", key.selected), ("message", key.messages))
            for ref in refs
        ]
        iterator = iter(context)
        try:
            items = []
            while True:
                try:
                    item = next(iterator)
                except StopIteration:
                    break
                if len(items) >= len(expected):
                    raise ValueError("context does not match key: too many items")
                if not isinstance(item, ContextItem):
                    raise TypeError("context must contain ContextItem values")
                actual = (item.kind, PassageRevision.from_passage(item.passage))
                if actual != expected[len(items)]:
                    raise ValueError("context does not match key: kind, source or range")
                _scalar_text("context body", item.passage.text)
                items.append(item)
            if len(items) != len(expected):
                raise ValueError("context does not match key: missing items")
            snapshot = tuple(items)
            size = _entry_size(key, snapshot)
        except BaseException as primary:
            try:
                _close_input(iterator)
            except BaseException as cleanup:
                raise primary from cleanup
            raise
        else:
            _close_input(iterator)
        if self._max_entries == 0 or size > self._max_bytes:
            return False

        self.invalidate(key)
        while self._entries and (
            len(self._entries) >= self._max_entries
            or self._size_bytes + size > self._max_bytes
        ):
            _, (_, removed_size) = self._entries.popitem(last=False)
            self._size_bytes -= removed_size
        self._entries[key] = (snapshot, size)
        self._size_bytes += size
        return True

    def invalidate(self, key: ContextKey) -> bool:
        """Remove one exact key; return whether it was present."""
        _key(key)
        entry = self._entries.pop(key, None)
        if entry is None:
            return False
        self._size_bytes -= entry[1]
        return True

    def clear(self) -> None:
        """Drop all derived entries without touching caller-owned originals."""
        self._entries.clear()
        self._size_bytes = 0
