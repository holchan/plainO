"""Pure projections of registered tools; authorization and dispatch stay external."""

from collections.abc import Iterable
from copy import deepcopy
from dataclasses import dataclass, field
import inspect
import json
from typing import Literal

from plaino.tools import ToolRegistry


Presentation = Literal["responses", "chat_completions"]


def _text(value: object, *, nonempty: bool = True) -> bool:
    return (type(value) is str and (not nonempty or bool(value.strip()))
            and not any(0xD800 <= ord(char) <= 0xDFFF for char in value))


def _fields(value: object, required: set[str], optional: set[str] | frozenset[str] = frozenset()) -> bool:
    return type(value) is dict and required <= value.keys() <= required | optional


def _call_bytes(envelope: dict, allowance: int) -> None:
    """Count compact ensure_ascii JSON for a validated native envelope.

    Its only containers are the envelope and optional function object; every
    leaf and key is a string. Count without encoding, slicing or parsing leaves.
    """
    used = 0

    def consume(count: int) -> None:
        nonlocal used
        used += count
        if used > allowance:
            raise ValueError("native call exceeds byte allowance")

    def visit(value: dict | str) -> None:
        if type(value) is dict:
            # Braces, one colon per member and commas between members.
            consume(2 + len(value) + max(0, len(value) - 1))
            for key, child in value.items():
                visit(key)
                visit(child)
            return
        consume(2)  # String quotes.
        if len(value) > allowance - used:
            raise ValueError("native call exceeds byte allowance")
        for char in value:
            scalar = ord(char)
            if char in '\"\\\b\f\n\r\t':
                consume(2)
            elif scalar < 0x20 or 0x7F <= scalar <= 0xFFFF:
                consume(6)
            elif scalar > 0xFFFF:
                consume(12)  # Two escaped UTF-16 surrogate code units.
            else:
                consume(1)

    visit(envelope)


@dataclass(frozen=True, slots=True)
class NormalizedToolCall:
    """A proposal, never authority. Original provider fields remain inspectable.

    Arguments retain their original JSON text. The registry owns JSON/schema and
    handler validation. Returned dictionaries are detached from this snapshot.
    """

    presentation: Presentation
    call_id: str
    name: str
    arguments: str
    _source_json: str = field(repr=False)

    @property
    def call(self) -> dict:
        """The public ToolRegistry.dispatch input, for host authorization first."""
        return {"call_id": self.call_id, "name": self.name, "arguments": self.arguments}

    @property
    def source(self) -> dict:
        """The original model-facing call envelope, without promoting its text."""
        return json.loads(self._source_json)


class ToolView:
    """Snapshot an explicit active selection using only registry specifications.

    No handler, grant, root, effect ledger or consumed-call state is owned here.
    Construct another view over the same registry to change presentation.
    """

    def __init__(self, registry: ToolRegistry, names: Iterable[str], *, presentation: Presentation,
                 max_call_bytes: int | None = None):
        if presentation not in ("responses", "chat_completions"):
            raise ValueError("unsupported tool presentation")
        if max_call_bytes is not None and (type(max_call_bytes) is not int or max_call_bytes < 0):
            raise ValueError("max_call_bytes must be a nonnegative integer or None")
        if isinstance(names, (str, bytes)):
            raise ValueError("active names must be an explicit iterable of distinct tool names")
        available = {spec["name"]: spec for spec in registry.specifications()}
        selected = {}
        iterator = iter(names)
        selection_error: BaseException | None = None
        try:
            while True:
                try:
                    name = next(iterator)
                except StopIteration:
                    break
                if type(name) is not str or name in selected:
                    raise ValueError("active names must be distinct tool names")
                if name not in available:
                    raise ValueError("active tool is not registered")
                selected[name] = available[name]
        except BaseException as error:
            selection_error = error
            raise
        finally:
            try:
                close = getattr(iterator, "close", None)
                if close is not None:
                    returned = close()
                    if (inspect.isawaitable(returned) or inspect.isgenerator(returned)
                            or inspect.isasyncgen(returned)):
                        # Dispose only fresh native coroutines without running
                        # producer-owned deferred work or its finalizers.
                        if (inspect.iscoroutine(returned)
                                and inspect.getcoroutinestate(returned) == inspect.CORO_CREATED):
                            returned.close()
                        raise TypeError("active-name iterator cleanup must be synchronous") from None
            except BaseException as cleanup_error:
                if selection_error is not None:
                    raise selection_error from cleanup_error
                raise
        self._presentation = presentation
        self._specifications = selected
        self._max_call_bytes = max_call_bytes

    @property
    def presentation(self) -> Presentation:
        return self._presentation

    def specifications(self) -> list[dict]:
        """Return model-facing definitions in caller selection order, without I/O."""
        definitions = deepcopy(list(self._specifications.values()))
        if self.presentation == "responses":
            return definitions
        return [{"type": "function", "function": {
            key: value for key, value in spec.items() if key != "type"
        }} for spec in definitions]

    def normalize(self, envelope: dict) -> NormalizedToolCall:
        """Admit one complete native function call before any authorization.

        Reject hybrid, partial, textual and unsupported envelopes without dispatch
        or consuming a call ID. Stream assembly belongs to the provider/caller.
        """
        if self.presentation == "responses":
            if not _fields(envelope, {"type", "call_id", "name", "arguments"}, {"id", "status"}):
                raise ValueError("unsupported Responses function call envelope")
            if (envelope["type"] != "function_call"
                    or ("id" in envelope and not _text(envelope["id"]))
                    or ("status" in envelope and envelope["status"] != "completed")):
                raise ValueError("a complete Responses function call is required")
            call_id, function = envelope["call_id"], envelope
        else:
            if (not _fields(envelope, {"id", "type", "function"})
                    or envelope["type"] != "function"
                    or not _fields(envelope["function"], {"name", "arguments"})):
                raise ValueError("unsupported Chat Completions function call envelope")
            call_id, function = envelope["id"], envelope["function"]
        name, arguments = function["name"], function["arguments"]
        if not _text(call_id) or not _text(name) or not _text(arguments, nonempty=False):
            raise ValueError("call identity, name and argument text must be scalar strings")
        if name not in self._specifications:
            raise ValueError("proposed tool is outside the active selection")
        if self._max_call_bytes is not None:
            _call_bytes(envelope, self._max_call_bytes)
        return NormalizedToolCall(
            self.presentation, call_id, name, arguments,
            json.dumps(envelope, ensure_ascii=True, separators=(",", ":")),
        )

    def format_result(self, result: dict) -> dict:
        """Project an unchanged registry outcome, including ambiguous failures.

        The caller owns correlation with its authorized proposal and publication.
        This method neither executes nor infers success from output text.
        """
        if (not _fields(result, {"type", "call_id", "output"})
                or result["type"] != "function_call_output"
                or not _text(result["call_id"]) or not _text(result["output"], nonempty=False)):
            raise ValueError("a registry function call output is required")
        if self.presentation == "responses":
            return dict(result)
        return {"role": "tool", "tool_call_id": result["call_id"], "content": result["output"]}
