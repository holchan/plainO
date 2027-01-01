"""Pure projections of registered tools; authorization and dispatch stay external."""

from collections.abc import Iterable, Mapping, Set
from copy import deepcopy
from dataclasses import dataclass, field
import inspect
import json
from typing import Literal

from plaino.tools import ToolRegistry


Presentation = Literal["responses", "chat_completions"]


def _text(value: object, *, nonempty: bool = True) -> bool:
    return (type(value) is str and (not nonempty or (bool(value) and not value.isspace()))
            and not any(0xD800 <= ord(char) <= 0xDFFF for char in value))


def _literal(value: object, expected: str) -> bool:
    return type(value) is str and value == expected


def _fields(value: object, required: set[str], optional: set[str] | frozenset[str] = frozenset()) -> bool:
    return (type(value) is dict and all(type(key) is str for key in value)
            and required <= value.keys() <= required | optional)


def _envelope_bytes(envelope: dict, allowance: int, label: str) -> int:
    """Count compact ensure_ascii JSON for a validated native envelope.

    Its only containers are the envelope and optional function object; every
    leaf and key is a string. Count without encoding, slicing or parsing leaves.
    """
    used = 0

    def consume(count: int) -> None:
        nonlocal used
        used += count
        if used > allowance:
            raise ValueError(f"{label} exceeds byte allowance")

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
            raise ValueError(f"{label} exceeds byte allowance")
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
    return used


def _close_reader(iterator: object, boundary: str) -> None:
    close = getattr(iterator, "close", None)
    if close is not None:
        returned = close()
        if (inspect.isawaitable(returned) or inspect.isgenerator(returned)
                or inspect.isasyncgen(returned)):
            # Only fresh native coroutines can be disposed without running
            # producer-owned deferred work or its finalizers.
            if (inspect.iscoroutine(returned)
                    and inspect.getcoroutinestate(returned) == inspect.CORO_CREATED):
                returned.close()
            raise TypeError(f"{boundary} iterator cleanup must be synchronous") from None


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
                _close_reader(iterator, "active-name")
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
        return self._normalize(envelope, self.presentation, self._max_call_bytes)

    def _normalize(self, envelope: dict, presentation: Presentation,
                   max_call_bytes: int | None, *, batch_allowance: int | None = None) -> NormalizedToolCall:
        if presentation == "responses":
            if not _fields(envelope, {"type", "call_id", "name", "arguments"}, {"id", "status"}):
                raise ValueError("unsupported Responses function call envelope")
            if (not _literal(envelope["type"], "function_call")
                    or ("id" in envelope and not _text(envelope["id"]))
                    or ("status" in envelope and not _literal(envelope["status"], "completed"))):
                raise ValueError("a complete Responses function call is required")
            call_id, function = envelope["call_id"], envelope
        elif presentation == "chat_completions":
            if (not _fields(envelope, {"id", "type", "function"})
                    or not _literal(envelope["type"], "function")
                    or not _fields(envelope["function"], {"name", "arguments"})):
                raise ValueError("unsupported Chat Completions function call envelope")
            call_id, function = envelope["id"], envelope["function"]
        else:
            raise ValueError("unsupported tool presentation")
        name, arguments = function["name"], function["arguments"]
        if not _text(call_id) or not _text(name) or not _text(arguments, nonempty=False):
            raise ValueError("call identity, name and argument text must be scalar strings")
        if name not in self._specifications:
            raise ValueError("proposed tool is outside the active selection")
        if max_call_bytes is not None:
            _envelope_bytes(envelope, max_call_bytes, "native call")
        if batch_allowance is not None:
            _envelope_bytes(envelope, batch_allowance, "native batch")
        return NormalizedToolCall(
            presentation, call_id, name, arguments,
            json.dumps(envelope, ensure_ascii=True, separators=(",", ":")),
        )

    def normalize_batch(self, envelopes: Iterable[dict], *, max_calls: int,
                        max_batch_bytes: int) -> tuple[NormalizedToolCall, ...]:
        """Admit and release a bounded, ordered batch before returning proposals.

        Limits are exact nonnegative integers. Bytes count the compact ASCII JSON
        array of original envelopes, including framing and each occurrence.
        Neither admission nor reader cleanup authorizes or dispatches any call.
        """
        for name, limit in (("max_calls", max_calls), ("max_batch_bytes", max_batch_bytes)):
            if type(limit) is not int or limit < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if isinstance(envelopes, (str, bytes, bytearray, Mapping, Set)):
            raise ValueError("native batch must be an ordered iterable of envelopes")
        iterator = iter(envelopes)
        admission_error: BaseException | None = None
        calls: list[NormalizedToolCall] = []
        call_ids: set[str] = set()
        item_ids: set[str] = set()
        used = 2  # Array brackets, even for an empty batch.
        try:
            if used > max_batch_bytes:
                raise ValueError("native batch exceeds byte allowance")
            while True:
                try:
                    envelope = next(iterator)
                except StopIteration:
                    break
                if len(calls) == max_calls:
                    raise ValueError("native batch exceeds call allowance")
                separator = 1 if calls else 0
                call = self._normalize(
                    envelope, self.presentation, self._max_call_bytes,
                    batch_allowance=max_batch_bytes - used - separator,
                )
                if call.call_id in call_ids:
                    raise ValueError("duplicate executable call ID in native batch")
                if self.presentation == "responses" and "id" in envelope:
                    if envelope["id"] in item_ids:
                        raise ValueError("duplicate Responses item ID in native batch")
                    item_ids.add(envelope["id"])
                call_ids.add(call.call_id)
                used += separator + len(call._source_json)
                calls.append(call)
        except BaseException as error:
            admission_error = error
            raise
        finally:
            try:
                _close_reader(iterator, "native-batch")
            except BaseException as cleanup_error:
                if admission_error is not None:
                    raise admission_error from cleanup_error
                raise
        return tuple(calls)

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

    def _validate_proposal(self, proposal: NormalizedToolCall) -> None:
        if (type(proposal) is not NormalizedToolCall or type(proposal._source_json) is not str
                or type(proposal.presentation) is not str
                or not all(type(value) is str for value in proposal.call.values())):
            raise ValueError("a normalized tool call is required")
        try:
            original = self._normalize(proposal.source, proposal.presentation, None)
        except (ValueError, RecursionError):
            raise ValueError("invalid or inactive native proposal") from None
        if proposal != original:
            raise ValueError("tool call does not match its native proposal")

    def format_observed_results(
        self, calls: tuple[NormalizedToolCall, ...], terminals: tuple[dict, ...], *,
        max_calls: int, max_bytes: int,
    ) -> tuple[dict, ...]:
        """Project a complete registry observation set in proposal order.

        The host owns authorization, operational settlement and submission. The
        byte limit covers the compact ASCII JSON array in this presentation.
        """
        if type(max_calls) is not int or max_calls < 0 or type(max_bytes) is not int or max_bytes < 0:
            raise ValueError("max_calls and max_bytes must be nonnegative integers")
        if type(calls) is not tuple or type(terminals) is not tuple:
            raise ValueError("calls and terminals must be tuples")
        if not calls or len(calls) > max_calls or len(terminals) != len(calls):
            raise ValueError("a bounded nonempty set of calls and matching terminals is required")

        proposals = {}
        for proposal in calls:
            self._validate_proposal(proposal)
            if proposal.call_id in proposals:
                raise ValueError("repeated tool call")
            proposals[proposal.call_id] = proposal

        remaining = max_bytes - 2 - (len(calls) - 1)
        results = {}
        for event in terminals:
            if (not _fields(event, {"phase", "call", "handler_started", "result"})
                    or type(event["phase"]) is not str or event["phase"] != "completed"
                    or event["handler_started"] is not True
                    or not _fields(event["call"], {"call_id", "name", "arguments"})
                    or not all(type(value) is str for value in event["call"].values())):
                raise ValueError("a completed registry terminal is required")
            call_id = event["call"]["call_id"]
            proposal = proposals.get(call_id)
            if proposal is None or call_id in results or event["call"] != proposal.call:
                raise ValueError("unmatched or repeated registry terminal")
            projected = self.format_result(event["result"])
            if type(event["result"]["type"]) is not str or event["result"]["call_id"] != call_id:
                raise ValueError("result does not match observed call")
            remaining -= _envelope_bytes(projected, remaining, "observed results")
            results[call_id] = projected
        return tuple(results[call_id] for call_id in proposals)
