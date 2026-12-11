"""Pure projections of registered tools; authorization and dispatch stay external."""

from collections.abc import Iterable
from copy import deepcopy
from dataclasses import dataclass, field
import json
from typing import Literal

from plaino.tools import ToolRegistry


Presentation = Literal["responses", "chat_completions"]


def _text(value: object, *, nonempty: bool = True) -> bool:
    return (type(value) is str and (not nonempty or bool(value.strip()))
            and not any(0xD800 <= ord(char) <= 0xDFFF for char in value))


def _fields(value: object, required: set[str], optional: set[str] | frozenset[str] = frozenset()) -> bool:
    return type(value) is dict and required <= value.keys() <= required | optional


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

    def __init__(self, registry: ToolRegistry, names: Iterable[str], *, presentation: Presentation):
        if presentation not in ("responses", "chat_completions"):
            raise ValueError("unsupported tool presentation")
        if isinstance(names, (str, bytes)):
            raise ValueError("active names must be an explicit iterable of distinct tool names")
        selected = tuple(names)
        if any(type(name) is not str for name in selected) or len(set(selected)) != len(selected):
            raise ValueError("active names must be distinct tool names")
        available = {spec["name"]: spec for spec in registry.specifications()}
        if any(name not in available for name in selected):
            raise ValueError("active tool is not registered")
        self._presentation = presentation
        self._specifications = {name: available[name] for name in selected}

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
