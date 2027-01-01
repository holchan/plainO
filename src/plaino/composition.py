"""Assemble conversation runners from caller-owned capabilities."""

from __future__ import annotations

import inspect
import math
import re
from collections.abc import Iterator
from copy import deepcopy
from dataclasses import dataclass
from typing import Literal, Protocol

from .evidence_store import EvidenceStore
from .governing_state import GoverningStore
from .memory_context import MemoryContext
from .providers import ProviderCapabilities
from .session import ResponsesClient, ToolObservations, ToolRegistry, TurnRunner, prepare_conversation_history
from .streaming_store import DurableStreamingTurnRunner
from .streaming_turn import StreamingTurnLimits
from .store import TurnStore


def _check_text(text):
    if re.search(r"[\ud800-\udfff]", text):
        raise ValueError("strings must contain only Unicode scalar values")


def _check_graph(value, heights, depth=0):
    """Scan strings once per graph and count shared container heights on every path."""
    if depth > 128:
        raise ValueError("request exceeds preview depth limit")
    kind = type(value)
    identity = id(value)
    if identity in heights:
        height = heights[identity]
        if height is None:
            raise ValueError("cycle in direct request")
        if depth + height > 128:
            raise ValueError("request exceeds preview depth limit")
        return height
    if kind in (dict, list):
        heights[identity] = None
        if kind is dict:
            for key in value:
                if type(key) is not str:
                    raise ValueError("request keys must be strings")
                _check_graph(key, heights)
        children = value.values() if kind is dict else value
        heights[identity] = max((_check_graph(child, heights, depth + 1) + 1
                                 for child in children), default=0)
        return heights[identity]
    if kind is str:
        _check_text(value)
        heights[identity] = 0
    elif kind is float and not math.isfinite(value):
        raise ValueError("request numbers must be finite")
    elif kind not in (int, float, bool, type(None)):
        raise ValueError("unsupported request value")
    return 0


def _same_request(left, right, seen):
    if type(left) is not type(right):
        return False
    if type(left) not in (dict, list):
        return left.hex() == right.hex() if type(left) is float else left == right
    pair = id(left), id(right)
    if pair in seen:
        return True
    seen.add(pair)
    if type(left) is dict:
        return left.keys() == right.keys() and all(
            _same_request(left[key], right[key], seen) for key in left)
    return len(left) == len(right) and all(
        _same_request(first, second, seen) for first, second in zip(left, right))


def preview_direct_request(runner: TurnRunner, session_id: str, user_input: str, *,
                           model: str, instructions: str | None = None) -> dict:
    """Validate an ordinary text request against this runner's selected client."""
    if not isinstance(runner, TurnRunner):
        raise TypeError("runner must be a TurnRunner")
    for name, value in (("session_id", session_id), ("model", model)):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a nonempty string")
    if not isinstance(user_input, str):
        raise TypeError("user_input must be a string")
    if instructions is not None:
        if not isinstance(instructions, str):
            raise TypeError("instructions must be a string or None")
        instructions = str.__str__(instructions)
        _check_text(instructions)
    for text in (session_id, model, user_input):
        _check_text(text)
    validate = getattr(runner.client, "validate_request", None)
    if not callable(validate):
        raise TypeError("client must provide synchronous validate_request(payload, streaming=False)")

    definitions = runner.tools.specifications() if runner.tools is not None else []
    if type(definitions) is not list or any(type(item) is not dict for item in definitions):
        raise ValueError("specifications must return an array of definitions")
    history = prepare_conversation_history(runner.store.messages(session_id))
    request = {"model": model, "input": [*history, {"role": "user", "content": user_input}]}
    if instructions is not None:
        request["instructions"] = instructions
    if definitions:
        request["tools"] = definitions

    _check_graph(request, {})
    expected = deepcopy(request)
    result = validate(deepcopy(expected), streaming=False)
    if type(result) is not dict:
        if ((inspect.iscoroutine(result) and inspect.getcoroutinestate(result) == inspect.CORO_CREATED)
                or (inspect.isgenerator(result) and inspect.getgeneratorstate(result) == inspect.GEN_CREATED)):
            result.close()
        raise TypeError("validate_request must return a synchronous request dict")
    _check_graph(result, {})
    if not _same_request(expected, result, set()):
        raise ValueError("validate_request changed the direct request")
    return deepcopy(result)


class StreamClient(Protocol):
    def stream(self, payload: dict) -> Iterator[dict]: ...


@dataclass(frozen=True, slots=True)
class ConversationHost:
    """Selected runners and dependencies; ``store`` names only a supplied journal."""

    turns: TurnRunner
    streams: DurableStreamingTurnRunner | None
    memory: MemoryContext | None
    governing: GoverningStore | None
    evidence: EvidenceStore | None
    tools: ToolRegistry | None
    store: TurnStore | None
    tool_observations: ToolObservations | None


def compose_host(client: ResponsesClient, *, tools: ToolRegistry | None = None,
                 store: TurnStore | None = None,
                 governing: GoverningStore | None = None,
                 evidence: EvidenceStore | None = None,
                 tool_observations: ToolObservations | None = None,
                 streaming: bool = False,
                 limits: StreamingTurnLimits | None = None,
                 stream_client: StreamClient | None = None,
                 tools_for: Literal["both", "direct", "stream"] = "both") -> ConversationHost:
    """Wire selected components without submitting work or opening stores.

    TurnRunner keeps history in memory unless given a journal. Streaming
    requires that same journal and uses client.stream unless a separate
    client is supplied. Route the registry and its observer together.
    """
    if type(streaming) is not bool:
        raise TypeError("streaming must be a bool")
    if not isinstance(tools_for, str):
        raise ValueError("tools_for must be 'both', 'direct' or 'stream'")
    tools_for = str.__str__(tools_for)
    if tools_for not in ("both", "direct", "stream"):
        raise ValueError("tools_for must be 'both', 'direct' or 'stream'")
    if not streaming and (stream_client is not None or tools_for == "stream"):
        raise ValueError("stream_client and tools_for='stream' require streaming=True")
    if streaming and tool_observations is not None:
        if not isinstance(tool_observations, ToolObservations):
            raise TypeError("tool_observations must be ToolObservations or None")
        if not callable(getattr(tool_observations, "events", None)):
            raise TypeError("tool_observations must provide events()")
    if governing is not None and not isinstance(governing, GoverningStore):
        raise TypeError("governing must be a GoverningStore or None")
    if evidence is not None and not isinstance(evidence, EvidenceStore):
        raise TypeError("evidence must be an EvidenceStore or None")
    if streaming:
        if store is None:
            raise ValueError("durable streaming requires a caller-owned TurnStore")
        capabilities = getattr(client if stream_client is None else stream_client, "capabilities", None)
        if isinstance(capabilities, ProviderCapabilities):
            capabilities.require(ProviderCapabilities(streaming=True))
    memory = (MemoryContext(governing, evidence)
              if governing is not None and evidence is not None else None)
    turns = TurnRunner(client, tools if tools_for != "stream" else None, store,
                       tool_observations=tool_observations if tools_for != "stream" else None)
    streams = None
    if streaming:
        streams = DurableStreamingTurnRunner(
            client if stream_client is None else stream_client, store,
            tools=tools if tools_for != "direct" else None,
            tool_observations=tool_observations if tools_for != "direct" else None,
            limits=limits,
        )
    return ConversationHost(turns, streams, memory, governing, evidence,
                            tools, store, tool_observations)
