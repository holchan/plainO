"""Assemble conversation runners from caller-owned capabilities."""

from __future__ import annotations

from dataclasses import dataclass

from .evidence_store import EvidenceStore
from .governing_state import GoverningStore
from .memory_context import MemoryContext
from .providers import ProviderCapabilities
from .session import ResponsesClient, ToolObservations, ToolRegistry, TurnRunner
from .streaming_store import DurableStreamingTurnRunner
from .streaming_turn import StreamingTurnLimits
from .store import TurnStore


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
                 limits: StreamingTurnLimits | None = None) -> ConversationHost:
    """Wire selected components without submitting work or opening stores.

    TurnRunner keeps history in memory unless given a journal. Streaming
    requires that same journal, both create and stream, and streaming support
    when the client declares ProviderCapabilities.
    """
    if type(streaming) is not bool:
        raise TypeError("streaming must be a bool")
    if governing is not None and not isinstance(governing, GoverningStore):
        raise TypeError("governing must be a GoverningStore or None")
    if evidence is not None and not isinstance(evidence, EvidenceStore):
        raise TypeError("evidence must be an EvidenceStore or None")
    if streaming:
        if store is None:
            raise ValueError("durable streaming requires a caller-owned TurnStore")
        capabilities = getattr(client, "capabilities", None)
        if isinstance(capabilities, ProviderCapabilities):
            capabilities.require(ProviderCapabilities(streaming=True))
    memory = (MemoryContext(governing, evidence)
              if governing is not None and evidence is not None else None)
    turns = TurnRunner(client, tools, store, tool_observations=tool_observations)
    streams = (DurableStreamingTurnRunner(client, store, tools=tools,
                                          tool_observations=tool_observations,
                                          limits=limits)
               if streaming else None)
    return ConversationHost(turns, streams, memory, governing, evidence,
                            tools, store, tool_observations)
