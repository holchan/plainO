"""Run with plainO installed: python -B examples/cross_session_memory.py."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from plaino.authority import propose
from plaino.context import Record, Source, select
from plaino.conversation_context import ConversationBinding
from plaino.evidence_store import EvidenceStore
from plaino.governing_state import GoverningStore
from plaino.memory_context import MemoryContext
from plaino.retrieval import LexicalIndex, RetrievalLimits, RetrievalQuery
from plaino.streaming_turn import compose_streamed_turn


def whole(record):
    return select(record, start=0, end=len(record.text))


class ExampleProvider:
    """Deterministic protocol fixture; no real model or remote service."""

    def __init__(self):
        self.requests = []

    def stream(self, payload):
        self.requests.append(payload)
        yield {"type": "response.completed", "response": {
            "id": "example-response", "status": "completed", "output": [],
        }}


def main():
    with TemporaryDirectory() as directory:
        path = Path(directory) / "memory.sqlite"
        governing = GoverningStore(path)
        archive = EvidenceStore(path, allowed_scopes=("project", "chat-1"))
        for revision, version in enumerate(("3.13", "3.14")):
            rule = Record(Source("project", "python", str(revision), "user"),
                          f"Use Python {version}")
            decision = Record(Source("project", "accept", str(revision), "user"),
                              "Accept this project rule.")
            discussion = Record(Source("chat-1", "discussion", str(revision), "user"),
                                f"We discussed Python {version} for the project.")
            archive.archive((rule, decision, discussion))
            proposal = propose(governing.load("project"), "python", whole(rule))
            governing.record_proposal(str(revision), proposal, original_record=rule)
            governing.adopt("project", str(revision), expected_revision=revision,
                            decision=whole(decision), current_record=rule)

        # Fresh instances represent another conversation after reopening storage.
        memory = MemoryContext(GoverningStore(path), EvidenceStore(
            path, allowed_scopes=("chat-1",),
        ))
        binding = ConversationBinding("project", "chat-2", 2)
        question = whole(Record(Source("chat-2", "question", "1", "user"),
                                "Which Python version applies, and what changed?"))
        options = dict(current_input=question, model="example-model", max_items=10,
                       max_bytes=2000, max_request_bytes=8000, max_candidates=10)
        initial = memory.prepare(binding, **options)
        limits = RetrievalLimits(10, 4000, 10, 2, 1000)
        historical = Source("chat-1", "discussion", "0", "user")
        query = RetrievalQuery("3.13", ("chat-1",), "pinned", limits, (historical,))
        index = LexicalIndex()
        index.rebuild(memory.records(query), limits=limits)
        acquired = memory.acquire(query, index)
        prepared = memory.prepare(binding, acquisitions=(acquired,), **options)
        assert initial.context.request.payload["instructions"] == "Use Python 3.14"
        assert prepared.context.request.payload["instructions"] == "Use Python 3.14"
        assert acquired.result.passages[0].source == historical
        provider = ExampleProvider()
        result = compose_streamed_turn(provider, prepared.context.request.payload)
        assert result.status == "completed"
        print(json.dumps({
            "request": provider.requests[0],
            "authority_revision": prepared.context.binding.authority_revision,
            "historical_source": {
                "scope": historical.scope, "key": historical.key,
                "revision": historical.revision, "role": historical.role,
            },
            "status": result.status,
        }))


if __name__ == "__main__":
    main()
