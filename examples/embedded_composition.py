"""Small embedded host selecting public plainO capabilities explicitly."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from plaino.composition import compose_host
from plaino.evidence_store import EvidenceStore
from plaino.governing_state import GoverningStore
from plaino.patch_tools import register_patch_tools
from plaino.process_tools import register_process_tools
from plaino.search_tools import register_search_tools
from plaino.session import MemoryTurnStore, ToolObservations, TurnError, TurnRunner
from plaino.store import TurnStore
from plaino.tool_views import ToolView
from plaino.tools import ToolRegistry


class ProjectSearch:
    """Expose one scoped read through the host's Chat Completions view."""

    def __init__(self, root, observations):
        self._registry = ToolRegistry(observe=observations)
        register_search_tools(self._registry, allowed_root=root, max_files=10, max_bytes=4096, max_results=5)
        selection = ("search_text",)
        self._responses = ToolView(self._registry, selection, presentation="responses")
        self.view = ToolView(self._registry, selection, presentation="chat_completions")

    def specifications(self):
        return self._responses.specifications()

    def dispatch(self, call):
        envelope = {"type": "function", "id": call["call_id"], "function": {
            "name": call["name"], "arguments": call["arguments"],
        }}
        try:
            proposal = self.view.normalize(envelope)
        except ValueError as error:
            raise TurnError("Only scoped text search is approved", code="unapproved_tool") from error
        return self._registry.dispatch(proposal.call)


def project_search_host(client, root, store, governing, evidence):
    """Compose discovery without constructing a writer, process owner or grants."""
    observations = ToolObservations()
    return compose_host(client, tools=ProjectSearch(root, observations), store=store,
                        tool_observations=observations, governing=governing, evidence=evidence)


class ApprovedPatch:
    """Delegate reads, but only write the host-approved search hit and edits."""

    def __init__(self, provider, approved, governing, authority):
        self.inspect_edit_file = provider.inspect_edit_file
        self.preview_edit = provider.preview_edit
        self.readback_edit = provider.readback_edit
        self._provider = provider
        self._approved = deepcopy(approved)
        self._governing = governing
        self._authority = authority

    def apply_edit(self, **request):
        if request != self._approved:
            reason = "unapproved_patch"
        elif self._governing.load("project") != self._authority:
            reason = "stale_authority"
        else:
            return self._provider.apply_edit(**request)
        return {"status": "rejected", "operation_id": request["operation_id"],
                "error": {"code": reason}, "applied_edits": [], "requires_readback": False}


def project_tools(observations, governing, authority, patches, approved_patch, processes, approved_check):
    """Bind this project's permissions and settlement rules, not generic runner policy."""
    def observe_dispatch(event):
        if event["phase"] == "completed" and event["handler_started"]:
            name = event["call"]["name"]
            result = json.loads(event["result"]["output"])
            if ((name == "apply_edit" and (result.get("status") == "unknown" or result.get("requires_readback")))
                    or (name == "run_process" and result.get("state") in {"unknown", "running"})):
                event = {**event, "phase": "failed", "registry_observation": event}
        observations(event)

    registry = ToolRegistry(observe=observe_dispatch)
    register_patch_tools(registry, ApprovedPatch(patches, approved_patch, governing, authority))
    world = register_process_tools(registry, provider=processes, authorize=lambda request: (
        request == approved_check and governing.load("project") == authority))
    return registry, world


class FixtureClient:
    """Protocol fixture only; this example makes no model competence claim."""

    def __init__(self, identity, answer="Hello."):
        self.identity = identity
        self.answer = answer
        self.requests = []

    def create(self, payload):
        self.requests.append(deepcopy(payload))
        return {"id": self.identity, "status": "completed", "output": [
            {"type": "message", "id": self.identity + "-text", "role": "assistant",
             "status": "completed", "content": [{"type": "output_text", "text": self.answer}]}]}

    def stream(self, payload):
        response = self.create(payload)
        yield {"type": "response.created", "response": {"id": self.identity, "status": "in_progress"}}
        yield {"type": "response.completed", "response": response}


def direct_chat():
    """Compare one runner per request with reusing an ephemeral conversation."""
    first = {"role": "user", "content": "Say hello."}
    second = {"role": "user", "content": "Greet me again."}
    reply = {"role": "assistant", "content": "Hello."}
    client = FixtureClient("one-shot")
    for message in (first, second):
        result = TurnRunner(client).run("ordinary", message["content"], model="fixture")
        assert result.messages[-1] == reply
    assert client.requests == [{"model": "fixture", "input": [message]} for message in (first, second)]

    client = FixtureClient("ephemeral")
    host = compose_host(client)
    assert host.tools is host.store is host.streams is host.tool_observations is None
    assert host.memory is host.governing is host.evidence is None
    assert isinstance(host.turns.store, MemoryTurnStore) and not client.requests
    for message in (first, second):
        host.turns.run("ordinary", message["content"], model="fixture")
    assert client.requests == [
        {"model": "fixture", "input": [first]},
        {"model": "fixture", "input": [first, reply, second]},
    ]


def run(directory):
    direct_chat()
    path = Path(directory) / "composition.sqlite"
    governing = GoverningStore(path)
    evidence = EvidenceStore(path, allowed_scopes=("archive",))
    tools = ToolRegistry()
    turns = (
        ("first", "Which file changed?", "staging.py"),
        ("switched", "What was the verification result?", "Verification passed."),
    )
    history, submissions, identities = [], [], []
    for client_id, prompt, answer in turns:
        with TurnStore(path) as store:
            if not history:
                store.create_session("chat")
            client = FixtureClient(client_id, answer)
            host = compose_host(
                client, store=store, governing=governing,
                evidence=evidence, tools=tools, streaming=True,
            )
            assert (host.governing is governing and host.evidence is evidence
                    and host.memory.governing is governing and host.memory.archive is evidence
                    and host.tools is tools and host.store is store and host.streams is not None)
            assert not client.requests
            question = {"role": "user", "content": prompt}
            result = host.streams.run("chat", prompt, model="fixture")
            expected = {"model": "fixture", "input": [*history, question], "stream": True, "tools": []}
            if client.requests != [expected]:
                raise ValueError(f"Unexpected submission history for {client_id}")
            assert result.stream_result.status == "completed"
            assert result.stream_result.response_id == client_id
            submissions.extend(client.requests)
            identities.append((result.turn_id, result.effect_id, client_id))
            history.extend([question, {"role": "assistant", "content": answer}])

    with TurnStore(path) as reopened:
        published = reopened.recover("chat")
        assert [turn["status"] for turn in published] == ["published", "published"]
        assert [turn["request"]["request"] for turn in published] == submissions
        assert [message for turn in published for message in turn["response"]["messages"]] == history
        assert [(turn["turn_id"], turn["response"]["effect_id"], turn["response"]["stream"]["response_id"])
                for turn in published] == identities
    prompts = [request["input"][-1]["content"] for request in submissions]
    replay = len(prompts) - len(set(prompts))
    print("Reused host: direct=ephemeral history=in-memory")
    print("Fresh runner per prompt: direct=stateless selected=governed,evidence,tools,durable_stream "
          f"replay={replay} provider=switched published={len(published)}")
    return submissions


def main():
    with TemporaryDirectory(prefix="plaino-embedded-", dir=".") as directory:
        run(directory)


if __name__ == "__main__":
    main()
