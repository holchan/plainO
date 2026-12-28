"""One approved batch through real HTTP and SQLite, with scripted replies."""

from copy import deepcopy
from contextlib import closing
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import subprocess
import sys
from threading import Thread
from types import SimpleNamespace

import pytest

from plaino.answer_continuation import AnswerContinuation
from plaino.composition import compose_host
from plaino.grant_store import GrantStore
from plaino.providers import ProviderCapabilities, ResponsesProvider, UnsupportedCapability
from plaino.responses import ResponsesClient, ResponsesHTTPError, ResponsesProtocolError
from plaino.session import ToolObservations, TurnError
from plaino.store import TurnStore
from plaino.streaming_store import DurableStreamingTurnError
from plaino.tool_permissions import grant_permission
from plaino.world_tools import GrantSelection, WorldTool, WorldTools


CAPABILITIES = ProviderCapabilities(message_roles={"user", "assistant"}, instructions=True,
                                    function_calls=True, streaming=True)
PROMPT = "Compare orders 42 and 43."
OPTIONS = dict(model="lookup-model", instructions="Report status only.", max_tool_rounds=1)
RESULTS = [
    {"type": "function_call_output", "call_id": "lookup-42", "output": '{"order":42,"status":"shipped"}'},
    {"type": "function_call_output", "call_id": "lookup-43", "output": '{"order":43,"status":"shipped"}'},
]


def lookup_call(number):
    return {"id": f"item-{number}", "type": "function_call", "status": "completed",
            "call_id": f"lookup-{number}", "name": "lookup", "arguments": json.dumps({"order": number})}


@pytest.fixture
def endpoint(tmp_path):
    state = SimpleNamespace(posts=[], reads=[], reply="answer", journal=tmp_path / "orders.sqlite",
                            grants=tmp_path / "grants.sqlite")

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            state.posts.append((self.path, body))
            if len(body) > 512:
                self.send_error(413)
                return
            if len(state.posts) == 1:
                output = [lookup_call(42), lookup_call(43)]
            elif state.reply == "drop":
                self.close_connection = True
                return
            elif state.reply == "another":
                output = [lookup_call(44)]
            else:
                output = [{"id": "answer", "type": "message", "role": "assistant", "status": "completed",
                           "content": [{"type": "output_text", "text": "Both shipped."}]}]
            identity = f"r{len(state.posts)}"
            response = {"id": identity, "status": "completed", "output": output}
            streaming = json.loads(body)["stream"]
            if streaming:
                events = [{"type": "response.created", "response": {"id": identity, "status": "in_progress"}},
                          {"type": "response.completed", "response": response}]
                data = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
            else:
                data = json.dumps(response)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream" if streaming else "application/json")
            self.end_headers()
            self.wfile.write(data.encode())

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        state.base = f"http://127.0.0.1:{server.server_port}/v1"
        thread = Thread(target=server.serve_forever, args=(0.05,))
        thread.start()
        try:
            yield state
        finally:
            server.shutdown()
            thread.join()


def run_lookup(endpoint, mode, *, restart=False, presentation=AnswerContinuation):
    def lookup(order):
        endpoint.reads.append(order)
        return {"order": order, "status": {42: "shipped", 43: "shipped", 44: "pending"}[order]}

    definition = WorldTool("lookup", "Get order status", {
        "type": "object", "properties": {"order": {"type": "integer"}},
        "required": ["order"], "additionalProperties": False,
    }, "read", "orders:v1", lambda order: None, lookup)
    grants = GrantStore(endpoint.grants)
    provider = presentation(ResponsesClient(endpoint.base, timeout=5), capabilities=CAPABILITIES)
    with TurnStore(endpoint.journal) as store:
        observations = ToolObservations()
        tools = WorldTools(session_id="orders", store=store, grants=grants, tools=[definition],
                           observations=observations, clock=lambda: 110,
                           select_grant=lambda call: GrantSelection(call["call_id"], 1))
        if not restart:
            store.create_session("orders")
            for number in ((42, 43, 44) if endpoint.reply == "another" else (42, 43)):
                proposal = tools.proposal("lookup", {"order": number})
                grants.create(grant_permission(proposal, source="user", user_event_id=f"approve-{number}",
                                               grant_id=f"lookup-{number}", now=100, expires_at=200))
        host = compose_host(provider, store=store, tools=tools, tool_observations=observations,
                            streaming=mode == "stream")
        if mode == "stream":
            with tools.bind_stream(host.streams):
                result = host.streams.run("orders", PROMPT, **OPTIONS)
            messages = result.publication["messages"]
        else:
            messages = host.turns.run("orders", PROMPT, **OPTIONS).messages
        print(messages[-1]["content"])


def inspect_batch(endpoint, mode):
    assert [path for path, body in endpoint.posts] == ["/v1/responses"] * 2
    sizes = [len(body) for path, body in endpoint.posts]
    print(mode, "POST bytes:", sizes)
    assert max(sizes) <= 512
    initial, answer = [json.loads(body) for path, body in endpoint.posts]
    common = {"model": "lookup-model", "instructions": "Report status only.", "stream": mode == "stream"}
    definition, = initial["tools"]
    assert definition["name"] == "lookup" and definition["type"] == "function"
    assert initial == {**common, "input": [{"role": "user", "content": PROMPT}], "tools": [definition]}
    assert answer == {**common, "previous_response_id": "r1", "input": RESULTS}
    assert endpoint.reads == [42, 43]
    with TurnStore(endpoint.journal, read_only=True) as store:
        turn, = store.recover("orders")
        messages = store.messages("orders")
    effects = turn["effects"]
    first, final = [entry for entry in effects if entry["tool_call"]["type"] == "model_request"]
    assert first["status"] == "observed"
    canonical = final["tool_call"]["arguments"]
    assert {"stream": False, **canonical} == {**answer, "tools": [definition]}
    reads = [entry for entry in effects if entry["tool_call"]["type"] == "function_call"]
    assert [entry["call_id"] for entry in reads] == ["lookup-42", "lookup-43"]
    grants = GrantStore(endpoint.grants, read_only=True)
    receipts = grants.list_receipts("orders", max_receipts=3, max_bytes=16384)
    assert len(receipts) == 2
    for entry, expected in zip(reads, RESULTS, strict=True):
        assert entry["status"] == "observed"
        result = entry["result"]
        assert (result["result"] if mode == "stream" else result) == expected
        stored = grants.get(entry["call_id"])
        receipt = grants.get_receipt(entry["effect_id"], entry["call_id"])
        assert receipt in receipts and receipt.grant == stored.grant
        assert receipt.revision == stored.revision == 2
        assert stored.grant.one_use and stored.grant.consumed_at == 110
    return turn, messages, receipts


@pytest.mark.parametrize("mode", ["direct", "stream"])
def test_answer_continuation_fits(endpoint, mode, capsys):
    run_lookup(endpoint, mode)
    output = capsys.readouterr().out
    assert output == "Both shipped.\n"
    print(output, end="")
    turn, messages, _ = inspect_batch(endpoint, mode)
    assert turn["status"] == "published"
    publication, = messages
    assert publication["role"] == "assistant"
    assert json.loads(publication["content"]) == turn["response"]
    assert turn["response"]["messages"] == [{"role": "user", "content": PROMPT},
                                            {"role": "assistant", "content": "Both shipped."}]


def test_dropped_answer_does_not_repeat_reads(endpoint):
    endpoint.reply = "drop"
    with pytest.raises(DurableStreamingTurnError) as lost:
        run_lookup(endpoint, "stream")
    assert lost.value.code == "stream_unknown"
    before = inspect_batch(endpoint, "stream")
    turn, messages, _ = before
    assert messages == [] and turn["response"] is None
    assert turn["turn_id"] == lost.value.turn_id
    unknown = [entry for entry in turn["effects"] if entry["status"] == "unknown"]
    assert len(unknown) == 2
    publication, model = unknown
    assert publication["tool_call"]["type"] == "stream_publication"
    assert model["tool_call"]["type"] == "model_request"
    assert model["effect_id"] == lost.value.effect_id
    assert model["tool_call"]["arguments"]["previous_response_id"] == "r1"
    status = subprocess.run([sys.executable, "-B", "-W", "error", "-m", "plaino.cli", "--state",
                             endpoint.journal, "--session-id", "orders", "--state-status", "--durable-stream"],
                            capture_output=True, text=True, check=True, timeout=15)
    report, = json.loads(status.stdout)["turns"]
    assert report["turn_id"] == turn["turn_id"]
    assert report["status"] == turn["status"] == "needs_reconciliation"
    assert {item["effect_id"] for item in report["effects"] if item["status"] == "unknown"} == {
        publication["effect_id"], model["effect_id"]}
    print(report["status"], model["effect_id"], publication["effect_id"])
    for mode, error in (("direct", TurnError), ("stream", DurableStreamingTurnError)):
        with pytest.raises(error) as blocked:
            run_lookup(endpoint, mode, restart=True)
        assert blocked.value.code == "needs_reconciliation"
    assert inspect_batch(endpoint, "stream") == before


@pytest.mark.parametrize("mode,error", [("direct", TurnError), ("stream", DurableStreamingTurnError)])
def test_new_proposal_cannot_spend_another_grant(endpoint, mode, error):
    endpoint.reply = "another"
    with pytest.raises(error) as stopped:
        run_lookup(endpoint, mode)
    assert stopped.value.code == "tool_limit"
    turn, messages, _ = inspect_batch(endpoint, mode)
    assert turn["response"] is None and not messages
    unused = GrantStore(endpoint.grants, read_only=True).get("lookup-44")
    assert unused.revision == 1 and unused.grant.consumed_at is None


def test_ordinary_provider_still_advertises_tools(endpoint):
    with pytest.raises(TurnError) as rejected:
        run_lookup(endpoint, "direct", presentation=ResponsesProvider)
    assert isinstance(rejected.value.__cause__, ResponsesHTTPError)
    assert rejected.value.__cause__.status_code == 413
    initial, answer = [body for path, body in endpoint.posts]
    assert len(initial) <= 512 < len(answer)
    assert json.loads(initial)["tools"] == json.loads(answer)["tools"]
    print("ordinary POST bytes:", len(initial), len(answer))


def test_preview_and_rejections_never_send(endpoint):
    client = ResponsesClient(endpoint.base, timeout=5)
    provider = AnswerContinuation(client, capabilities=CAPABILITIES)
    tools = [{"type": "function", "name": "lookup"}]
    initial = {"model": "sample", "input": "hello", "tools": tools}
    preview = provider.validate_request(initial)
    assert preview == initial
    preview["tools"][0]["name"] = "changed"
    assert tools[0]["name"] == "lookup"
    batch = [{**RESULTS[1], "output": "  café\n{}\t"}, {**RESULTS[0], "output": ""}]
    request = {**initial, "input": batch, "previous_response_id": " r1 ", "stream": True}
    original = deepcopy(request)
    preview = provider.validate_request(request, streaming=True)
    assert preview == {"model": "sample", "input": batch, "previous_response_id": " r1 ", "stream": True}
    preview["input"].clear()
    assert request == original
    with pytest.raises(ResponsesProtocolError):
        provider.stream({**request, "previous_response_id": " "})
    with pytest.raises(ValueError):
        provider.create({**initial, "input": batch})
    for inputs in ([], "text", [batch[0], {"role": "user", "content": "mixed"}],
                   [batch[0], batch[0]], [{**batch[0], "call_id": " "}],
                   [{**batch[0], "output": None}], [lookup_call(42)]):
        with pytest.raises(ValueError):
            provider.stream({**request, "input": inputs})
    with pytest.raises(UnsupportedCapability):
        provider.stream({**request, "tools": [{"type": "unsupported"}]})
    assert not endpoint.posts and not endpoint.grants.exists()


@pytest.mark.parametrize("operation", ["preview", "create", "stream"])
@pytest.mark.parametrize("extra", [
    pytest.param({"role": "tool", "tool_call_id": "lookup-44", "content": "delayed"}, id="hybrid"),
    pytest.param({"status": {"state": "pending"}}, id="invalid-status"),
])
def test_malformed_result_rejected_before_transport(endpoint, operation, extra):
    provider = AnswerContinuation(ResponsesClient(endpoint.base, timeout=5), capabilities=CAPABILITIES)
    request = {"model": "lookup-model", "instructions": "Report status only.",
               "previous_response_id": "r1", "tools": [{"type": "function", "name": "lookup"}],
               "input": [RESULTS[0], {**RESULTS[1], **extra}]}
    original = deepcopy(request)
    with pytest.raises(ValueError):
        if operation == "preview":
            provider.validate_request(request)
        elif operation == "create":
            provider.create(request)
        else:
            with closing(provider.stream(request)) as events:
                list(events)
    assert request == original
    assert endpoint.posts == [] and endpoint.reads == []
    assert not endpoint.grants.exists() and not endpoint.journal.exists()
