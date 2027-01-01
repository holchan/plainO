"""Measure host-scoped tool discovery with scripted, offline Responses replies.

Run with ``PYTHONPATH=src python -B examples/scoped_tool_discovery.py``.
Only an ephemeral loopback HTTP fixture is opened; no credentials are needed.
The host supplies candidates, availability and permission independently. Scripts
stand in for model choices, not for registry handlers. This is not a router or a
claim about real-model competence, latency, tokens, billing or optimal selection.
An ambiguous shortlist needs host clarification rather than an arbitrary choice.
The one-tool comparison deliberately shows discovery costing more in total.
"""

from contextlib import contextmanager
from functools import partial
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from threading import Thread

from plaino.responses import ResponsesClient
from plaino.tools import ToolRegistry
from plaino.tool_views import ToolView


EMPTY_PARAMETERS = {"type": "object", "properties": {}, "required": [],
                    "additionalProperties": False}


@contextmanager
def scripted_provider(replies):
    """Capture actual HTTP request bytes, including every continuation body."""
    bodies, errors = [], []
    remaining = iter(replies)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            try:
                if self.path != "/v1/responses":
                    raise ValueError("unexpected fixture endpoint")
                bodies.append(self.rfile.read(int(self.headers["Content-Length"])))
                body = json.dumps(next(remaining)).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except Exception as error:
                errors.append(error)
                self.close_connection = True
                raise

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
        thread.start()
        try:
            yield ResponsesClient(f"http://127.0.0.1:{server.server_port}/v1", timeout=5), bodies
        finally:
            server.shutdown()
            thread.join()
            if errors:
                raise RuntimeError("scripted provider failed") from errors[0]


def synthetic_catalogue(size):
    """Register bounded, read-only Python tools and retain actual handler entries."""
    if not 1 <= size <= 256:
        raise ValueError("synthetic catalogue size must be between 1 and 256")
    registry, entries = ToolRegistry(), []

    def measure_length(metres):
        entries.append({"name": "measure_length", "metres": metres})
        return {"millimetres": metres * 1000}

    def reference_value(name):
        entries.append({"name": name})
        return {"value": 1, "source": "synthetic offline reference"}

    registry.register("measure_length", "Convert a length in metres to millimetres.", {
        "type": "object", "properties": {"metres": {"type": "number"}},
        "required": ["metres"], "additionalProperties": False,
    }, measure_length)
    for index in range(1, size):
        name = f"reference_{index:03d}"
        registry.register(name, f"Read synthetic reference {index}; no project or external data.",
                          EMPTY_PARAMETERS, partial(reference_value, name))
    return registry, entries


def run_request(client, registry, question, *, candidates, available, permitted,
                discover=True, model="scripted-offline"):
    """Compose public APIs for at most four calls; callbacks read current host state.

    Candidates are host-selected names, never inferred from question keywords.
    Availability is not authorization. The trusted permission callback here is a
    read-only demonstration, not authentication, a sandbox or an effect protocol.
    A view limits model proposals; current host conditions are checked at use.
    ``discover=False`` is the explicit whole-catalogue comparison, not a fallback.
    """
    selection = ()

    def discover_tools():
        nonlocal selection
        names = tuple(candidates())
        if len(names) > 4 or len(set(names)) != len(names):
            raise ValueError("host shortlist must contain at most four distinct names")
        registered = {tool["name"] for tool in registry.specifications()}
        present = [name for name in names if name in registered and name in available()]
        allowed = [name for name in present if name in permitted()]
        selection = tuple(allowed) if len(allowed) == 1 else ()
        status = ("unavailable" if not present else "disallowed" if not allowed
                  else "ambiguous" if len(allowed) > 1 else "ready")
        return {"status": status, "names": allowed}

    discovery = ToolRegistry()
    discovery.register("discover_tools", "Inspect the host's bounded shortlist of permitted tools.",
                       EMPTY_PARAMETERS, discover_tools)
    active = discovery if discover else registry
    names = ("discover_tools",) if discover else tuple(candidates())
    view = ToolView(active, names, presentation="responses", max_call_bytes=4096)
    inputs = [{"role": "user", "content": question}]
    results = []
    for attempt in range(4):
        response = client.create({"model": model, "input": inputs,
                                  "tools": view.specifications()})
        output = response["output"]
        if response["status"] != "completed" or len(output) != 1:
            raise ValueError("expected one completed message or function call")
        item = output[0]
        if item["type"] == "message":
            answer = "".join(part["text"] for part in item["content"]
                             if part["type"] == "output_text")
            return {"answer": answer, "tool_results": results}
        proposal = view.normalize(item)
        if active is registry:
            if proposal.name not in candidates():
                raise ValueError("stale_selection")
            if proposal.name not in available():
                raise ValueError("unavailable")
            if proposal.name not in permitted():
                raise PermissionError("disallowed")
        result = view.format_result(active.dispatch(proposal.call))
        results.append(result)
        inputs.extend([item, result])
        if active is discovery and selection:
            active = registry
            view = ToolView(registry, selection, presentation="responses", max_call_bytes=4096)
    raise ValueError("script exceeded four provider calls")


def reply(text):
    return {"id": "answer", "status": "completed", "output": [
        {"type": "message", "role": "assistant", "content": [
            {"type": "output_text", "text": text}]}]}


def call(name, arguments=None):
    return {"id": name, "status": "completed", "output": [
        {"type": "function_call", "call_id": name + "-call", "name": name,
         "arguments": json.dumps(arguments or {})}]}


def compare(size, *, specialist):
    """Run both strategies, counting all serialized body bytes, not schema estimates."""
    question = "Convert 2.5 metres to millimetres." if specialist else "What is 2 + 2?"
    final = reply("2500 millimetres." if specialist else "4")
    report = {"catalogue_tools": size, "scenario": "specialist" if specialist else "simple"}
    for discover in (True, False):
        registry, entries = synthetic_catalogue(size)
        whole = tuple(tool["name"] for tool in registry.specifications())
        candidates = ("measure_length",) if discover else whole
        script = ([call("discover_tools")] if discover and specialist else [])
        if specialist:
            script.append(call("measure_length", {"metres": 2.5}))
        script.append(final)
        with scripted_provider(script) as (client, bodies):
            outcome = run_request(client, registry, question, candidates=lambda: candidates,
                                  available=lambda: whole, permitted=lambda: whole,
                                  discover=discover)
        report["scoped" if discover else "whole"] = {
            "call_bytes": [len(body) for body in bodies],
            "total_bytes": sum(len(body) for body in bodies),
            "handler_entries": entries, **outcome,
        }
    report["scoped_minus_whole_bytes"] = report["scoped"]["total_bytes"] - report["whole"]["total_bytes"]
    return report


def main():
    print(json.dumps({
        "boundary": "scripted loopback HTTP; actual registry handlers; no external effects",
        "comparisons": [compare(64, specialist=False), compare(64, specialist=True),
                        compare(1, specialist=True)],
        "limits": "Not real-model selection, token usage, billing, latency or production authorization.",
    }, indent=2))


if __name__ == "__main__":
    main()
