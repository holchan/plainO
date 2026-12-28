# Finish a lookup without advertising more tools

Choose `AnswerContinuation` for a Responses endpoint that retains the parent
response and accepts results without tool definitions. It uses the same client
and capability declarations as `ResponsesProvider`. Keep `ResponsesProvider`
for multi-round use or endpoints requiring the catalogue each time.

Given a configured `ResponsesClient` named `client`, an open `TurnStore` with
session `orders`, and `WorldTools` named `tools` with its `observations` bridge
and approved grants, select the presentation when composing the host:

```python
from plaino.answer_continuation import AnswerContinuation
from plaino.composition import compose_host
from plaino.providers import ProviderCapabilities

provider = AnswerContinuation(client, capabilities=ProviderCapabilities(
    message_roles={"user", "assistant"}, instructions=True,
    function_calls=True, streaming=True,
))
host = compose_host(provider, tools=tools, tool_observations=observations,
                    store=store, streaming=True)
options = dict(model="lookup-model", instructions="Report status only.", max_tool_rounds=1)
prompt = "Compare orders 42 and 43."
with tools.bind_stream(host.streams):
    result = host.streams.run("orders", prompt, **options)
print(result.publication["messages"][-1]["content"])
```

For JSON, replace the `with` block and print with
`print(host.turns.run("orders", prompt, **options).messages[-1]["content"])`.
The runner enforces the round limit, checks dispatch correlation and records
canonical model attempts **with** definitions. The provider is stateless: it
does not count rounds, authorize calls, or verify a parent's remote contents.

`provider.validate_request(request, streaming=True)` previews a detached SSE
request without sending or claiming a grant (omit `streaming=True` for JSON).
Initial requests keep their definitions. Results require a nonblank parent;
a parent requires a nonempty list of
`function_call_output` items containing exactly `type`, `call_id` and `output`,
with unique nonblank call IDs and string outputs. Additional fields (including
message fields, call metadata and optional provider status) are not accepted.
Malformed or mixed results are rejected before transport. Only `tools` is
removed; instructions, result strings and order stay intact. The HTTP client
sets the operation's `stream` flag and encodes the body. This saves catalogue
bytes, not a guaranteed fit.

There is no fallback send. If the streamed answer is lost, inspect
`python -m plaino.cli --state orders.sqlite --session-id orders --state-status --durable-stream`.
Reconcile unknown effects before submitting again; the recorded reads and
spent grants are not permission to repeat them. The status command inspects
the journal; it does not reconcile the remote request.
