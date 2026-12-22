# Inspect one interrupted stream

Use `plaino.stream_readback.inspect_stream_attempt` when a streamed turn stopped
without a durable model result. Select the **unknown model effect**, not the
publication, tool call, or an earlier successful model round. For example, after
a tool runs, `previous_response_id` identifies the earlier response, not the
interrupted continuation. The lookup uses only the response ID retained in the
separate diagnostic for the selected effect.

The host chooses the provider. Use the original trusted endpoint, account and
project with permission to retrieve that response. The store does not authenticate
that binding. Never derive the destination or credentials from saved content.
Serialize inspection with execution and reconciliation for this session, including
across processes. A page is a local snapshot, not a lease through the network call.

```python
from plaino.providers import ProviderCapabilities, ResponsesProvider
from plaino.responses import ResponsesClient
from plaino.store import TurnStore
from plaino.stream_readback import inspect_stream_attempt


def inspect_saved(path, client: ResponsesClient, session_id, turn_id, effect_id, *,
                  after_id=0, upper_id=None):
    provider = ResponsesProvider(
        client, capabilities=ProviderCapabilities(outcome_inspection=True),
        inspect=client.retrieve,
    )
    with TurnStore(path, read_only=True) as store:
        return inspect_stream_attempt(
            store, provider, session_id=session_id, turn_id=turn_id, effect_id=effect_id,
            limit=10, max_effects=100, max_bytes=8_000_000,
            after_id=after_id, upper_id=upper_id,
        )
```

Pass a configured `ResponsesClient(base_url, api_key=key, timeout=10)` and IDs
from the interrupted run or a [recovery page](store.md). Supply that page's
**input** `after_id` and its `upper_id` to revisit the same window. The helper
reads one page only. An absent turn, wrong effect, ambiguous or unrecorded
`stream_evidence`, unusable `response_id`, or exceeded budget raises `ValueError`
before lookup. It never widens the window or searches another session.

An alternative adapter must declare `ProviderCapabilities(outcome_inspection=True)`
and provide `inspect_response(response_id)` returning a matching response dict.
Unsupported inspection raises `UnsupportedCapability`. The Responses example sends
one encoded GET; a mismatched reply raises `ResponsesProtocolError`. Transport and
provider errors propagate without retry.

`StreamReadback` pairs session, turn, model effect and call IDs with the evidence
effect and call IDs, `response_id`, `local_status` and the full remote `observation`.
For example, `receipt.observation["status"]` can be `in_progress` or `completed`
while `receipt.local_status` remains `unknown`. Neither causes polling, tool replay,
publication or reconciliation. The [durable runner](streaming-store.md) still
blocks a successor until separate, explicit reconciliation. Keep replies private.

From a checkout with pytest, exercise a scripted two-round loopback provider
and a real SQLite reopen (no live credentials):

```console
python -B -m pytest -q -s -o pythonpath=src tests/test_stream_readback.py::test_inspect_interrupted_second_round
```
