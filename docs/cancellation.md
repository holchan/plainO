# Per-turn cancellation checkpoints

`plaino.cancellation` provides cooperative cancellation for caller-owned streaming,
model and tool adapters. Create one `CancellationToken` per independent turn or
operation. Tokens share no state, even when given the same optional `turn_id`.
They start no threads and require no workflow or transport.

## Request and observe

`request(reason="cancelled")` stores the first nonblank string reason and returns
`True`; later valid requests return `False` without replacing the reason or
repeating notifications. `requested`, `reason` and `turn_id` are read-only.
`checkpoint()` returns while active and raises `CancellationRequested` after a
request. The exception carries `reason` and `turn_id`. Catching this exception
alone does not prove the operation has stopped: release owned resources first.

The optional `turn_id` must be `None` or a nonblank string. Both labels must
contain only Unicode scalar values. Surrogate code points are rejected, including
adjacent high/low Python surrogate code units; supply the actual supplementary
character instead. Rejection raises a payload-free `ValueError` with the fixed
message `turn_id must contain only Unicode scalar values` or
`cancellation reason must contain only Unicode scalar values`. Reasons are
validated on every request, including after an earlier request or `close()`,
before retaining a reason, changing request state, waking request waiters or
invoking callbacks. Invalid input leaves existing facts unchanged. Valid labels
are preserved exactly, including supplementary characters, combining text,
surrounding whitespace and literal backslash-u text; no normalization or escape
decoding occurs.

This complete stream example preserves partial output and stops before accepting
the next item. A real adapter also checks before opening a request and arranges
transport-specific wakeup/cleanup for blocking reads.

```python
from plaino.cancellation import CancellationRequested, CancellationToken

cancel = CancellationToken(turn_id="stream-7")
received = []

def provider_events():
    yield "partial response"
    cancel.request("user stopped")
    yield "later response"

def consume_stream():
    events = provider_events()
    try:
        cancel.checkpoint()           # before opening/reading the stream
        for event in events:
            cancel.checkpoint()       # before accepting each received item
            received.append(event)
    finally:
        events.close()                # local stream cleanup precedes stop evidence

try:
    consume_stream()
except CancellationRequested as error:
    assert error.reason == "user stopped"
    cancel.mark_stopped()
finally:
    cancel.close()

assert received == ["partial response"]
assert cancel.snapshot().stopped is True
assert cancel.snapshot().external_outcome_unknown is False
```

## Separate cancellation facts

`snapshot()` reads all facts together into an immutable `CancellationSnapshot`;
`to_mapping()` returns a detached JSON-compatible dictionary with these fields:

| Field | Meaning |
| --- | --- |
| `turn_id` | Optional caller label, not a shared-state lookup key |
| `requested` | A cancellation request was recorded |
| `reason` | First request reason, or `None` before a request |
| `stopped` | The owner called `mark_stopped()` after observing local exit |
| `external_outcome_unknown` | The owner called `mark_unknown()` for an ambiguous attempted effect |
| `closed` | Subscription teardown occurred |

Mappings from token-produced snapshots can be serialized with
`json.dumps(mapping, ensure_ascii=False, allow_nan=False)` and encoded as strict
UTF-8 without replacement, preserving the exact labels on JSON round-trip. This
guarantee applies to snapshots returned by `CancellationToken.snapshot()`; the
public `CancellationSnapshot` dataclass does not validate caller-constructed
instances, and callers can modify detached mappings themselves.

`mark_stopped()` and `mark_unknown()` require a prior request. Each returns `True`
for its first observation and `False` on repetition. These are independent facts:
a local adapter can stop while an external effect remains unknown. Neither method
verifies the caller's evidence, stops another thread, undoes a tool, or establishes
remote quiescence. Unknown is sticky in this scope; record later reconciliation
and any published outcome in the caller's effect records.

Check immediately before a consequential operation, but recognize the race between
a checkpoint and external acceptance. Cancellation arriving in that window cannot
atomically prevent the operation. The caller owns any stronger admission fence,
transport cancellation or effect reconciliation protocol.

This runnable example injects cancellation and a lost acknowledgement inside a
tool boundary. The file independently proves that the effect happened; no success
is published and no retry is authorized by the cancellation token.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from plaino.cancellation import CancellationToken

cancel = CancellationToken(turn_id="tool-7")
published = []
with TemporaryDirectory() as directory:
    target = Path(directory) / "effect.txt"

    def submit_tool():
        target.write_text("submitted", encoding="utf-8")
        cancel.request("caller stopped waiting")
        raise ConnectionError("acknowledgement lost")

    try:
        cancel.checkpoint()
        published.append(submit_tool())
    except ConnectionError:
        cancel.mark_unknown()         # attempted effect needs reconciliation
    finally:
        # submit_tool has exited locally; its external outcome is still unknown.
        if cancel.requested:
            cancel.mark_stopped()
        cancel.close()

    assert target.read_text(encoding="utf-8") == "submitted"
    assert published == []
    assert cancel.snapshot().stopped is True
    assert cancel.snapshot().external_outcome_unknown is True
```

A known successful result that arrives after a request remains a known result.
Do not relabel it unknown or discard the effect evidence solely because cancellation
was requested. This module does not persist attempts, reconcile, retry, or publish
results. Adapters retain attempt identity and observations in their own records.

## Callbacks, waiting and teardown

`subscribe(callback)` accepts a synchronous callable receiving the first reason
and returns an idempotent unsubscribe function. Callbacks run on the requesting
thread, or immediately on the subscribing thread if already requested. Both paths
run outside the token lock and support reentry. Concurrent subscribe/request calls
notify each subscription at most once. Keep callbacks short; use an adapter's
wake/close signal to interrupt a blocked read rather than waiting for that reader
inside the callback. No asynchronous scheduling is provided. Coroutine,
async-generator, and synchronous generator functions (including callable
objects' `__call__` methods) are rejected at subscription with `TypeError`.
Synchronous wrappers returning awaitables, async generators, or generators fail
at notification with `TypeError` in the callback exception group described below.
The token does not await or iterate these results.

Ordinary callback failures are collected in an `ExceptionGroup` after all eligible
callbacks have been attempted. Process-control failures are preserved in a
`BaseExceptionGroup`. Immediate late callbacks use the same failure contract. The
request remains recorded even when notification fails; a repeated request does not
retry callbacks. A new subscription receives the reason immediately.

Unsubscribe and `close()` discard callbacks that have not been claimed for delivery.
A callback already claimed may begin or finish after either call returns. Neither
call joins callbacks. Owners must coordinate adapter resource lifetime and join
active work themselves before disposing resources that callbacks can access.
Callbacks that unsubscribe/close the token can suppress later pending callbacks.
The token releases its callback references on removal, delivery or close; callers
must also release retained exception groups if their tracebacks retain resources.

`wait(timeout=None)` blocks until a request, timeout or teardown. It returns whether
a request was observed under the lock, independently of callback completion.
Timeout is finite seconds between zero and `threading.TIMEOUT_MAX`, or `None` for
no deadline. A timeout or close without a request returns `False`; a later request
can still occur. `wait(0)` polls without waiting. Callbacks are not needed to wake
waiters, so a blocked or failed callback cannot suppress that wakeup.

`close()` is idempotent: it removes pending callbacks, wakes waiters and rejects new
subscriptions with `RuntimeError`. It does not request cancellation or record a
stop. Requests, checkpoints, snapshots, observation methods and waits still work
after close. Tokens cannot be reset or reopened; allocate a new token for a new turn.

## Verification and limits

From the repository root with the test dependencies available:

```powershell
python -m pytest tests/test_cancellation.py tests/test_streaming_turn.py tests/test_session.py -q -o pythonpath=src
```

The suite exercises real threads, concurrent requests/subscriptions, callbacks
outside locks, teardown, callback resource release, stream wakeup, independent
turn scopes, scalar-label admission, exact UTF-8 JSON round-trips, and filesystem
effects after a passed checkpoint. It executes both
guide examples and imports the API from a wheel installed into a temporary target
outside the checkout, with source paths and site packages disabled.

These checks establish the local token contract and explicit injected adapter
boundaries. They do not establish a provider's remote cancellation, billing,
quiescence or effect readback semantics. Those require adapter-specific evidence.
