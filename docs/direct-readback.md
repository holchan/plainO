# Inspect an unknown direct submission after restart

With a new journal and configured provider, run `submit` once. After it raises,
start another process and call only `inspect_saved` with the same provider configuration.

```python
from plaino.direct_readback import inspect_direct_lookup, retain_direct_lookup
from plaino.providers import ProviderOutcomeUnknown
from plaino.session import TurnError, TurnRunner
from plaino.store import TurnStore

def locate(store):
    row, = store.unobserved_page(limit=2, max_metadata_bytes=4096)["rows"]
    return dict(session_id="release", turn_id=row["turn_id"], effect_id=row["effect_id"],
                provider_binding="local/account-1", limit=1, max_effects=2, max_bytes=65536,
                after_id=row["turn_position"] - 1, upper_id=row["turn_position"])

def submit(path, provider):
    with TurnStore(path) as store:
        store.create_session("release")
        try:
            return TurnRunner(provider, store=store).run("release", "Question", model="example")
        except TurnError as failure:
            if not isinstance(failure.__cause__, ProviderOutcomeUnknown):
                raise
            options = locate(store)
            if options.pop("turn_id") != failure.result.turn_id:
                raise ValueError("Lookup turn does not match the failed submission")
            retain_direct_lookup(store, failure, **options)
            raise

def inspect_saved(path, provider):
    with TurnStore(path, read_only=True) as store:
        return inspect_direct_lookup(store, provider, **locate(store))
```

Serialize session access across capture, lookup and reconciliation; one fresh bounded `recovery_page` window is not a lease.
Map `provider_binding` to trusted provider/account/endpoint/model configuration, never credentials or a saved destination.
This is not authentication. Identities must be nonsecret, printable, nonblank text of at most 512 UTF-8 bytes.
Capture requires the original native-unknown `TurnError` with intact Python instruction/source ranges at this runner's
`client.create` CALL, including wrapped callables. Unfamiliar origins and pre-dispatch failures fail closed.
Only an unpublished tool-free initial request qualifies. A versioned `direct_lookup` stores model effect/call links,
binding and literal native ID, never exception text or provider payloads. Attempt and observation commit separately:
no handle is promised until both succeed; interruption blocks inspection and duplicate capture.
One matching completed diagnostic permits one declared `outcome_inspection` call on the still-unknown attempt.
Replies must match the ID. Detached JSON preserves admitted depths, rejecting cycles, unsupported values, non-string
keys and non-scalar Unicode. Even remote `completed` leaves local status `unknown`: no polling, retry, settlement or
publication. The host owns evidence-backed reconciliation through `TurnStore.record_observation` for the original
effect. Observed queued jobs and [partial streams](stream-readback.md) have separate recovery contracts.
