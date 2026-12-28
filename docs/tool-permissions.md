# Scoped tool permissions

`plaino.tool_permissions` provides optional, pure authorization decisions for
individual tool calls and ordered previews. Ordinary chat does not invoke this API or require an
approval workflow. Import the module directly; it uses only the standard library.
It neither stores authority nor dispatches tools.

## Authorize a tool call

Use an explicit conversation ID, registered tool name and declared effect.
`read`, `write` and `external` are the supported effect classes. They describe,
respectively, reads without mutation, local mutations and external consequences.
Every class requires a matching user grant when this API is used. Missing or
unrecognized effects fail closed with `unknown_effect`; no effect is inferred from
tool names or arguments. A tool that can have several effects must declare a
scope that covers the actual operation; this API does not classify operations.

```python
from plaino.tool_permissions import (
    PermissionProposal, authorize, grant_permission, revoke_permission,
)

request = PermissionProposal("chat-7", "save_note", "write")
assert authorize(request, permission=request, now=100).reason == "proposal_only"

# The host has authenticated this user event and its conversation ownership.
grant = grant_permission(
    request, source="user", user_event_id="user-12", grant_id="permission-3",
    now=100, expires_at=160,
)
decision = authorize(request, permission=grant, now=110)
assert decision.allowed and decision.reason == "granted"

# In an actual host, atomically save next_grant against current stored state
# before dispatch. This assignment only demonstrates the pure transition.
grant = decision.next_grant
assert authorize(request, permission=grant, now=111).reason == "already_used"

grant = revoke_permission(grant, source="user", now=112)
assert authorize(request, permission=grant, now=113).reason == "revoked"
```

Names are exact, case-sensitive opaque strings; `*` has no wildcard meaning.
A grant matches only the same conversation, tool and effect. It does not restrict
arguments, paths, recipients or resource versions. The dispatcher must validate
arguments and enforce any narrower target constraints separately.

## Match a newly identified world call

When a provider assigns a new call ID, match the **operation**, not the ID.
`match_permission(call, grants, *, now)` accepts a trusted `PermissionProposal`
and a host-selected list or tuple of up to `MAX_PREVIEW_ITEMS` (100)
`(PermissionGrant, revision)` tuples. Revisions must be positive integers, not
booleans. Malformed entries, duplicate grant IDs, nonfinite times and oversized
inputs raise an error, even if two earlier grants already matched.

The immutable `PermissionMatch.status` is `unique`, `no_match` (including an
empty set), or `ambiguous`. Only `unique` supplies a `grant_id` and `revision`;
otherwise both are `None`. Each candidate must pass `authorize` at `now`.
Order and revision numbers never break ties. This operation performs no I/O,
creates no grants and consumes no authority, even for a one-use grant.

For example, this host explicitly chooses the complete conversation inventory
in its selected `GrantStore`. Supply the existing `TurnStore`, trusted
`WorldTool` definitions, shared `ToolObservations` and clock:

```python
import json
from plaino.tool_permissions import MAX_PREVIEW_ITEMS, match_permission
from plaino.world_tools import GrantSelection, WorldTools

def world_for(session_id, store, grants, tools, observations, clock):
    def select(call):
        proposal = world.proposal(call["name"], json.loads(call["arguments"]))
        try:
            current = grants.list_grants(
                session_id, max_grants=MAX_PREVIEW_ITEMS, max_bytes=65536,
            )
        except ValueError:
            return None
        snapshots = [(item.grant, item.revision) for item in current]
        match = match_permission(proposal, snapshots, now=clock())
        if match.status != "unique":
            return None
        return GrantSelection(match.grant_id, match.revision)

    world = WorldTools(session_id=session_id, store=store, grants=grants,
                       tools=tools, select_grant=select, observations=observations,
                       clock=clock)
    return world
```

The registry validates the call before selection. `WorldTools.proposal` binds
the registered name, provider configuration, schema, effect and exact argument
values, including any path, range and pinned revision. Use that same operation
when recording a user approval. Never take a grant ID from model arguments.
The matcher's count limit does not bound bytes or establish completeness.
`list_grants` rejects an inventory over either limit; refuse rather than
matching a truncated set. Refresh on every call, including after restart:
even a reusable grant advances its revision on each successful claim.

For durable streaming, share the store, world and observations with
`DurableStreamingTurnRunner` and run inside `with world.bind_stream(runner):`.
`WorldTools` still claims the observed revision atomically and rechecks current
conditions. A conflict or revocation is not permission to try another grant.
The provider must still enforce native preconditions, such as the pinned file
revision at read time. Neither a match nor a claim receipt proves execution;
reconcile unknown outcomes before any repeat.

## Check an entire proposed round

Use `preview_permission_matches(calls, grants, *, now)` when the host has not
assigned grant IDs. Pass a list or tuple of exact `PermissionProposal` values
and the **complete** inventory of `(PermissionGrant, revision)` snapshots for
that scope. Each collection is limited to `MAX_PREVIEW_ITEMS` (100). The same
validation as `match_permission` applies even with zero calls; an invalid later
entry raises rather than returning a prefix. The helper cannot detect omitted
grants. Refuse an inventory error instead of paging, truncating or guessing.

The result is a tuple of `PermissionMatch` values in call order at one explicit
time. A unique one-use match is unavailable to later positions. Ambiguity and
denial consume nothing and do not stop evaluation. Two calls for the same range
with one one-use grant predict `unique`, then `no_match`. A reusable grant can
predict `unique` twice, both at the **input** revision. No prediction reserves
authority or changes the store. Use `preview_permissions` instead if the host
already chose an exact grant ID for each operation.

For a [durable tool round](streaming-store.md#explicit-tool-continuation),
use the following callbacks in place of `select` in `world_for` above. Return
`world, approve` from that factory. The batch callback sees raw arguments
**before** registry validation: reject duplicate keys when decoding. The world
proposal requires an object and rejects nonfinite numbers and invalid Unicode.
Create grants only for trusted, schema-valid operations.

```python
from plaino.tool_permissions import preview_permission_matches

chosen = {}

def distinct(pairs):
    values = dict(pairs)
    if len(values) != len(pairs):
        raise ValueError("duplicate argument")
    return values

def operation(call):
    values = json.loads(call["arguments"], object_pairs_hook=distinct)
    return world.proposal(call["name"], values)

def inventory():
    rows = grants.list_grants(session_id, max_grants=MAX_PREVIEW_ITEMS, max_bytes=65536)
    return [(row.grant, row.revision) for row in rows]

def approve(calls):
    proposals = [operation(call) for call in calls]
    matches = preview_permission_matches(proposals, inventory(), now=clock())
    if any(match.status != "unique" for match in matches):
        return False
    chosen.clear()
    chosen.update((call["call_id"], match.grant_id)
                  for call, match in zip(calls, matches, strict=True))
    return True

def select(call):
    match = match_permission(operation(call), inventory(), now=clock())
    if match.status != "unique" or match.grant_id != chosen[call["call_id"]]:
        return None
    return GrantSelection(match.grant_id, match.revision)
```

Pass `approve_tool_batch=approve` to `runner.run` inside `world.bind_stream`.
Here an inventory exception stops the round. The live selector requires the
same grant ID but refreshes its revision for every claim. A withdrawal, stale
revision or changed file can still stop a read. There is no fallback grant,
atomic external batch or rollback of an earlier read.

## Preview repeated calls

Use `preview_permissions(calls, grants, *, now)` to see which calls would be
allowed in order if authority stayed unchanged apart from those calls.

```python
from plaino.tool_permissions import PermissionProposal, grant_permission, preview_permissions

request = PermissionProposal("chat-7", "save_note", "write")
grant = grant_permission(
    request, source="user", user_event_id="user-12", grant_id="once",
    now=100, expires_at=160,
)
calls = [(request, "once"), (request, "once")]
preview = preview_permissions(calls, [grant], now=110)
assert preview.reasons == ("granted", "already_used")
assert not preview.all_allowed
assert grant.consumed_at is None
```

Pass a list or tuple of `(PermissionProposal, grant_id)` tuples and a list or
tuple of current `PermissionGrant` snapshots. Each collection can contain up to
100 entries (`MAX_PREVIEW_ITEMS`). This limits counts only. Duplicate grant IDs
in the snapshots or an oversized collection raise `ValueError` before evaluation.
Calls may repeat an ID. Each reference must be a valid nonempty identifier.

The immutable `PermissionPreview` contains one reason per call in input order.
`all_allowed` is true when every reason is `granted`, including for zero calls.
Each call uses `authorize` at the same explicit time. A missing ID gives
`no_grant` for a known effect. Scope mismatches and expired grants deny only
the referenced call. Evaluation continues after denials. Only successful one-use
calls spend authority in the local simulation, and only for their exact ID.

Preview leaves the original grants unchanged and produces no admission or
execution receipt. Even after two `granted` predictions for a reusable grant,
a revocation can block both writes. Before **each** dispatch, atomically check
and commit admission against current authority at the time of the attempt
(for example, with `GrantStore.claim`). Dispatch only on successful admission.

## Retained text admission

The standalone constructors reject surrogate code points (`U+D800`–`U+DFFF`)
in `PermissionProposal.conversation_id`, `tool_name` and any supplied `effect`
string, and in `PermissionGrant.grant_id` and `user_event_id`.
`grant_permission` applies the same grant checks. Rejection raises `ValueError`
before returning a proposal or grant, with a fixed field-specific message such
as `tool_name must contain only Unicode scalar values`. Diagnostics do not echo
the rejected text or chain an encoding error containing it. These checks run
without optional durable grant storage.

Valid supplementary characters, combining sequences and literal backslash-u
text such as `\ud800` retain their exact spelling through grant creation,
consumption, revocation and dataclass mappings. Admission does not normalize,
case-fold, trim or unescape identities. Identifiers must still be nonempty;
`None`, empty strings and other valid unknown effect declarations still produce
`unknown_effect` denials and cannot be granted. Text admission permits strict
UTF-8 encoding of the retained strings; it supplies no authentication, current
authority, persistence or replay protection.

## API and lifecycle

- `PermissionProposal(conversation_id, tool_name, effect)` is an immutable request,
  with no authority. `effect` can be a string or `None` to retain an unknown
  declaration for an explicit denial.
- `grant_permission(proposal, *, source, user_event_id, grant_id, now, expires_at,
  one_use=True)` returns an immutable `PermissionGrant`. Only `source="user"`
  is accepted. Unknown effects and invalid lifetimes raise `ValueError`.
  IDs are caller-owned; assign unique grant IDs and preserve the authenticated
  originating user event. Replaying that event must not recreate unused authority.
- `authorize(call, *, permission=None, now)` returns `AuthorizationDecision`
  with `allowed`, stable `reason`, and `next_grant`. `permission` accepts a
  proposal, grant, or `None`; arbitrary dictionaries are rejected. A successful
  one-use decision returns a new consumed grant. A reusable grant
  (`one_use=False`) stays usable until expiration or revocation. Denials preserve
  the supplied grant; proposals and missing authority return no next grant.
- `revoke_permission(grant, *, source, now)` returns a revoked grant from
  user input, preserving the original snapshot. Repeated revocation retains the
  original revocation timestamp. Revocation does not undo an attempted effect.

Timestamps are caller-supplied finite numeric UTC epoch seconds. The valid
interval is `granted_at <= now < expires_at`. The host owns a trustworthy clock;
the module never reads system time. Non-finite times, booleans, invalid scope
identifiers and inconsistent lifecycle snapshots raise errors instead of becoming
permission decisions.

Pure `PermissionGrant` construction and `dataclasses.replace` require any retained
one-use consumption to satisfy `granted_at <= consumed_at < expires_at`. A
consumption at or after expiry raises `ValueError` with the fixed message
`consumed_at must be earlier than expires_at` before returning a snapshot.
Comparisons preserve exact integer timestamps and valid fractional values without
coercing them to floats. Rejection leaves the original grant unchanged and usable;
it performs no dispatch or persistence. Revocation must be at or after
`granted_at`, but can follow expiry.

Decision precedence is: `unknown_effect`, `no_grant`, `proposal_only`,
`scope_mismatch`, `revoked`, `already_used`, `not_yet_valid`, `expired`, then
`granted`. Denial reasons never echo tool arguments or arbitrary payload text.
Revoked or consumed snapshots stay denied even if a supplied clock moves backward.

## Host responsibilities and limits

Authenticate user actions outside this module and verify the user's access to
the conversation before creating or revoking grants. `source="user"` and
`user_event_id` record provenance, not proof of identity. Do not deserialize model
or tool output into grant objects, or trust role labels embedded in arguments.
The model can propose an action; only a separately authenticated user action
supplies authority. Derive the conversation and effect from trusted host state
and registered tool declarations. Argument strings are never parsed or executed
by this API; malicious argument fields cannot override a decision's scope.

The host remains the single owner of canonical permission state. Load current
state at the consequential boundary, evaluate, and atomically compare and save
`next_grant` before dispatch. If another caller consumed or revoked the grant,
reject the stale transition and reevaluate current state. This module does not
provide that transaction, concurrency control, persistence or replay protection.
Reusing an earlier unconsumed snapshot can produce another allowed decision;
a pure function cannot detect an external update it was not given.

An allowed decision only permits an attempt. Consume one-use authority before
the attempt even if the tool later fails. Persist attempt and outcome evidence
separately. An uncertain outcome requires external reconciliation, not automatic
regranting or retry. A crash after saving consumption but before dispatch can
leave authority spent without an effect. Previewing decisions leaves the original
snapshot unchanged and does not execute, save or publish anything. A prior preview
is not current execution permission.

This is a library boundary with injected host state, not an integrated dispatcher,
authentication service, argument sandbox, or policy engine. No global permission
registry or mandatory chat approval flow is installed.

From the repository root with the project source on `PYTHONPATH`, verify behavior
with `python -m pytest tests/test_tool_permissions.py tests/test_grant_store.py -q -o pythonpath=src`.
