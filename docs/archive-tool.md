# Quote a reviewed discussion on demand

Use `plaino.archive_tool.archive_lines_tool` when the first request should
contain a tool description, not the old discussion. The host chooses one
original. The model can ask for a passage, not browse the archive or name a
different source. This optional Python API does not change direct chat.

## Standalone read

Run in an empty directory with plainO installed. This example records a
synthetic discussion and keeps the digest of the **reviewed** UTF-8 text.
On return, supply that saved digest, not one recomputed from the current file.

```python
from hashlib import sha256

from plaino import Record, Source
from plaino.archive_tool import archive_lines_tool
from plaino.evidence_store import EvidenceStore

source = Source("old", "discussion", "draft:7", "user")
body = "private\nUse Python 3.13\nunrelated tail"
digest = sha256(body.encode("utf-8")).hexdigest()
archive = EvidenceStore("original.sqlite", allowed_scopes=["old"])
archive.archive([Record(source, body)])

tool = archive_lines_tool(archive, source=source, expected_sha256=digest,
                          binding="team-archive:1", max_selected_bytes=16)
approved = {"start_line": 2, "end_line": 2, "max_bytes": 16}
tool.preflight(**approved)
print(tool.execute(**approved))
```

Direct `execute` is a trusted local read, **not** a grant check. Omit it in a
model composition. The result has `kind="evidence"`, the four source fields
under `source`, `start=8`, `end=24` and literal `text="Use Python 3.13\n"`.
Offsets count Python characters, end exclusive. Lines are one-based, inclusive,
and retain LF, CR or CRLF. All three arguments are positive integers;
`max_bytes` limits selected UTF-8 text, not metadata or whole-body scan time.
Selections are never truncated. Construction, preflight, specifications and
permission proposals do not read the original.

## Approve exactly one call

Keep the configuration and reviewed arguments available to the approver.
`binding` is the host's nonblank, stable identity for the archive configuration.
Change it when changing archives or policy; plainO does not authenticate it or
infer it from a path. The tool hashes a structured binding including that ID,
scope, key, opaque revision, role, lowercase whole-body SHA-256 and byte ceiling.
`WorldTools.proposal` additionally binds session, tool name, read effect, schema
and exact arguments. A grant for line 2 cannot authorize line 1 or a larger limit.

For a new `review` session, use the definition and `approved` values above.
Call this function **only after** the host authenticates the user's approval of
that exact proposal. The event ID and fresh grant ID come from the host.

```python
from time import time

from plaino.session import ToolObservations
from plaino.streaming_store import DurableStreamingTurnRunner
from plaino.tool_permissions import grant_permission
from plaino.world_tools import GrantSelection, WorldTools

def approved_runner(client, turns, grants, event_id, grant_id):
    observations = ToolObservations()
    world = WorldTools(session_id="review", store=turns, grants=grants,
                       tools=[tool], observations=observations,
                       select_grant=lambda call: GrantSelection(grant_id, saved.revision))
    proposal = world.proposal("read_archived_lines", approved)
    now = time()
    saved = grants.create(grant_permission(
        proposal, source="user", user_event_id=event_id, grant_id=grant_id,
        now=now, expires_at=now + 60, one_use=True,
    ))
    runner = DurableStreamingTurnRunner(client, turns, tools=world,
                                        tool_observations=observations)
    return world, runner
```

Supply a streaming `client`, the approval IDs and the [current context](conversation-context.md)
for `review` without a historical selection. On a new store, create the session
once **before** issuing the grant:

```python
from plaino.grant_store import GrantStore
from plaino.store import TurnStore

grants = GrantStore("grant.sqlite")
with TurnStore("history.sqlite") as turns:
    turns.create_session("review")
    world, runner = approved_runner(client, turns, grants, event_id, grant_id)
    with world.bind_stream(runner):
        runner.run("review", prompt, model=model, prepared_context=prepared, authority=authority)
```

A returning host reuses the existing session and checks `turns.recover("review")`
before issuing any new grant. Only an admitted call reads the original. Its
correlated output goes to the continuation, not into governing instructions.
The chosen passage and provenance can persist in tool observations and requests.

A missing or mismatched grant denies access without reading. After admission,
`stale_source` (even a changed tail), `source_unavailable` or `selection_refused`
returns no passage and leaves the one-use receipt spent. Inspect the original
and obtain fresh approval rather than widening the range or switching pins.
An unexpected execution failure or disconnected follow-up requires [recovery](streaming-store.md):
reopen and inspect `runner.recover("review")` and the [grant receipt](grant-store.md).
Do not issue another grant, replay the read or resubmit an unknown request.
