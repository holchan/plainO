# Quote a reviewed discussion on demand

Offer a tool description instead of sending the old discussion on the first
request. Use `plaino.archive_tool.archive_range_tool` for a fixed phrase or
`archive_lines_tool` for a request specifying whole lines. Neither lets the
model browse the archive or name a different source. Direct chat is unchanged.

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

Before serialization, the line tool admits only a plain `Passage` with a plain
`Source` whose scope, key, revision and role literally match the approved pin.
Character bounds must be ordinary nonnegative integers in order, and ordinary
Unicode scalar text must match their character length. The actual selected
UTF-8 text must fit the call's `max_bytes`, not just the definition's ceiling.
Only `kind`, `source` (the four approved fields), `start`, `end` and `text` are
returned. A foreign cached source, malformed result or overflow raises the fixed,
content-free `ValueError("archive line result does not match approval")`.
Rejected values are never relabeled, trimmed, retried or serialized.

This admission makes no second read. The single `EvidenceStore.select_lines`
call still verifies the whole original digest. The archive remains responsible
for the original bytes and line-to-character mapping: a `Passage` carries no
authenticated line-number receipt. A matching-pin cached passage from a wrong
line that otherwise meets these checks is not independently detected. Use the
range tool below when review already establishes exact character offsets.

## Quote only a phrase

When the rest of the line must stay private, use this alternative with the
imports and archive above. Save the digest and offsets at review time.

```python
from plaino.archive_tool import archive_range_tool

source = Source("old", "note", "r1", "user")
body = "private | Python 3.13 | unrelated"
digest = sha256(body.encode("utf-8")).hexdigest()
archive.archive([Record(source, body)])

tool = archive_range_tool(archive, source=source, expected_sha256=digest,
                          binding="team-archive:1", start=10, end=21,
                          max_selected_bytes=11)
approved = {}
```

The only valid `read_archived_range` call takes `{}`. The host fixes a nonempty
zero-based character interval `[start, end)` and a positive UTF-8 byte ceiling.
For a standalone check, `tool.execute()` returns just `Python 3.13` as `text`,
with `kind="evidence"`, the original `source` and offsets 10 and 21. In a
model turn **do not execute it first**. Offer only this tool and keep the
current rule (for example `Use Python 3.14`) in the governing context.

Before serialization, the range tool checks that the reader returned a plain
`Passage` with the literal approved scope, key, revision, role and `[start, end)`.
It checks the actual character length and UTF-8 byte allowance, and emits only
`kind`, `source` (those four fields), `start`, `end` and `text`. A cached neighbor,
different source, malformed passage or over-budget return raises the fixed,
content-free `ValueError("archive range result does not match approval")`.
The tool never relabels, trims or retries a rejected result. This check makes no
second read: whole-body digest verification remains in the single bounded
`EvidenceStore.select`. The archive implementation remains trusted to return the
original bytes at matching offsets; the tool cannot independently authenticate
text returned under an otherwise matching pin and range.

## Approve exactly one call

Keep the configuration and reviewed arguments available to the approver.
`binding` is the host's nonblank, stable identity for the archive configuration.
Change it when changing archives or policy; plainO does not authenticate it or
infer it from a path. The tool hashes a structured binding including that ID,
scope, key, opaque revision, role, lowercase whole-body SHA-256 and byte ceiling.
`WorldTools.proposal` additionally binds session, tool name, read effect, schema
and exact arguments. A grant for line 2 cannot authorize line 1 or a larger limit.
The range binding also includes both offsets. Changing either requires new
approval. A line grant and a range grant are never interchangeable.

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
    proposal = world.proposal(tool.name, approved)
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
The read checks the entire original against the reviewed digest even when the
requested phrase fits. A range past the end or one byte over budget is refused.
An unexpected execution failure or disconnected follow-up requires [recovery](streaming-store.md):
reopen and inspect `runner.recover("review")` and the [grant receipt](grant-store.md).
For `needs_reconciliation`, match the saved tool effect and call ID to
`grants.get_receipt(effect_id, call_id)`. A saved quote with an unknown next
model request is evidence of a read, not a published answer.
Do not issue another grant, replay the read or resubmit an unknown request.

A rejected line or range return occurs **after reader entry**, not before the read.
With `WorldTools` and either `TurnRunner` or `DurableStreamingTurnRunner`, a
rejected line result follows the existing `handler_error`
path: the one-use receipt remains spent, the tool result and publication remain
unresolved, and no answer request is sent. The rejected text is not placed in
tool output, diagnostics, requests or the journal. Reopening and attempted reentry
retain `needs_reconciliation` without another grant claim, selection or request.
Inspect the same retained turn with the installed CLI (add `--durable-stream`
for durable inspection):

```console
python -m plaino.cli --state history.sqlite --session-id review --state-status
```

This differs from a withheld grant (no read) and a checked `stale_source` refusal
(a known refusal after admission).
