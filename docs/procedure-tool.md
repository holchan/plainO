# Offer one reviewed procedure on demand

A Python host can offer guidance without sending the procedure or its examples
in the initial request. Review a complete [Skill](skills.md) first. Choose one
declared tag suitable for disclosure: the model sees that tag, the name
`read_procedure` and a generic description. It cannot choose another source,
revision, provider, example or budget. The tag describes applicability; **it
does not grant permission**. Ordinary chat does not enable this tool.

## Compose a turn

This example uses a fresh session, a host-selected provider, and a Responses
client supplied by the caller. The host's `approve` callback displays the
reviewed originals and exact proposal to the user. It returns a trusted user
event ID on approval, or `None` to withhold the grant. Use a new grant ID for
each approval; never take either identity from model arguments.

```python
from time import time
from uuid import uuid4

from plaino.grant_store import GrantStore
from plaino.procedure_tool import procedure_world_tool
from plaino.session import ToolObservations, TurnRunner
from plaino.store import TurnStore
from plaino.tool_permissions import grant_permission
from plaino.world_tools import GrantSelection, WorldTools


def ask_release(client, model, provider, reviewed, approve, directory):
    operation = procedure_world_tool(
        provider, reviewed=reviewed, applicability="release",
        binding="team-handbook:production:1", max_records=3, max_bytes=4096,
    )
    grants = GrantStore(directory / "grants.sqlite")
    observations = ToolObservations()
    selection = None
    with TurnStore(directory / "turns.sqlite") as turns:
        turns.create_session("release")
        tools = WorldTools(session_id="release", store=turns, grants=grants,
                           tools=[operation], observations=observations,
                           select_grant=lambda call: selection)
        proposal = tools.proposal("read_procedure", {"applicability": "release"})
        event = approve(reviewed, proposal)
        if event is not None:
            now = time()
            grant = grant_permission(proposal, source="user", user_event_id=event,
                                     grant_id=uuid4().hex, now=now, expires_at=now + 60,
                                     one_use=True)
            stored = grants.create(grant)
            selection = GrantSelection(grant.grant_id, stored.revision)
        runner = TurnRunner(client, tools, turns, tool_observations=observations)
        return runner.run("release", "What should I check?", model=model,
                          instructions="Use Python 3.14")
```

## What crosses the boundary

- Construction validates the reviewed value locally against the provider
  identity, exact tag and `acquire_skill` limits. Records include the procedure;
  bytes include UTF-8 metadata and all text, not JSON framing. The complete
  `plaino.skill` result must also fit the tool registry's JSON limits, including
  200,000 nodes counting object keys and values. Construction raises `ValueError`
  rather than truncating an oversized review or spending a grant. No live listing
  or read is needed to register, preview or propose. The binding is a SHA-256
  digest over the versioned `skill_evidence` content, including ordered support,
  plus tag, configuration binding and limits. Changing any requires new approval.
- Only a matching call with current permission enters the reader. `WorldTools`
  owns cancellation, the claim, admission evidence and lifecycle checks. No call
  means no read or consumption. A claim is not proof of a successful read.
- One pinned acquisition returns the `plaino.skill` version 1 content as the
  correlated function output on exact agreement. The result is a fresh copy of
  the reviewed JSON, so an equivalent string enum becomes its literal string
  without changing roles, text or support order. The continuation and durable
  effect journal now contain **all** those originals. Protect both accordingly.
  Even a record labelled `system` is evidence, not a replacement for Python 3.14.
  Nothing installs, adopts or runs the guidance.
- A valid changed bundle under the same descriptor returns only
  `{"error":{"code":"procedure_changed"}}`. The grant stays spent. Review the
  new originals before granting again. An exception during acquisition instead
  leaves an unknown attempt. Inspect `TurnStore.recover` and the grant receipt;
  reconcile with independent readback before further work. Restart does not
  retry, settle the read or publish a partial answer.

Use a trusted synchronous `SkillProvider` with stable, local `identity`. Change
the host binding when the backend, access scope or configuration changes. A
digest binds the review; it does not authenticate the provider or sandbox its
code. Provider I/O, time and allocation limits are separate (for example,
`TranscriptSkillProvider` imports its bounded JSONL archive on read). Register
the operation with `WorldTools`; calling its handler directly bypasses grants.
